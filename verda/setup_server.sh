#!/usr/bin/env bash
# Set up a Verda 1x RTX PRO 6000 instance like the Colab G4 and start the class-weighted runs in tmux.
# Run as root from the unpacked bundle:   bash /root/verda_bundle/setup_server.sh
# Safe to run again (e.g. after a reboot): finished steps are skipped and the runs resume from their last epoch.
set -euo pipefail
B=/root/verda_bundle
LOG=/root/cw_run.log

echo "== 1. GPU check"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [[ "$NAME" != *"RTX PRO 6000 Blackwell Server Edition"* ]]; then
  echo "STOP: this is '$NAME', not the NVIDIA RTX PRO 6000 Blackwell Server Edition every model trained on."; exit 1
fi
if (( ${DRIVER%%.*} < 570 )); then echo "STOP: driver $DRIVER is too old for CUDA 12.8 (need >= 570)."; exit 1; fi

echo "== 2. Python 3.12 + the Colab G4 software versions (torch 2.11.0+cu128, numpy 2.0.2, scikit-learn 1.6.1, transformers 5.13.1)"
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
if [ ! -x /root/venv/bin/python ]; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"
  uv python install 3.12.13 || uv python install 3.12
  uv venv --seed /root/venv --python 3.12
  uv pip install --python /root/venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision
  uv pip install --python /root/venv/bin/python numpy==2.0.2 scikit-learn==1.6.1 transformers==5.13.1 pandas ipython kaggle matplotlib
fi
/root/venv/bin/python -c "import torch, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda ok:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "== 3. CheXpert-small from Kaggle (same dataset as Colab: ashery/chexpert)"
mkdir -p /content/data
if [ ! -f /content/data/train.csv ]; then
  if [ ! -f /root/.kaggle/kaggle.json ]; then
    read -rp "Kaggle username: " KU; read -rsp "Kaggle API key: " KK; echo
    mkdir -p /root/.kaggle; printf '{"username": "%s", "key": "%s"}' "$KU" "$KK" > /root/.kaggle/kaggle.json; chmod 600 /root/.kaggle/kaggle.json
  fi
  /root/venv/bin/python -c "import kaggle; kaggle.api.authenticate(); kaggle.api.dataset_download_files('ashery/chexpert', path='/content/data', unzip=True, quiet=False)"
fi
ls /content/data

echo "== 4. Results folder at /content/drive (stands in for Google Drive), with the finished plain runs' records"
mkdir -p /root/drive_store /content/drive
mountpoint -q /content/drive || mount --bind /root/drive_store /content/drive
# models.log, results files and test predictions of the finished plain runs, so they are skipped exactly as on Colab
cp -rn "$B/seed/MyDrive" /content/drive/
mkdir -p /content/drive/MyDrive/chexpert_protocol_v1
cp -n "$B/protocol1-baselines-v1.tar.gz" /content/   # the md5-checked code bundle (notebook cell 9 unpacks it)

echo "== 5. Start the runs in tmux session 'cw' (log: $LOG)"
if tmux has-session -t cw 2>/dev/null; then echo "tmux session 'cw' already running"; else
  tmux new-session -d -s cw "cd /content && /root/venv/bin/ipython $B/run_cw_verda.py 2>&1 | tee -a $LOG"
fi
echo "Started. Watch with:  tail -f $LOG     (or: tmux attach -t cw, then Ctrl-b d to leave it running)"
