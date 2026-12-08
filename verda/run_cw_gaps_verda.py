"""Validation-tuned thresholds + calibration (Gap #1, Figure 1's method) for the 5 baseline class-weighted runs, on Verda.

    cd /content && PIP_CONSTRAINT=/root/constraints.txt /root/venv/bin/ipython /root/verda_bundle/run_cw_gaps_verda.py

Runs AllModels_Gaps_Colab.ipynb's cell 9 (settings, model registry, validation set) and cell 11 (the Gap #1 loop and the
validation-AUC check) as written, with two changes to cell 9 only:
- the registry lists the 5 baselines' `_cw_screening` runs (seed 13) instead of the plain runs, with the same
  architecture / init / AMP dtype entries; Ark+ and its Figure 1 precondition are left out (its class-weighted
  checkpoint is on Michael's Drive, not on this server);
- output goes to chexpert_protocol_v1/gap1_cw/ (not gap1/).
Needs the google.colab.drive stand-in and /content/chexpert_code from run_cw_verda.py (already run on this server).
"""
import json, os, sys

BUNDLE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(BUNDLE, "AllModels_Gaps_Colab.ipynb")
sys.path.insert(0, "/root/colab_shim")

from IPython import get_ipython
ip = get_ipython()
assert ip is not None, "run this with ipython, not python"
assert os.path.ismount("/content/drive") and os.path.isdir("/content/chexpert_code")

nb = json.load(open(NB))
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
c9, c11 = src(nb["cells"][9]), src(nb["cells"][11])
assert c9.startswith("from google.colab import drive") and c11.startswith("## Gap #1: calibration")

start = c9.index("_D = '/content/drive/MyDrive'\nMODELS = [")
end_marker = 'print(f"Ark+ headline runs found in {_ark_dir}")\n'
end = c9.index(end_marker) + len(end_marker)
CW_REGISTRY = '''_D = '/content/drive/MyDrive'
# (Verda, class-weighted) same entries as the plain registry, class-weighted runs only; Ark+ left out.
MODELS = [
    {"model": "SwinL (control)", "model_name": "swin_large",      "init": "random",       "amp_dtype": "fp16",
     "dir": f"{_D}/ark_plus_chexpert_checkpoints",    "prefix": "_protocol1_swinl",       "tiers": ["cw_screening"]},
    {"model": "SwinB (V2)",      "model_name": "swinv2_base",     "init": "imagenet_21k", "amp_dtype": "bf16",
     "dir": f"{_D}/swinb_chexpert_checkpoints",       "prefix": "_protocol1_swinv2b",     "tiers": ["cw_screening"]},
    {"model": "DenseNet-121",    "model_name": "densenet121",     "init": "random",       "amp_dtype": "fp16",
     "dir": f"{_D}/densenet121_chexpert_checkpoints", "prefix": "_protocol1_densenet121", "tiers": ["cw_screening"]},
    {"model": "RadDino",         "model_name": "rad_dino",        "init": "rad_dino",     "amp_dtype": "fp16",
     "dir": f"{_D}/raddino_chexpert_checkpoints",     "prefix": "_protocol1_raddino",     "tiers": ["cw_screening"]},
    {"model": "ConvNeXtV2",      "model_name": "convnextv2_base", "init": "imagenet_22k", "amp_dtype": "fp16",
     "dir": f"{_D}/convnextv2_chexpert_checkpoints",  "prefix": "_protocol1_convnextv2",  "tiers": ["cw_screening"]},
]
SEEDS = {"cw_screening": SEEDS_SCREENING}


def _exp_dir_for(entry, tier):
    return os.path.join(entry["dir"], "Models/Classification/CheXpert", f"{entry['prefix']}_{tier}")
'''
c9 = c9[:start] + CW_REGISTRY + c9[end:]
old_out = 'GAP1_OUT_DIR = f"{_D}/chexpert_protocol_v1/gap1"'
assert c9.count(old_out) == 1
c9 = c9.replace(old_out, 'GAP1_OUT_DIR = f"{_D}/chexpert_protocol_v1/gap1_cw"')

for i, code in [(9, c9), (11, c11)]:
    print(f"\n######## (Verda) running Gaps notebook cell {i} ########", flush=True)
    res = ip.run_cell(code)
    if not res.success:
        print(f"######## (Verda) cell {i} FAILED -- stopping ########", flush=True)
        sys.exit(1)
gap1_df = ip.user_ns["gap1_df"]
out = os.path.join(ip.user_ns["GAP1_OUT_DIR"], "gap1_cw_all_models.csv")
gap1_df.to_csv(out, index=False)
print(f"\n######## (Verda) saved {out} ({len(gap1_df)} rows) ########", flush=True)
