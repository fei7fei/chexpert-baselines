"""Run Run_All_ClassWeighted_Colab.ipynb on a rented RTX PRO 6000 Blackwell Server Edition (Verda), outside Colab.

Run with IPython (it understands the notebook's `!` and `%` lines), from setup_server.sh:
    ipython /root/verda_bundle/run_cw_verda.py

It executes the SAME notebook cells as on Colab, in the same order, except the two that are Colab-only:
- cell 4 (Google Drive sign-in): replaced by a local folder bind-mounted at /content/drive (setup_server.sh), and a
  stand-in `google.colab.drive.mount` that only checks that mount (the model notebooks call it);
- cell 6 (Kaggle prompt + download): the same Kaggle dataset is downloaded by setup_server.sh;
- cell 2 (numpy >= 2 on Colab): not needed, numpy 2.0.2 (Colab's version) is installed by setup_server.sh.
Cells 1 (nvidia-smi), 7 (data symlink), 9 (packages + md5-checked code) and 11 (the class-weighted runner) run unchanged.
"""
import json, os, sys

BUNDLE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(BUNDLE, "Run_All_ClassWeighted_Colab.ipynb")
RUN_CELLS = [1, 7, 9, 11]

# ---- stand-in for google.colab.drive (namespace package: does not hide other google.* packages) ----
shim = "/root/colab_shim/google/colab"
os.makedirs(shim, exist_ok=True)
open(os.path.join(shim, "__init__.py"), "w").write("")
open(os.path.join(shim, "drive.py"), "w").write(
    "import os\n"
    "def mount(path, *args, **kwargs):\n"
    "    # Not Google Drive: setup_server.sh bind-mounts a local folder here. Only check that it is in place.\n"
    "    assert os.path.ismount(path), f'{path} is not mounted -- run setup_server.sh first'\n"
    "    print(f'(Verda) {path} is the local results folder, not Google Drive')\n")
sys.path.insert(0, "/root/colab_shim")

from IPython import get_ipython
ip = get_ipython()
assert ip is not None, "run this with ipython, not python"
assert os.path.ismount("/content/drive"), "/content/drive is not mounted -- run setup_server.sh first"

nb = json.load(open(NB))
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
expect = {1: "!nvidia-smi", 7: "# The train.csv/valid.csv", 9: "import os, sys, subprocess", 11: "# ===== Class-weighted BCE"}
for i in RUN_CELLS:
    assert src(nb["cells"][i]).startswith(expect[i]), f"cell {i} is not the expected cell -- notebook changed?"

for i in RUN_CELLS:
    print(f"\n######## (Verda) running notebook cell {i} ########", flush=True)
    res = ip.run_cell(src(nb["cells"][i]))
    if not res.success:
        print(f"######## (Verda) cell {i} FAILED -- stopping ########", flush=True)
        sys.exit(1)
print("\n######## (Verda) all cells finished ########", flush=True)
