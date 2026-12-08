"""Build verda_bundle.tar.gz on the Mac: everything the Verda server needs for the class-weighted runs.

    python code/verda/make_bundle.py --out <dir>

Contents: setup_server.sh, run_cw_verda.py, Run_All_ClassWeighted_Colab.ipynb, the md5-checked code bundle
(colab_upload/protocol1-baselines-v1.tar.gz), and seed/MyDrive/... = the finished plain runs' models.log, results
files, gt.csv and test predictions from results/, laid out as on Drive so the runner skips those runs (and its
"plain runs finished" check passes). No checkpoints and no Kaggle data are included.
"""
import argparse, hashlib, io, os, re, shutil, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))           # SPIE-CAD/
DRIVE_DIR = {"swinl": "ark_plus_chexpert_checkpoints", "swinv2b": "swinb_chexpert_checkpoints",
             "densenet121": "densenet121_chexpert_checkpoints", "convnextv2": "convnextv2_chexpert_checkpoints",
             "raddino": "raddino_chexpert_checkpoints"}
RUNS = {"screening": 1, "headline": 2}
EXPECTED_CODE_MD5 = {"engine.py": "c5b6e179169c35481be1d6e54c9179af", "trainer.py": "3b368affdd29b1b03475f82474ebfa6a",
                     "models.py": "e0ced0f809680aaebfc97ec3fd6d0e14", "dataloader.py": "6aba3a804bb10625a49c9027734a7b76",
                     "utils.py": "a7c17deb55d24e826c74b46ad848c441"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = {  # path in bundle -> local path
        "verda_bundle/setup_server.sh": os.path.join(HERE, "setup_server.sh"),
        "verda_bundle/run_cw_verda.py": os.path.join(HERE, "run_cw_verda.py"),
        "verda_bundle/Run_All_ClassWeighted_Colab.ipynb": os.path.join(ROOT, "code", "Colab_Training_Notebooks", "Run_All_ClassWeighted_Colab.ipynb"),
        "verda_bundle/protocol1-baselines-v1.tar.gz": os.path.join(ROOT, "colab_upload", "protocol1-baselines-v1.tar.gz"),
    }
    # the code bundle must hold exactly the verified training code
    with tarfile.open(files["verda_bundle/protocol1-baselines-v1.tar.gz"]) as t:
        for fn, md5 in EXPECTED_CODE_MD5.items():
            got = hashlib.md5(t.extractfile(f"Repos/ark_plus_repo/Ark_Plus/Finetuning/{fn}").read()).hexdigest()
            assert got == md5, f"code bundle {fn}: {got} != {md5}"
    for key, ddir in DRIVE_DIR.items():
        for tier, n in RUNS.items():
            exp = f"_protocol1_{key}_{tier}"
            src = os.path.join(ROOT, "results", key, exp)
            log = open(os.path.join(src, "models.log")).read()
            res = os.path.join(ROOT, "results", key, exp + "_results.txt")
            assert "Mean / STD over All trials" in open(res).read(), res
            dst = f"verda_bundle/seed/MyDrive/{ddir}/Models/Classification/CheXpert/{exp}"
            files[f"{dst}/models.log"] = os.path.join(src, "models.log")
            files[f"{dst}/gt.csv"] = os.path.join(src, "gt.csv")
            for i in range(n):
                assert f"{exp}_run_{i}" in log, f"{exp}_run_{i} not finished"
                files[f"{dst}/{exp}_run_{i}.csv"] = os.path.join(src, f"{exp}_run_{i}.csv")
            files[f"verda_bundle/seed/MyDrive/{ddir}/Outputs/Classification/CheXpert/{exp}_results.txt"] = res
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "verda_bundle.tar.gz")
    with tarfile.open(out, "w:gz") as t:
        for arc, path in sorted(files.items()):
            assert os.path.isfile(path), path
            t.add(path, arcname=arc)
    print(f"{out}: {len(files)} files, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
