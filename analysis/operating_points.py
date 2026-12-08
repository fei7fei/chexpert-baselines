"""Operating-point metrics for every headline run and threshold policy, with patient-bootstrap 95% CIs (no GPU).

Why: the SPIE reviewers asked what each sensitivity gain costs in false positives (specificity / FPR, ideally PPV),
and for uncertainty. Figure 1 of the submitted supplemental shows only accuracy and sensitivity.

Inputs (all in results/):
- gap1/runs/<run>_fit.json: the per-class thresholds of each policy, fitted on the official validation set by
  AllModels_Gaps_Colab.ipynb (Figure 1's method). Nothing is re-fitted here.
- <model>/_protocol1_<model>_headline/<run>.csv and gt.csv: the cached held-out test predictions (md5-checked
  against the fit.json, so they are the same predictions the thresholds were applied to).
- gap1/gap1_all_models.csv: Figure 1-style numbers from Colab; this script reproduces its sensitivity, F1 and
  accuracy exactly before writing anything.

Definitions (stated so the manuscript can quote them): a test image is called positive for a class when its
predicted probability is > the class threshold (as in the Gaps notebook). Every metric is computed per class over
all 33,055 test images, then averaged over the 5 competition classes (macro). "Accuracy" = macro mean of per-class
accuracy, (TP + TN) / N. FPR = 1 - specificity. PPV = TP / (TP + FP).

CIs: the thresholds stay fixed; the 9,681 test patients are resampled with replacement (2,000 times) and every
macro metric is recomputed on each resample (percentile intervals). Same patient IDs as code/analysis/uncertainty.py.

Usage: python code/analysis/operating_points.py --results results --train-csv chestdata/train.csv --out results/paper/operating_points
"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also works under `python -I`
from uncertainty import COMPETITION_5, MODELS, SEEDS, test_patients

POLICIES = ["0.5 default", "Youden's J (val-tuned)", "F1-optimal (val-tuned)"]
GAP_MODEL_NAME = {"Ark+": "Ark+", "SwinL (control)": "Swin-L (no pretraining)", "SwinB (V2)": "Swin V2-B",
                  "DenseNet-121": "DenseNet-121", "RadDino": "RAD-DINO", "ConvNeXtV2": "ConvNeXt V2-B"}
METRICS = ["sensitivity", "specificity", "FPR", "PPV", "NPV", "F1", "accuracy"]


def per_class(tp, fp, tn, fn):
    """Metrics from count arrays (any shape); returns dict of arrays."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        ppv = np.where(tp + fp > 0, tp / (tp + fp), 0.0)   # no predicted positives: PPV taken as 0 (sklearn's convention)
        npv = np.where(tn + fn > 0, tn / (tn + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        acc = (tp + tn) / (tp + fp + tn + fn)
    return {"sensitivity": sens, "specificity": spec, "FPR": 1 - spec, "PPV": ppv, "NPV": npv, "F1": f1, "accuracy": acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--train-csv", default="chestdata/train.csv")
    ap.add_argument("--out", default="results/paper/operating_points")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261207)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    gt = None
    runs = []  # (display name, seed, run, preds, fit)
    for key, name in MODELS:
        d = os.path.join(a.results, key, f"_protocol1_{key}_headline")
        g = pd.read_csv(os.path.join(d, "gt.csv"))[COMPETITION_5].to_numpy()
        assert gt is None or np.array_equal(gt, g)
        gt = g
        for i, seed in enumerate(SEEDS):
            run = f"_protocol1_{key}_headline_run_{i}"
            pred_path = os.path.join(d, run + ".csv")
            fit = json.load(open(os.path.join(a.results, "gap1", "runs", run + "_fit.json")))
            assert fit["run"] == run and fit["seed"] == seed and fit["classes"] == COMPETITION_5, run
            assert hashlib.md5(open(pred_path, "rb").read()).hexdigest() == fit["test_pred_md5"], f"{run}: not the predictions the thresholds were applied to"
            runs.append((name, seed, run, pd.read_csv(pred_path)[COMPETITION_5].to_numpy(), fit))
    patients, _ = test_patients(a.train_csv, gt)
    uniq, inv = np.unique(patients, return_inverse=True)
    P = len(uniq)
    print(f"{len(runs)} runs; test: {len(gt)} images, {P} patients")

    # Bootstrap draw counts, shared by every run and policy (paired across models).
    rng = np.random.default_rng(a.seed)
    draws = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(a.n_boot)]).astype(np.float64)  # B x P

    gap = pd.read_csv(os.path.join(a.results, "gap1", "gap1_all_models.csv"))
    gap = gap[gap["tier"] == "headline"].copy()
    gap["model"] = gap["model"].map(GAP_MODEL_NAME)

    rows, cls_rows = [], []
    for name, seed, run, p, fit in runs:
        for pol in POLICIES:
            thr = np.asarray(fit["thresholds"][pol], dtype=np.float64)
            pred = p > thr[None, :]
            y = gt.astype(bool)
            cnt = {"tp": pred & y, "fp": pred & ~y, "tn": ~pred & ~y, "fn": ~pred & y}
            # point estimates
            tot = {k: v.sum(0).astype(np.float64) for k, v in cnt.items()}  # per class
            m = per_class(tot["tp"], tot["fp"], tot["tn"], tot["fn"])
            # reproduce the Colab numbers (same thresholds, same predictions) before writing anything
            g = gap[(gap["model"] == name) & (gap["seed"] == seed) & (gap["policy"] == pol)]
            assert len(g) == 1, (name, seed, pol)
            for k in ("sensitivity", "F1", "accuracy"):
                assert abs(float(np.mean(m[k])) - float(g[k].iloc[0])) < 6e-5, f"{run} {pol} {k}: {np.mean(m[k]):.5f} vs Colab {float(g[k].iloc[0])}"
            # bootstrap: per-patient count sums, then weight by draws
            boot = {}
            pat = {k: np.zeros((P, 5)) for k in cnt}
            for k, v in cnt.items():
                np.add.at(pat[k], inv, v.astype(np.float64))
            bt = {k: draws @ pat[k] for k in pat}  # B x 5
            bm = per_class(bt["tp"], bt["fp"], bt["tn"], bt["fn"])
            row = {"model": name, "seed": seed, "policy": pol}
            for k in METRICS:
                lo, hi = np.percentile(bm[k].mean(1), [2.5, 97.5])
                row[k] = round(float(np.mean(m[k])), 4)
                row[k + "_CI95_low"] = round(float(lo), 4)
                row[k + "_CI95_high"] = round(float(hi), 4)
            rows.append(row)
            for c_i, c in enumerate(COMPETITION_5):
                r = {"model": name, "seed": seed, "policy": pol, "class": c, "threshold": round(float(thr[c_i]), 4)}
                r.update({k: round(float(m[k][c_i]), 4) for k in METRICS})
                r.update({k: int(tot[k][c_i]) for k in ("tp", "fp", "tn", "fn")})
                cls_rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "operating_points_headline.csv"), index=False)
    pd.DataFrame(cls_rows).to_csv(os.path.join(a.out, "operating_points_per_class_headline.csv"), index=False)

    # calibration (from the Colab fit files; T and ECE are fitted / measured there)
    cal = []
    for name, seed, run, p, fit in runs:
        cal.append({"model": name, "seed": seed, "T": round(fit["T"], 3), "ECE_before": round(fit["ECE_before"], 4), "ECE_after": round(fit["ECE_after"], 4)})
    cal = pd.DataFrame(cal)
    cal.to_csv(os.path.join(a.out, "calibration_headline.csv"), index=False)

    # markdown: min-max over the two seeds (point estimates), and per-seed CIs in the csv
    def rng_str(vals):
        lo, hi = min(vals), max(vals)
        return f"{lo:.3f}" if f"{lo:.3f}" == f"{hi:.3f}" else f"{lo:.3f}–{hi:.3f}"

    names = [n for _, n in MODELS]
    L = ["# Operating points on the held-out test set, headline tier", "",
         "Thresholds fitted on the official validation set (234 images) per class and policy, applied once to the held-out test set "
         "(33,055 images, 9,681 patients). Macro mean over the 5 competition classes; min–max over seeds 13 and 42. "
         "Accuracy = mean over classes of (TP + TN) / N. FPR = 1 − specificity. PPV = TP / (TP + FP). "
         "Per-seed 95% CIs (patient bootstrap, thresholds fixed): `operating_points_headline.csv`. Per class: `operating_points_per_class_headline.csv`.", ""]
    for pol in POLICIES:
        L += [f"## {pol}", "", "| Model | Sensitivity | Specificity | FPR | PPV | F1 | Accuracy |", "|---|---|---|---|---|---|---|"]
        for n in names:
            s = df[(df["model"] == n) & (df["policy"] == pol)]
            L.append(f"| {n} | " + " | ".join(rng_str(s[k].tolist()) for k in ["sensitivity", "specificity", "FPR", "PPV", "F1", "accuracy"]) + " |")
        L.append("")
    L += ["## Calibration (single temperature fitted on validation, applied to test)", "",
          "| Model | T | ECE before | ECE after |", "|---|---|---|---|"]
    for n in names:
        s = cal[cal["model"] == n]
        L.append(f"| {n} | {rng_str(s['T'].tolist())} | {rng_str(s['ECE_before'].tolist())} | {rng_str(s['ECE_after'].tolist())} |")
    open(os.path.join(a.out, "table_operating_points_headline.md"), "w").write("\n".join(L) + "\n")
    json.dump({"n_boot": a.n_boot, "rng_seed": a.seed, "n_test_images": int(len(gt)), "n_test_patients": int(P),
               "threshold_rule": "predicted positive if p > threshold (as AllModels_Gaps_Colab.ipynb)",
               "thresholds_from": "results/gap1/runs/<run>_fit.json (fitted on the official validation set)",
               "reproduces": "sensitivity, F1 and accuracy equal results/gap1/gap1_all_models.csv for all 36 run x policy rows",
               "script": "code/analysis/operating_points.py"}, open(os.path.join(a.out, "method.json"), "w"), indent=1)
    print(f"reproduced Colab's sensitivity/F1/accuracy for all {len(df)} run x policy rows; wrote {a.out}")


if __name__ == "__main__":
    main()
