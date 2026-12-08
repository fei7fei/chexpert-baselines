"""Question (c): does class-weighted BCE help? Screening tier (seed 13, 20% subset), each model vs its own plain run.

    python code/analysis/cw_comparison.py            # from SPIE-CAD/

Reads results/<key>/_protocol1_<key>_screening/ and _protocol1_<key>_cw_screening/ (test predictions + gt.csv),
and the engine results files for AP / F1 / ECE. Paired patient-level bootstrap (same resampled patients for both runs)
for the held-out test macro-AUC difference, class-weighted minus plain. Models whose class-weighted run is not in
results/ yet (Ark+, until its run is copied from Drive) are skipped and listed.
Output: results/paper/class_weighted/.
"""
import argparse, json, os, re, sys, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uncertainty import COMPETITION_5, MODELS, EXPECTED_TEST_ROWS, FastAUC, test_patients  # noqa: E402

TIERS = {"plain": "screening", "class-weighted": "cw_screening"}


def engine_summary(path):
    """aAUC, aAP, aF1, aECE from the engine's 'Mean / STD over All trials' line (one trial at screening tier)."""
    line = [l for l in open(path) if "Mean / STD over All trials" in l][0]
    return {k: float(re.search(rf"a{k} = ([0-9.]+)", line).group(1)) for k in ("AUC", "AP", "F1", "ECE")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--train-csv", default="chestdata/train.csv")
    ap.add_argument("--out", default="results/paper/class_weighted")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    gt, preds, summ, skipped = None, {}, {}, []
    for key, name in MODELS:
        dirs = {t: os.path.join(a.results, key, f"_protocol1_{key}_{s}") for t, s in TIERS.items()}
        if not all(os.path.isfile(os.path.join(d, "gt.csv")) for d in dirs.values()):
            skipped.append(name)
            continue
        for t, s in TIERS.items():
            g = pd.read_csv(os.path.join(dirs[t], "gt.csv"))
            assert list(g.columns) == COMPETITION_5
            g = g.to_numpy()
            assert gt is None or np.array_equal(gt, g), f"{key} {t}: gt.csv differs from the other runs'"
            gt = g
            p = pd.read_csv(os.path.join(dirs[t], f"_protocol1_{key}_{s}_run_0.csv"))
            assert list(p.columns) == COMPETITION_5 and p.shape == (EXPECTED_TEST_ROWS, 5), (key, t, p.shape)
            preds[(name, t)] = p.to_numpy()
            summ[(name, t)] = engine_summary(os.path.join(a.results, key, f"_protocol1_{key}_{s}_results.txt"))
    patients, _ = test_patients(a.train_csv, gt)
    uniq, inv = np.unique(patients, return_inverse=True)
    print(f"held-out test: {len(gt)} images, {len(uniq)} patients; skipped (no class-weighted run in results/): {skipped}")

    fast, point = {}, {}
    for (name, t), p in preds.items():
        for k, c in enumerate(COMPETITION_5):
            fast[(name, t, c)] = FastAUC(gt[:, k], p[:, k])
            point[(name, t, c)] = roc_auc_score(gt[:, k], p[:, k])
        point[(name, t, "macro")] = float(np.mean([point[(name, t, c)] for c in COMPETITION_5]))
        # must equal the engine's logged mean AUC (4 decimals)
        assert abs(round(point[(name, t, "macro")], 4) - summ[(name, t)]["AUC"]) < 1.5e-4, (name, t, point[(name, t, "macro")], summ[(name, t)])

    rng = np.random.default_rng(a.seed)
    names = sorted({n for n, _ in preds}, key=[n for _, n in MODELS].index)
    cls = COMPETITION_5 + ["macro"]
    diff = {(n, c): np.empty(a.n_boot) for n in names for c in cls}
    for b in range(a.n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(np.float64)
        for n in names:
            v = {t: [fast[(n, t, c)](w) for c in COMPETITION_5] for t in TIERS}
            for k, c in enumerate(COMPETITION_5):
                diff[(n, c)][b] = v["class-weighted"][k] - v["plain"][k]
            diff[(n, "macro")][b] = np.mean(v["class-weighted"]) - np.mean(v["plain"])
        if (b + 1) % 500 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}  ({time.time() - t0:.0f} s)")

    rows = []
    for n in names:
        for c in cls:
            lo, hi = np.percentile(diff[(n, c)], [2.5, 97.5])
            d = point[(n, "class-weighted", c)] - point[(n, "plain", c)]
            rows.append({"model": n, "class": c, "AUC_plain": round(point[(n, "plain", c)], 4),
                         "AUC_class_weighted": round(point[(n, "class-weighted", c)], 4), "diff_cw_minus_plain": round(d, 4),
                         "CI95_low": round(float(lo), 4), "CI95_high": round(float(hi), 4), "CI_excludes_0": bool(lo > 0 or hi < 0)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "cw_vs_plain_auc_diff_ci.csv"), index=False)

    lines = ["# Class-weighted BCE vs plain BCE, screening tier (seed 13, 20% training subset)", "",
             f"Held-out test, 5 competition classes. AUC difference = class-weighted − plain, paired patient-level bootstrap "
             f"({a.n_boot} resamples of the {len(uniq)} test patients; percentile 95% intervals). One seed per arm: the interval "
             "covers the finite test set only, not training variability. AP, F1 (engine test-fit Youden threshold) and ECE are "
             "the engine's logged means. Per-class AUC differences: `cw_vs_plain_auc_diff_ci.csv`.", "",
             "| Model | Mean AUC plain | Mean AUC class-weighted | Difference (95% CI) | AP plain → CW | F1 plain → CW | ECE plain → CW |",
             "|---|---|---|---|---|---|---|"]
    for n in names:
        r = df[(df["model"] == n) & (df["class"] == "macro")].iloc[0]
        sp, sc = summ[(n, "plain")], summ[(n, "class-weighted")]
        lines.append(f"| {n} | {r['AUC_plain']:.4f} | {r['AUC_class_weighted']:.4f} | {r['diff_cw_minus_plain']:+.4f} "
                     f"({r['CI95_low']:+.4f} to {r['CI95_high']:+.4f}) | {sp['AP']:.4f} → {sc['AP']:.4f} | "
                     f"{sp['F1']:.4f} → {sc['F1']:.4f} | {sp['ECE']:.4f} → {sc['ECE']:.4f} |")
    if skipped:
        lines += ["", f"Not included yet (class-weighted run not in results/): {', '.join(skipped)}."]

    # ---- threshold policies fitted on validation (Figure 1's method): plain = results/gap1, class-weighted = results/gap1_cw ----
    g_pl, g_cw = os.path.join(a.results, "gap1", "gap1_all_models.csv"), os.path.join(a.results, "gap1_cw", "gap1_cw_all_models.csv")
    if os.path.isfile(g_pl) and os.path.isfile(g_cw):
        pl = pd.read_csv(g_pl); pl = pl[pl["tier"] == "screening"]
        cw = pd.read_csv(g_cw)
        gap_names = {"SwinL (control)": "Swin-L (no pretraining)", "SwinB (V2)": "Swin V2-B", "DenseNet-121": "DenseNet-121",
                     "RadDino": "RAD-DINO", "ConvNeXtV2": "ConvNeXt V2-B", "Ark+": "Ark+"}
        policies = ["0.5 default", "Youden's J (val-tuned)", "F1-optimal (val-tuned)"]
        lines += ["", "## Threshold policies fitted on validation (Figure 1's method), held-out test, mean over the 5 classes", "",
                  "Thresholds fitted on the official validation set (234 images) and applied once to the test set. "
                  "Plain runs: `results/gap1/`; class-weighted runs: `results/gap1_cw/` (same notebook code, run on Verda 8 Dec 2026; "
                  "validation AUC matched each checkpoint). Ark+ has no screening-tier validation fit in either, so it is not in this table.", "",
                  "| Model | Policy | F1 plain → CW | Sensitivity plain → CW | Accuracy plain → CW |", "|---|---|---|---|---|"]
        for gm, n in gap_names.items():
            if gm not in set(pl["model"]) or gm not in set(cw["model"]):
                continue
            for pol in policies:
                rp = pl[(pl["model"] == gm) & (pl["policy"] == pol)].iloc[0]
                rc = cw[(cw["model"] == gm) & (cw["policy"] == pol)].iloc[0]
                lines.append(f"| {n} | {pol} | {rp['F1']:.3f} → {rc['F1']:.3f} | {rp['sensitivity']:.3f} → {rc['sensitivity']:.3f} | "
                             f"{rp['accuracy']:.3f} → {rc['accuracy']:.3f} |")
    open(os.path.join(a.out, "table_cw_vs_plain.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"n_boot": a.n_boot, "rng_seed": a.seed, "n_test_images": int(len(gt)), "n_test_patients": int(len(uniq)),
               "models": names, "skipped": skipped, "tier": "screening, seed 13, 20% subset"},
              open(os.path.join(a.out, "cw_comparison_meta.json"), "w"), indent=1)
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
