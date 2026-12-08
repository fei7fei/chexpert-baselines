# Session Notes — Context for Continuing This Work

This file exists because Claude Code conversations don't sync across machines —
only the repo does. If you're picking this up on a different machine (or a fresh
Claude Code session anywhere), read this first; it has the context a plain
`git log` won't give you. The technical protocol itself is in `PROTOCOL.md`,
kept separate so it doesn't get buried in narrative.

## 2026-12-08: question (c) done — class-weighted BCE on all six models

**Where it ran: Verda (verda.com), not Colab.** No Colab G4 had been available for about 2 weeks, so on 7 Dec Ian rented a Verda 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, FIN-02, $3.149/h). It is the same GPU model as the Colab G4 and as Ark+'s training. `code/verda/` holds the scripts: `setup_server.sh` builds Colab's software versions (Python 3.12.13, torch 2.11.0+cu128, numpy 2.0.2, scikit-learn 1.6.1, transformers 5.13.1; albumentations 0.4.3 is built so the full package set loads, as on Colab). It downloads the same Kaggle CheXpert-small. It mounts a disk image at `/content/drive` and seeds it with the finished plain runs' records. `run_cw_verda.py` then executes `Run_All_ClassWeighted_Colab.ipynb` cells 1, 7, 9 and 11 unchanged; the md5-checked code comes from tag `protocol1-baselines-v1`. Speed matched the G4: Swin-L ran at 0.27 s/step.

- **Runs:** all 5 baselines, `_protocol1_<key>_cw_screening`, seed 13, 20% subset, 30 epochs, started 05:22 UTC and finished 12:58 UTC on 8 Dec, with no errors. The status file is `results/verda_cw_20261208/runner_status_cw.json` and the full log is `cw_run.log`. `cw_run_attempt1/2.log` are two setup failures from before any training.
- **Filed to the Mac:** `results/<key>/_protocol1_<key>_cw_screening/` (test predictions, gt.csv, epoch table, models.log), `_cw_screening_results.txt`, `_cw_screening_pos_weight.json`, and `env/env_*_20261208T*.json`. All 30 files are md5-identical to the server copies. Checkpoints went to `checkpoints/<key>/_protocol1_<key>_cw_screening_run_0.pth.tar`, md5-checked.
- **Ark+'s class-weighted run (5 Aug) was downloaded from Michael's Drive** into `results/arkplus/_protocol1_arkplus_cw_screening/` (see its `SOURCE.txt`). It has one test block and 30 epoch rows, so it was not touched by the 5 Aug resume accident. Its checkpoint is still only on Drive.
- **All 11 screening runs share the same test `gt.csv`** (md5 `46f65834…`).
- **Validation-tuned thresholds for the 5 baseline class-weighted runs:** `run_cw_gaps_verda.py` ran `AllModels_Gaps_Colab.ipynb` cells 9 and 11 on Verda, changing only the registry to the cw runs. Validation AUC matched every checkpoint within 0.0001. Output: `results/gap1_cw/`. Ark+ has no screening-tier validation fit (plain or cw).
- **`analysis/cw_comparison.py` (new):** paired patient-bootstrap for the class-weighted − plain test macro-AUC, plus AP/F1/ECE and the threshold-policy table. Output: `results/paper/class_weighted/table_cw_vs_plain.md`.

**Result (screening tier, 1 seed per arm):**
- Class weighting **lowered test macro-AUC for all six models**: by −0.007 to −0.014, and by −0.073 for Swin-L from scratch. Every 95% interval excludes 0. These intervals cover the test set only, not training variability.
- It **worsened ECE for all six** (0.015–0.034 → 0.175–0.252).
- At the fixed 0.5 threshold, F1 rises for all six (mean over the 5 classes: 0.19–0.35 → 0.35–0.47). Ark+ reproduces the abstract's figures: Atelectasis 0.0238 → 0.3305, Consolidation 0.0047 → 0.1914.
- With validation-tuned thresholds (Youden or F1-optimal), plain BCE already reaches F1 0.40–0.45, and class-weighted gives the same or slightly less (0.36–0.45). So class weighting's F1 gain at 0.5 comes from shifting the operating point, which validation-tuned thresholding gives without retraining (open decision 5 below is answered).
- Note for Ian: the abstract's Ark+ Consolidation 0.5-threshold F1 "0.01" comes out 0.0047 from the clean local plain run. The altered Drive checkpoint may explain it; the PDF does not change.

## 2026-11-12: analysis phase started (all six models trained)

Plan, in order. It follows the submitted PDFs (golden rule) and the SPIE reviewer comments (`Reviewer Comment.png`):

1. **Question (b) on all six models: validation-tuned thresholds and calibration.** `AllModels_Gaps_Colab.ipynb`, Figure 1's method unchanged. One short Colab run on a G4 (no training). **Not run yet.**
2. **Reviewer additions, computed on the Mac from `results/`:** specificity / false-positive rate / PPV next to every sensitivity; accuracy defined (mean over the 5 competition classes of per-class accuracy at the stated threshold); confidence intervals. The AUC intervals are done (below); the operating-point metrics wait for step 1's output.
3. **Question (c): long-tail loss on all six models.** **Decided 7 Dec 2026 (Ian): class-weighted BCE only, screening tier, on the 5 baselines** (Ark+ already has `_protocol1_arkplus_cw_screening` from 5 Aug). Asymmetric/focal loss is dropped and goes to future work (the supplemental lists it only as a planned intervention). Notebook: `Run_All_ClassWeighted_Colab.ipynb` (same setup cells as `Run_All_Baselines_Colab.ipynb`; new runner). It configures each run exactly like Ark+'s (`pos_weight = (n − positives)/positives` on the 20% screening subset, 1 seed, 30 epochs, `_protocol1_<model>_cw_screening`), uses the unchanged tagged code (`engine.py` already supports `args.pos_weight`), and stops if any plain run is unfinished. Checked on the Mac: the subset rebuilt from `chestdata/train.csv` matches Ark+'s fingerprint (38,186 images); pos_weight for the 5 competition classes: Atelectasis 5.66, Cardiomegaly 7.30, Consolidation 13.74, Edema 3.38, Pleural Effusion 1.55. No baseline `_cw_screening` folder existed on Drive (nothing stale to resume). Estimated ~7–8 G4 hours. **G4 only. Not run yet.**
4. Manuscript and poster: spell out acronyms at first use; frame the contribution around the pretraining comparison. **Report only the six-model frozen-protocol results (decided 7 Dec 2026):** the supplemental's Table 2 (July pilot) is not reprinted or compared, and nothing from `_archive/` is used.

Done on 12 Nov:

- **Per-image test predictions are now on the Mac** for all 12 headline runs: `results/<model>/_protocol1_<model>_headline/<run>.csv` and `gt.csv` (downloaded from Drive; sizes match). All six `gt.csv` are byte-identical (md5 `46f65834…`). Macro-AUC recomputed from each file equals the logged value to 4 decimals. `paper_outputs.py` output is unchanged by the new files.
- **The held-out test set was rebuilt locally** from `chestdata/train.csv` with the protocol's own split code: 33,055 images, **9,681 patients**, labels equal to `gt.csv` row for row. That gives each test row's patient ID.
- **`analysis/uncertainty.py` (new):** patient-level bootstrap (2,000 resamples of patients, percentile 95% intervals) for per-run macro and per-class AUC, plus paired AUC differences for every pair of models. Output: `results/paper/uncertainty/`. Its fast weighted AUC equals scikit-learn's to 1e-16, ties included.
  - Test-set intervals are narrow (about ±0.004 on macro-AUC). Seed-to-seed spread is as large or larger (Ark+ 0.006, ConvNeXt V2-B 0.017), so with two seeds the binding uncertainty is training variability.
  - A difference is reported as holding across seeds only if all four seed pairings (2 × 2) agree in sign and each interval excludes 0. It holds for Ark+ vs Swin-L (+0.023, pairings +0.019 to +0.027) and for RAD-DINO vs every other model. It does **not** hold for Ark+ vs Swin V2-B, Ark+ vs ConvNeXt V2-B, Swin V2-B vs ConvNeXt V2-B, or DenseNet-121 vs ConvNeXt V2-B.
- **`AllModels_Gaps_Colab.ipynb` changed (additive):**
  - It also writes `gap1/runs/<run>_val.csv` (validation labels and predictions) and `<run>_fit.json` (thresholds per policy, temperature, ECE, md5 of the test predictions used) so step 2 needs no GPU.
  - It checks that the validation macro-AUC recomputed from its own predictions equals `aucMAX` stored in each checkpoint (tolerance 0.002), and stops if not.
  - **Ark+'s runs are on Michael's Drive**, the baselines on Ian's. The notebook looks for a Drive shortcut `MyDrive/_protocol1_arkplus_headline` (folder id `1KBL5tYpszP7MUsbcndhBdHc_7h4sKuwQ`) and stops early with instructions if it is missing. Michael's headline checkpoints and prediction files all date from 4 Aug, before the 5 Aug accidental resume.
- **7 Dec 2026: Gap #1 for all six models done** (`AllModels_Gaps_Colab.ipynb` on an **L4**, analysis only; Ian agreed L4 is fine for no-training work). Both checks passed: Figure 1 reproduced for Ark+ (e.g. seed 13 Youden 0.6631 / 0.8353), and every run's validation macro-AUC matched the checkpoint's `aucMAX` within 0.0002. Outputs filed to `results/gap1/` (`gap1_all_models.csv` + 34 `runs/` files; sizes match Drive). The 12 headline fit files' `test_pred_md5` equal the Mac's prediction files.
- **`analysis/operating_points.py` (new):** sensitivity, specificity, FPR, PPV, NPV, F1 and accuracy per run and threshold policy, with patient-bootstrap CIs (thresholds fixed). It first reproduces Colab's sensitivity/F1/accuracy for all 36 run × policy rows. Output: `results/paper/operating_points/`.
  - Every model shows the 0.5-threshold gap (sensitivity 0.22–0.34, specificity 0.93–0.97). Youden's J raises sensitivity to 0.75–0.85 at specificity 0.60–0.66 (FPR 0.34–0.40); PPV falls to 0.31–0.36.
  - Temperature scaling raised ECE for all six models (0.009–0.028 → 0.066–0.080; T 1.49–1.83), so the submitted negative result is not specific to Ark+.
- `checkpoints/` and `_archive/` disappeared from `SPIE-CAD/` on the evening of 12 Nov (not moved by Claude). `checkpoints/` was back by 7 Dec (Ark+ and pretrained, sizes as before). `_archive/` is still missing and Ian doesn't know where it went.
- **Decision (Ian, 7 Dec 2026): nothing from `_archive/` is used.** It held the July pilot notebooks and results (`Results- void`, `NewArk DATA`) and early-August drafts. None of the six-model results came from it. Consequence: the supplemental's Table 2 (July pilot) can no longer be fully traced: its Swin-L row still matches `NewArk-CheckPoints/*.zip` (`_colab_14class_random_50ep`: AUC 0.8799, MCC 0.5647, AP 0.6910, F1 0.6653, recall 0.7884, accuracy 0.8103), the other four rows' files were probably in `_archive/`. So the poster and manuscript report only frozen-protocol results; Table 2 stays in the frozen PDF but is not reprinted, cited as a result or compared. The protocol runs supersede it, as the supplemental says. No restore attempt unless Ian asks.

## 2026-11-06: how the baseline runs work now

- **Where they run.** From VS Code, using the Google Colab extension (`google.colab` 0.9.7, already installed on Ian's Mac). Steps (checked against the extension's own code):
  1. Open a `*_Colab_Baseline.ipynb` and click **Select Kernel** (top right).
  2. **Colab** → **New Colab Server**. Not "Auto Connect", which reuses the last server and may be CPU-only.
  3. **Select a variant: GPU** → **Select an accelerator: A100** (the list shows only what the Colab plan allows).
  4. If asked: machine shape **High-RAM**, runtime version = the default.
  5. Name the server, e.g. `densenet121`. Then **Run All**.

  Runs use the **signed-in account's** Drive. `drive.mount` works in VS Code; the extension's own "Mount Google Drive to Server" command inserts the same snippet.
- **Getting results onto the Mac:** `python code/analysis/collect_results.py` (dry run), then add `--copy`. It fills `results/<model_key>/` and `checkpoints/<model_key>/` (same layout as Ark+) from Google Drive for desktop, or from a folder downloaded from drive.google.com (`--source`). It never deletes, never touches Ark+, skips checkpoints of runs still training, and won't overwrite a checkpoint that differs. Tested on a fake Drive tree.
- **Code: GitHub tag `protocol1-baselines-v1`, md5-checked.** No more robocopy to Drive for the baselines (the "Code flow" section below still applies to Ark+'s own notebooks). Changing training code now means: commit, create a new tag, and update `CODE_TAG` + `EXPECTED_CODE_MD5` in the 5 baseline notebooks and `AllModels_Gaps_Colab.ipynb`. Fingerprint at this tag: `engine.py c5b6e179169c35481be1d6e54c9179af`, `trainer.py 3b368affdd29b1b03475f82474ebfa6a`, `models.py e0ced0f809680aaebfc97ec3fd6d0e14`, `dataloader.py 6aba3a804bb10625a49c9027734a7b76`, `utils.py a7c17deb55d24e826c74b46ad848c441`.
- **Dataset = Ark+'s, enforced.** Fingerprints over every image path + all 14 labels, in order: train pool `fd210ea10a3f5c364de5d167b57144f3`, held-out test `03d149b5a3504245e7e9a2f42a1c2e9f`, screening subset `87c42c824823e16386ee0cbc026202db`, valid `bca0b7e132dfc73e7aab492cf40cc084`. They were computed from CheXpert-small with the protocol's split code, which reproduces Ark+'s held-out `gt.csv` row for row. A mismatch stops the notebook; tested both ways locally.
- **Colab runtime version matters.** Colab's newest runtime (2026.10, Python 3.13) can't build `albumentations==0.4.3`, so the pinned install line fails there. The training code never imports albumentations, imgaug, pretrainedmodels or einops. Create servers with runtime **2026.07**, which was current when Ark+ trained in Aug 2026 and keeps the environment closest to Ark+'s. Ark+'s exact versions were never recorded; that runtime is inferred from the date.
- **`Run_All_Baselines_Colab.ipynb` trains all five baselines in one session**: DenseNet-121 → Swin-L → Swin V2-B → ConvNeXt V2-B → RAD-DINO. Each model runs its own notebook's cells, read unchanged from the tagged GitHub copy. The two prompts (Drive sign-in, Kaggle key) come first; after that it runs unattended. Its install falls back to leaving out the four never-imported packages if the pinned line fails. Progress is written to `chexpert_protocol_v1/runner_status.json` on Drive. A failed model is recorded and the queue moves on. Re-running is safe: finished runs are skipped and interrupted runs resume.
- **GPU actually used: G4 (RTX PRO 6000 Blackwell, 96 GB), the same as Ark+.** An A100 request timed out on 2026-11-06 (Colab had no free A100). The account (no Pro plan, ~599 prepaid compute units) is eligible for G4, A100, L4 and T4. G4 costs 10.05 units/hr, so about 59 h in total; remove the server when idle. On G4 every model trains with real batches of 64, so no accumulation is needed. The note below covers the A100 case.
- **A100 (40 GB) vs Ark+'s 96 GB card.** The effective batch stays 64 via gradient accumulation (`args.grad_accum_steps`, opt-in; see `PROTOCOL.md`). Swin-L switches to 2 × 32 automatically on GPUs under 80 GB. The others use 64; if one runs out of memory, set its `MICRO_BATCH = 32`. DenseNet-121 must stay at real 64 (BatchNorm). Memory use on the A100 is an estimate until the first runs; nothing was measured on GPU here.
- **Drive must be mounted.** The config cell stops otherwise, so checkpoints can't silently land on the runtime's disk.
- **Paper outputs.** `code/analysis/paper_outputs.py`, run by each notebook's last cell, writes per-seed and per-class metrics, the Table 3-format min–max summary, training-length numbers (best-AUC epoch, lowest-val-loss epoch) and loss/AUC-per-epoch figures (PDF + PNG). Run it on the Mac over `results/` for cross-model figures (all six models; Ark+ vs Swin-L). Colours: the dataviz reference palette, validated.
- **Table 3 has two upper bounds that don't match the results file.** MCC 0.363–**0.375** (file: 0.3743 / 0.3633 → 0.363–0.374) and ECE 0.011–**0.015** (file: 0.0109 / 0.0141 → 0.011–0.014). The other five ranges match exactly. The PDF can't change; the manuscript should use the file-traceable values (`paper_outputs.py` prints them).
- **Ark+ training length (headline, from its epoch tables):** best validation AUC at epoch 13 (seed 13) and epoch 5 (seed 42); lowest validation loss at epochs 13 and 21.
- **DenseNet-121 finished all three runs (6 Nov, 01:34–06:00 MST, G4, ~4.5 h).** That covers screening (seed 13) and headline (seeds 13, 42). Then the runner itself crashed: DenseNet's cells set `_now = datetime.datetime.now(...)` in the shared namespace, which replaced the runner's `_now()` helper, so the queue stopped before Swin-L.
  - **Fix:** the runner's state now lives inside `run_queue()`, and the cwd is reset before each model. Tested in IPython with fake notebooks that clobber `_now`, `status`, `name` and the cwd and that raise errors. The old runner failed that test; the new one passes.
  - DenseNet-121 left the queue, so it is now Swin-L → Swin V2-B → ConvNeXt V2-B → RAD-DINO.
  - The training code and tag are unchanged; only the runner cell changed.
  - The full DenseNet run log is in `results/densenet121/logs/`.
- **Swin-L started 6 Nov, 08:33 MST** (re-run runner cell, G4). Screening: 597 steps/epoch at 0.272 s/step, about 3 min/epoch; val AUC 0.671 → 0.712 → 0.730 over epochs 1–3.
- **Pre-flight of the three `transformers` models under transformers 5.13.1** (the Colab runtime's version; Ark+ never used transformers). Run on the Mac in an isolated venv: torch 2.11.0, timm 0.5.4, numpy 2. Each model was built through the tagged `models.py`:
  - Swin V2-B, ConvNeXt V2-B, RAD-DINO: every encoder tensor equals the downloaded Hub checkpoint (471, 378 and 223 tensors), so no weight is silently re-initialised. Only the Hub classifier head is unused (Swin V2-B, ConvNeXt V2-B).
  - All parameters load as float32. transformers 5 loads in the checkpoint's stored dtype, and all three checkpoints are stored in fp32.
  - A 320 px forward and backward pass gives [B, 14] logits and finite gradients, in fp32 and in each model's autocast dtype (CPU).
  - RAD-DINO's `mask_token` gets no gradient. It is used only in masked-image pretraining and AdamW skips it. This is expected.
  - Not tested: CUDA numerics, speed and memory. Those come with the real runs.
- **The G4 server disappeared at 09:16 MST (6 Nov), 8 h 20 min after it was created at 00:56.** The VS Code Colab log shows no "Remove Server" command: the assignment count just went from 1 to 0 between 09:14 and 09:16. Drive unmounted under the running kernel, and Swin-L screening crashed writing epoch 15's table (`FileNotFoundError`).
  - **Drive state is consistent:** the epoch table has 14 rows (row 14 matches the log), `_last.pth.tar` (2.34 GB) finished uploading at 09:15:59, and the best checkpoint is epoch 13 (val AUC 0.7981). A resume restarts at epoch 15, so only that one epoch (~3 min) is lost.
  - Session-1 log saved to `results/swinl/logs/`. Balance after: 516.4 units, 0/h.
  - To resume: new G4 server (runtime 2026.07) → **Run All** (a fresh server has nothing installed, so re-running only the last cell won't work).
- **Session 2 (G4 assigned 13:37 MST, ended ~21:37 MST, 7 h 59 min):** resumed Swin-L screening exactly at epoch 15 and finished it, including its test. Headline seed 13 finished all 30 epochs (13.4 min/epoch). Seed 42 had finished epoch 1 when the server ended. Its epoch-1 checkpoints were still uploading and never reached Drive (only its 1-row epoch table did), so seed 42 restarts from scratch with the same seed. Second ~8 h end in a row, so CLAUDE.md now records the ~8 h limit. Log saved to `results/swinl/logs/`. Balance after: 437.7 units.
- **Session 3 (G4 "g4" assigned 23:16 MST; runner started 23:24).**
  - Getting there: an A100 was picked first by mistake and removed, and the Drive sign-in failed because "Continue" was clicked before the browser step finished. The Drive cell now retries (commit 8b8b781, pushed). VS Code kept a disposed kernel controller ("notebook controller is DISPOSED"); a window reload fixed it.
  - The runner skipped Swin-L screening (trained and tested) and headline seed 13 (in `models.log`). Seed 42 started from scratch, since no checkpoint of it had reached Drive.
  - **Seed 42's data stream differs from the session-2 attempt.** First-step loss was 0.7231 now vs 0.7312 then. The model initialisation is identical, because `engine.py` seeds right before building the model.
    - Why: the train DataLoader is created once per experiment with `persistent_workers=True`. Its shuffle order and its workers' augmentation RNG therefore depend on whether an earlier run (seed 13) used the loader in the same process.
    - Ark+ and DenseNet ran seed 42 right after seed 13 in one process; Swin-L's seed 42 runs in a fresh one. The same applies to any resumed run (e.g. Swin-L screening from epoch 15): workers respawn, so the augmentation stream after the resume differs from an uninterrupted run.
    - Nothing in the protocol (seeds 13/42, recipe, data) changes. These runs just aren't bit-reproducible. State it in the manuscript's reproducibility note if needed.
  - **Ended at ~01:15 MST (7 Nov): the laptop lid was closed at 00:59** (clamshell sleep), so VS Code disconnected and Colab ended the server about 15 min later. The ~15 min comes from the balance: 428.1 at 00:05 → 416.4 at 01:27 = ~70 min of G4.
  - Drive was consistent at the end: seed 42 had 7 of 30 epochs (table row 7 = log epoch index 6, val AUC 0.82701). Its best and `_last` checkpoints finished uploading at 01:01 and 01:02 MST. Only epoch 8 was lost.
  - Log saved to `results/swinl/logs/`.
- **Session 4 (G4 "G4-1" assigned 01:32 MST, 7 Nov; Swin-L resumed exactly at epoch 8, best 0.82701).**
  - At 02:51 VS Code lost its connection: the server's Jupyter address returned 404, the cell showed "Failed to connect to the remote Jupyter Server", and VS Code disposed its local kernel. The Mac stayed awake.
  - **The server kept training anyway.** Colab still listed it, and it was still charging. The seed-42 epoch table on Drive gained row 13 at 03:01 MST.
  - So a VS Code disconnect alone doesn't stop training; the lid-closure case differed because the whole Mac, including the Colab extension, went to sleep.
  - Progress from here is followed through Drive and the Colab extension log, since the notebook no longer receives output.
  - **The server then ended at ~03:01 MST, about 10 min after the disconnect,** right after epoch 13 was saved. The Colab log showed it listed at 02:56:42 and gone by 03:01:42. Same pattern as the lid closure: once the kernel connection is gone, Colab ends the server within ~10–15 min.
  - Drive at the end: 13 epoch-table rows and `_last.pth.tar` updated at 03:01. Log saved to `results/swinl/logs/` (session 4).
  - The VS Code-side logs show no cause: token valid (refreshed 02:27), same endpoint, Mac awake. Most likely Colab reclaimed the pay-as-you-go G4 (server age 1 h 18 min); not confirmed.
- **Session 5 (G4 assigned 03:15 MST, runner 03:20).** Resumed at `epoch=0012 (best val_auc so far=0.85026)`, not 0013. So the `_last.pth.tar` that survived on Drive was epoch 12's: epoch 13's upload never completed. Epoch 13 is redone, and the engine trims the epoch table to 12 rows on resume.
  - Seed 42 finished all 30 epochs on this server (no further loss). Best val AUC 0.86250 at epoch index 28. Both headline seeds were tested, and the runner printed `RUNNER: SwinL finished 2026-11-07T14:41:37+00:00` (07:41 MST), then started Swin V2-B on the same server. Balance at 07:42: 357.0 units.
- **Swin-L done (7 Nov 2026).** Screening (seed 13) and headline (seeds 13, 42) are trained and tested.
  - Filed in `results/swinl/` (results txt, `models.log`, epoch tables, 5 env jsons, session 1–5 logs). Fetched from Drive through the Drive connector; every file's size matches Drive.
  - Checked against the run logs: all 90 epoch-table rows match a logged val_loss (±0.00005 rounding), and the test mAUCs match: screening 0.7355, headline 0.7822 / 0.7843.
  - `results/paper/` rebuilt with Ark+, Swin-L and DenseNet-121.
  - Checkpoints and prediction CSVs are still only on Drive (`ark_plus_chexpert_checkpoints/Models/Classification/CheXpert/_protocol1_swinl_*`).
- **Swin V2-B started 07:41 MST (7 Nov), session 5.**
  - It builds `microsoft/swinv2-base-patch4-window12-192-22k` through transformers. The load report lists only the hub classifier head as unexpected.
  - The "Swin-B (224, window7) built OK" line comes from the notebook's timm install check, not the trained model.
  - Speed: ~0.47 s/step, versus 0.27 for Swin-L.
  - Screening epochs take 4 min 45 s (597 steps, plus validation and two 1.04 GB checkpoint writes).
- **Session 5 ended at ~09:05–09:10 MST, after a second proxy 404.**
  - At 08:40:06 VS Code lost the server, exactly as in session 4: `/api/kernels` returned 404, the cell showed "Failed to connect to the remote Jupyter Server", and the Mac was awake on AC.
  - Training continued on the server for ~27 min, and Drive kept receiving epoch rows and `_last` checkpoints. Colab then dropped the assignment between the 09:05 and 09:10 polls. Server age at the end: ~5 h 50 min.
  - Pattern so far: once VS Code loses the kernel connection, Colab ends the server 10–30 min later. Cause still unknown.
  - **Drive at the end:**
    - Swin V2-B screening has 18 of 30 epochs. `_last` (index 17) finished uploading at 09:07:34.
    - The best checkpoint is index 11 (val AUC 0.8701), saved 08:39:21. No later epoch beat it.
    - A resume starts at index 18; at most part of one epoch is lost.
  - **Reading Drive timestamps:** the notebook file on the Mac lags the server by up to an epoch. Map epoch-table rows by file size (e.g. 667 B = 12 rows), not by the last line visible in VS Code.
  - Log saved to `results/swinv2b/logs/` (session 5). Balance after: 342.8 units, 0/h.
- **Session 6 (12:51–19:12 MST): Swin V2-B screening finished; headline paused for Ian's travel.**
  - The runner skipped Swin-L correctly: no retraining, no re-testing. Swin V2-B printed `resumed at epoch=0018 (best val_auc so far=0.87010)`.
  - Screening: epochs 18–29 ran; none beat index 11 (0.8701). Test mAUC 0.7895 (one seed). The test pass took 13 min 35 s.
  - Headline seed 13: 13 of 30 epochs done (indices 0–12), at 23.3 min per epoch. Best val AUC 0.8657 at index 5, saved 16:26:55.
  - Ian interrupted the cell and removed the server at 19:12:46.
    - The epoch table (13 rows) finished uploading at 19:08:48, and `_last` (index 12, 1,043,610,853 B) at 19:09:52, both before the stop.
    - A resume starts at index 13; about 3 min of training was lost.
  - The "headline (3 seeds …)" print is an old label. `SEEDS_HEADLINE = [13, 42]`.
  - Still to run for Swin V2-B: 17 epochs of seed 13 + 30 of seed 42 ≈ 18.2 h, plus two ~14-min tests ≈ 190 units.
  - Log saved to `results/swinv2b/logs/` (session 6). Balance after: 279.1 units, 0/h.
- **Session 7 (8 Nov, 08:33–16:31 EST; Ian travelling, Mac on Eastern time): Swin V2-B headline seed 13 finished.**
  - The resume printed `resumed at epoch=0013 (best val_auc so far=0.86568)` as expected.
  - Seed 13 finished all 30 epochs. The epoch table (30 rows) was saved 15:31:48 EST and `models.log` lists run_0. Best is still index 5 (0.8657).
  - Seed 42 (run_1) started from scratch (`no checkpoint found`).
    - Index 0 had val AUC 0.7905; index 1 had 0.8661 (best).
    - `_last` (index 1) was saved 16:20:29 EST.
  - Colab ended the server at ~16:31 EST, after 7 h 58 min (the usual 8-h limit; not removed by hand). Epoch 2 was at step 1800/2975, so ~14 min was lost.
  - A resume starts seed 42 at index 2.
  - Still to run for Swin V2-B: 28 epochs ≈ 10.9 h, plus two ~14-min tests ≈ 115 units.
  - The previous Claude session's background tasks (caffeinate, watchers) stopped when it closed; they were restarted at 15:28 EST.
  - Log saved to `results/swinv2b/logs/` (session 7). Balance after: 198.7 units, 0/h.
- **Session 8 (8 Nov 18:09 – 9 Nov 00:59 EST): Swin V2-B seed 42, indices 2–18.**
  - The resume printed `resumed at epoch=0002 (best val_auc so far=0.86610)`.
  - Best stayed at index 5 (0.86783); indices 6–18 did not improve.
  - Ian bought 500 units during this session.
  - Ian stopped the server by hand at 00:59, right after index 18's `_last` finished uploading (00:58:10), so that a fresh ~8-h server would run overnight. About 300 steps of index 19 were lost.
  - Log saved to `results/swinv2b/logs/` (session 8). Balance after: 630.7 units.
- **Session 9 (9 Nov, from 01:02 EST): Swin V2-B finished; ConvNeXt V2-B started.**
  - The resume printed `resumed at epoch=0019 (best val_auc so far=0.86783)`. Screening and seed 13 were skipped, not retrained.
  - Seed 42 finished all 30 epochs (best still index 5). Both headline tests ran, and the runner printed `RUNNER: SwinB finished 2026-11-09T11:04:31+00:00` (06:04 EST).
  - Held-out test, headline: AUC 0.8085 (seed 13) and 0.8064 (seed 42), i.e. 0.806–0.809. Screening test AUC 0.7895.
  - Best validation epochs (0-based index): screening 11; headline 5 and 5.
  - Results filed to `results/swinv2b/`: 2 results files, 3 epoch tables, 2 `models.log`, 5 env files. Sizes match Drive. All 5 env files show bf16, `protocol1-baselines-v1`, batch 64, and split fingerprints identical to Swin-L's. `results/paper/` rebuilt; its Swin V2-B rows match the run log.
  - Checkpoints and prediction CSVs are still only on Drive (`swinb_chexpert_checkpoints/`).
  - ConvNeXt V2-B started at 06:04 EST on the same server, from scratch (`no checkpoint found` for screening). Balance at 06:05: 581.1 units.
  - Swin V2-B part of the log saved to `results/swinv2b/logs/` (session 9).
  - ConvNeXt V2-B speed: 0.366 s/step (screening epoch ≈ 3.6 min, headline epoch ≈ 18.2 min). Estimated total ≈ 20.5 h ≈ 205–215 units.
  - ConvNeXt V2-B screening finished: best val AUC 0.87259 at index 4; held-out test mAUC 0.7856. Headline seed 13 (run_0) started from scratch.
  - Colab ended the server at 09:12 EST, after 8 h 10 min. Headline seed 13 had 3 epochs (indices 0–2; best 0.86971 at index 1). `_last` (index 2) finished uploading at 09:00:45. Index 3 was at step 2050/2975, so ~13 min was lost. A resume starts seed 13 at index 3.
  - Full log saved to `results/convnextv2/logs/` (session 9). Balance after: 549.3 units.
- **No G4 available, 9 Nov 12:12 EST → 10 Nov 13:01 EST (last failed request).** 15 G4 requests failed in the VS Code Colab log (`WaitOperationTimeoutError ... timed out after 200s`, later `DEADLINE_EXCEEDED`). No server was assigned and nothing was charged (balance stayed 549.25).
  - **Decision (Ian, 9 Nov): G4 only.** No A100 or L4 fallback, so that no GPU change has to be reported. If no G4 is free, wait and retry.
- **Session 10 (11 Nov, from 02:01 EST): ConvNeXt V2-B headline seed 13 resumed.**
  - G4 assigned at 02:01 EST, runtime 2026.07, torch 2.11.0+cu128 (same as every earlier session). Code tag `protocol1-baselines-v1`, all 5 md5s match.
  - Swin-L, Swin V2-B and the ConvNeXt V2-B screening were skipped as finished. Headline run_0: `=> resumed at epoch=0003 (best val_auc so far=0.86971)`, an exact resume from `_last`.
  - Speed 0.365 s/step. Index 3 finished at 02:26 EST (val AUC 0.8595, no improvement); `_last` and the epoch table (4 rows) were on Drive at 02:26:37. Balance at 02:26: 545.5 units.
  - Colab ended the server at about 10:01 EST, after 7 h 59 min. Headline seed 13 has 29 of 30 epochs (indices 0–28). Best is still 0.86971 at index 1; no later epoch improved it (val AUC 0.7569 at index 28). Index 29 was at step 100/2975.
  - Drive after the end: epoch table 29 rows (15:00:44Z); `_last` rewritten at 15:01:14Z (1,053,063,445 B), seconds before the server went away. A resume should print `resumed at epoch=0029`; check it.
  - Full log saved to `results/convnextv2/logs/` (session 10). Balance after: 469.2 units (80.0 used this session).
- **Session 11 (11 Nov, from 14:57 EST): ConvNeXt V2-B seed 13 finished; seed 42 indices 0–23.**
  - `resumed at epoch=0029 (best val_auc so far=0.86971)`. Index 29 did not improve, so seed 13 (run_0) finished with best 0.86971 at index 1.
  - Seed 42 (run_1) started from scratch. Best 0.87374 at index 3; indices 4–23 did not improve (val loss rising from index 10).
  - Ian ended the server by hand at about 22:38 EST, after index 23's epoch table (24 rows) and `_last` were on Drive, to get a fresh ~8-h server.
  - Log saved to `results/convnextv2/logs/` (session 11).
- **Session 12 (11 Nov 23:09 – 12 Nov ~00:59 EST): seed 42 indices 24–27.**
  - Three G4 requests failed first (22:52, 22:59, 23:05 EST); a G4 was assigned at 23:09.
  - The first Run All failed: the title, nvidia-smi and section-1 (Google Drive) cells had been deleted from `Run_All_Baselines_Colab.ipynb`, so Drive was never mounted. The runner then created a local `/content/drive`, and every model failed with `Mountpoint must not already contain files`.
  - Fix (not yet committed): the deleted cells were restored from git. The Drive cell now moves a local, unmounted `/content/drive` aside before mounting, and the runner stops at once with an assert if Drive is not mounted.
  - Run All then resumed: `resumed at epoch=0024 (best val_auc so far=0.87374)`.
  - The Mac's lid was closed at 00:46 EST on battery, so the Mac slept (`Clamshell Sleep`). Colab ended the server; VS Code found it gone at 00:59. `caffeinate` does not stop lid-close sleep.
  - Index 27 finished while the Mac was asleep: epoch table 28 rows (05:48:46Z) and `_last` (05:49:17Z, 1,053,062,485 B) on Drive. Index 28 was lost part-way (~10 min).
  - Log saved to `results/convnextv2/logs/` (session 12). Balance after: 370.9 units.
- **Session 13 (12 Nov, from 01:01 EST): ConvNeXt V2-B finished; RAD-DINO started.**
  - `resumed at epoch=0028 (best val_auc so far=0.87374)`. Indices 28–29 did not improve.
  - Both headline tests ran; `RUNNER: ConvNeXtV2 finished 2026-11-12T07:08:37+00:00` (02:08 EST).
  - Held-out test, headline: AUC 0.7899 (seed 13) and 0.8070 (seed 42), i.e. 0.790–0.807. Screening test AUC 0.7856.
  - Best validation epochs (0-based index): screening 4; headline 1 and 3. Val loss rises steeply in late epochs (final val loss 0.720 and 0.678), so later epochs overfit.
  - Results filed to `results/convnextv2/`: 2 results files, 3 epoch tables, 2 `models.log`, 5 env files. Sizes match Drive. All 5 env files show fp16, batch 64, RTX PRO 6000, and code md5s and split fingerprints identical to Swin-L's. Best val AUC and test mAUC match the run log. `results/paper/` rebuilt (backup of the previous version kept outside the repo); only the ConvNeXt V2-B rows changed.
  - Checkpoints and prediction CSVs are still only on Drive (`convnextv2_chexpert_checkpoints/`).
  - RAD-DINO started at 02:08 EST on the same server, from scratch (`no checkpoint found` for screening): fp16, 1 × 64 images per step.
  - RAD-DINO speed: 0.138 s/step; screening epoch ≈ 1.7 min (index 2 val AUC 0.85034). Estimate, not measured: headline epoch ≈ 7–7.5 min; all of RAD-DINO ≈ 8.5–9 h ≈ 85–90 units. Balance at 02:09: 359.7 units.
  - RAD-DINO screening training finished at 02:50 EST: best val AUC 0.87044 at index 8; held-out test mAUC 0.8015.
  - Headline seed 13 (run_0) finished all 30 epochs at 06:18 EST: best val AUC 0.88033 at index 3. Measured headline epoch ≈ 6.6 min.
  - Seed 42 (run_1): indices 0–22 done (best 0.87334 at index 3); `_last` saved 08:56 EST, epoch table 23 rows.
  - Colab ended the server at 09:01 EST (the usual ~8-h limit; Mac awake on AC, lid open). Index 23 was at step 2800/2975, so ~6 min was lost.
  - Log saved to `results/raddino/logs/` and `results/convnextv2/logs/` (session 13). Balance after: 291.0 units.
- **Session 14 (12 Nov, 12:35 – 13:52 EST): RAD-DINO finished. All 5 baselines are done.**
  - The first G4 request (12:35) timed out in VS Code at 12:38 (`LongRunningOperationError ... DEADLINE_EXCEEDED`), but Colab assigned the server anyway at ~12:39. VS Code never stored it, so the notebook showed "Select Kernel" with no Colab server to pick, while Colab billed 10.05/h for it.
  - **Colab: Remove Server** is hidden until VS Code owns a server (`enablement: colab.hasAssignedServer`), and **Auto Connect** would have created a new *CPU* server (it only reuses servers VS Code stored). Fix: New Colab Server → G4 (`nbg4`, 12:46), then **Colab: Remove Server** → the stranded one, listed as "Untitled" / "Colab Web Server" (removed 12:47). Then **Select Kernel → Colab → nbg4 → Python 3 (ipykernel)**. The "Select a Python Environment" list shows only the Mac's local Pythons; use its ← arrow to reach the Colab entry.
  - A VS Code window reload at 12:40 stopped the Claude session's background tasks (caffeinate, watchers); they were restarted.
  - Run All at 12:56: `resumed at epoch=0023 (best val_auc so far=0.87334)`. Earlier models, RAD-DINO screening and seed 13 were skipped as finished. Indices 23–29 did not improve.
  - Both headline tests ran; `RUNNER: RadDino finished 2026-11-12T18:52:17+00:00` (13:52 EST), then `RUNNER: queue complete`.
  - Held-out test, headline: AUC 0.8149 (seed 13) and 0.8162 (seed 42), i.e. 0.815–0.816. Screening test AUC 0.8015.
  - Best validation epochs (0-based index): screening 8; headline 3 and 3. Lowest val loss at index 3 (0.3664) and 2 (0.3638); final val loss 0.716 and 0.722, so later epochs overfit.
  - Results filed to `results/raddino/`: 2 results files, 3 epoch tables (30 rows each), 2 `models.log`, 2 env files. Sizes match Drive. Both env files differ from ConvNeXt V2-B's only in time and model name (fp16, 1 × 64, RTX PRO 6000, same code md5s and split fingerprints). Best val AUC and test mAUC match the run log. `results/paper/` rebuilt (backup kept outside the repo); only RAD-DINO rows were added.
  - Checkpoints and prediction CSVs are still only on Drive (`raddino_chexpert_checkpoints/`).
  - Log saved to `results/raddino/logs/` (session 14). Balance at 13:53: 280.7 units.
  - The server stayed assigned, idle, until it was removed at 20:47 EST (~7 h, ~69.5 units). Balance after: 211.2 units.

## 2026-11-05: read this first

**Golden rule:** the submitted abstract and supplemental PDF cannot change, and everything follows them. See `PROTOCOL.md` → "Golden rule" for the decisions taken under it. In short: the LR-scheduler behaviour and `engine.py`'s metric code stay exactly as Ark+ ran; the test set is the held-out 15% only; RAD-DINO's batch size is now 64.

What was found and changed in this session:

1. **LR schedule.** `engine.py` calls `lr_scheduler.step(val_loss)`. timm 0.5.4 reads that as the epoch number, so the LR never leaves warmup: ≈2.0–2.5e-5 after epoch 1, no decay (Ark+'s epoch tables). This is inherited from upstream Ark (`Ark_MICCAI2023/engine.py` does the same). **Kept on purpose, so don't fix it.**
2. **Table 3 = `engine.py`'s test-fit metrics.** The submitted Table 3's F1, Sensitivity, Accuracy and MCC equal `results/arkplus/_protocol1_arkplus_headline_results.txt` exactly, with Youden thresholds fit on the test labels (bug #8 below). Figure 1 is the validation-tuned analysis. **Don't "fix" bug #8 in `engine.py`/`utils.py`**, or the baselines stop being comparable with Table 3.
3. **Ark+'s screening run on Drive was altered on 2026-08-05.** Re-running the baseline cell with `resume=True` reloaded the finished run's best checkpoint and retrained from there, three times. The Drive screening checkpoint now gives test mAUC 0.7922 (the protocol run gave 0.7914), its results file has 4 test blocks, and the early epoch-table rows are gone. The headline run_0 epoch table on Drive was cut to 2 rows; the headline checkpoints are intact. **The Mac copies (`checkpoints/arkplus/`, `results/arkplus/`, from the 4 Aug export) are the clean originals.** Also check whether the abstract's class-weighted BCE comparison (plain screening F1 at 0.5) used the altered checkpoint.
4. **`engine.py` resume and test fixes.** These don't change any number from an uninterrupted run; that was verified byte-for-byte against the old engine on CPU with a stubbed model:
   - runs already in `models.log` are skipped, never retrained;
   - an interrupted run resumes exactly from `<run>_last.pth.tar` (written every epoch, deleted at the end);
   - a finished experiment isn't re-tested;
   - duplicate `models.log` lines are tested once.
   - **Bug #11's real cause** was code, not stale files: cached test CSVs already hold only the 5 reported classes, and the test step subset them again with 14-class indices. Any re-run that found its own cached predictions crashed with that `IndexError`. Fixed.
5. **Split verified.** Rebuilding the split from CheXpert-small `train.csv` with the protocol's code reproduces Ark+'s held-out `gt.csv` row for row: held-out test 33,055 images / 9,681 patients; train pool 190,359 / 54,859; screening subset 38,186 / 10,971; valid 234. Every baseline notebook now asserts these counts before training.
6. **Baseline notebooks** (SwinL, SwinB, DenseNet121, RadDino, ConvNeXtV2):
   - the split guard above;
   - an `env_<model>_<utc>.json` record of torch/timm/transformers versions and md5s of the training code;
   - RAD-DINO batch size 32 → 64;
   - `args.init` labels corrected (RAD-DINO / ConvNeXtV2 always loaded their pretrained weights; the label said "random").

   The config cells now differ from Ark+'s only in model identity, plus Swin V2-B's bf16.
7. **`AllModels_Gaps_Colab.ipynb`** runs Figure 1's analysis for all six models and refuses to continue unless it re-derives Figure 1 for Ark+. Checked locally with the clean Ark+ seed-13 checkpoint: 0.5 → 0.8603 / 0.3194; Youden → 0.6634 / 0.8351; F1-optimal → 0.7180 / 0.7275 (accuracy / sensitivity; Figure 1: 0.86/0.32, 0.66/0.84, 0.72/0.73); T = 1.634 (PDF: "≈1.6").

(The training-code fingerprint listed here before was superseded on 2026-11-06; see below.)

Ark+ wall-clock times, from Drive file timestamps: screening ≈1.3 h, each headline seed ≈6.5–7 h.

## The deadline this is actually for

**SPIE Medical Imaging 2027, Computer-Aided Diagnosis track.** Verified via live
web search (not assumed):
- Abstract + required 2-4 page PDF: **5 August 2026**
- Acceptance notification: ~October 2026
- Award application + preliminary manuscript: 27 November 2026
- Final manuscript for proceedings: **27 January 2027**
- Conference: 14-18 Feb 2027, Vancouver BC

The 5 August date is the binding near-term constraint. Everything after
acceptance has a ~5.5 month runway — most of the deferred work (Log-CPB, GRN,
LoRA, RAD-DINO distillation) is legitimately for that window, not now.

## What this project actually is

Baseline comparison of 6 chest-X-ray classification architectures on CheXpert
(Ark+/Swin-L, SwinL-no-pretrain, Swin V2 Base, DenseNet-121, RAD-DINO, ConvNeXt
V2) under one frozen, identical protocol, plus a small number of "gap"
experiments (calibration/thresholds, asymmetric loss) that turn it from a pure
benchmark table into a publishable CAD paper. Framing: **questions, not
claims** — e.g. "does Ark+ still need a long-tail-aware loss?" not "we propose
X." This framing was explicitly requested and matters for review — see
`PROTOCOL.md`'s deviations table for what "frozen" actually means in practice.

## Compute environment

- GPU: **NVIDIA RTX PRO 6000 Blackwell Server Edition, 96GB GDDR7** — accessed
  through a standard Colab GPU tier that Google's own UI calls "G4" (this is
  *not* the same as AWS's G4 instance family, which is T4-based — a source of
  real confusion earlier in this session, resolved by directly checking specs).
  96GB means batch-size/OOM is basically not a constraint for any of these 6
  models.
- Platform: standard Colab (not Enterprise, not a custom/local runtime) — so
  everything Colab-specific in the notebooks (`google.colab.drive`, the
  interactive Kaggle-credential prompt, `/content/...` paths) works normally.

## Code flow — important operational detail

Code changes go: **local edit → git commit/push to
`github.com/fei7fei/chexpert-baselines` → manually resync to
`G:\My Drive\Project\models\Repos\ark_plus_repo\Ark_Plus\Finetuning`**. The
Colab notebooks pull their code from **Drive**, not git, directly (see cell 4 of
any `*_Colab_Baseline.ipynb`). Git push alone is *not* enough to make a change
live in Colab — this was missed at least once this session, causing a stale
Drive copy to run for a while. Always resync after pushing a Finetuning/ change:

```powershell
robocopy "A:\Project\models\Repos\ark_plus_repo\Ark_Plus\Finetuning" "G:\My Drive\Project\models\Repos\ark_plus_repo\Ark_Plus\Finetuning" /E /Z /MT:8 /R:2 /W:5 /XD __pycache__
```

Also: an already-running Colab session won't pick up a Drive update either,
because cell 4 only copies code `if /content/chexpert_code doesn't already
exist`. Picking up a code change requires a full **Runtime → Restart session**,
not just re-running cells.

## Real bugs found and fixed this session (worth knowing so they aren't rediscovered)

1. **Held-out-test-set leak**: the training loop was evaluating per-epoch
   metrics on the *test* set and using those numbers to report "best epoch" —
   defeats the point of holding it out. Fixed: per-epoch metrics (and now
   checkpoint selection) run on validation only; test is touched once, after
   training, on the one selected checkpoint.
2. **Checkpoint pickling crash**: `best_val_auc` was a numpy scalar
   (`meanAUC()` returns `np.mean(...)`), which breaks `torch.load`'s
   `weights_only=True` default in PyTorch ≥2.6. Fixed by casting to a plain
   `float()` before storing in the checkpoint dict.
3. **ConvNeXt V2 crashes under bf16** ("no cuDNN engine found" for its
   depthwise convs) — verified, fp16 avoids it. This model is the one fp16
   exception... but:
4. **Swin V2 crashes under fp16** — its cosine attention L2-normalizes Q/K
   before the dot product; normalizing near-zero-norm vectors underflows
   fp16's narrow range (verified: 22/473 grad tensors go non-finite). bf16 is
   clean. So Swin V2 is the mirror-image bf16 exception to ConvNeXtV2's fp16
   exception — both real, hardware-forced, not preferences.
5. **`transformers`' `Swinv2Config.hidden_size` is simply wrong** for this
   checkpoint (reports 768; actual pooled feature is 1024-dim). Fixed by
   computing `embed_dim * 2**(num_stages-1)` instead of trusting the config
   attribute.
6. Per-batch training time was suspiciously perfectly flat (0.136s, zero
   jitter over 950 batches) before this session's speedup changes — a strong
   signal of a CPU-bound (dataloader-starved) step, not a GPU-bound one.
   `args.workers` was only 2. Bumped to 8 + `persistent_workers` +
   `prefetch_factor=4` + `non_blocking=True` transfers. **Not yet verified for
   actual speedup on the target hardware** — only confirmed correct
   (no crashes) on different local hardware. The real test is the next
   restart's per-batch timing.
7. **STOP-THE-LINE, found 2026-08-03: Ark+ was never actually loading Ark+
   weights.** `ArkPlus_Colab_Baseline.ipynb`'s cell 12 had `USE_ARK_WEIGHTS =
   False` hardcoded, and cell 14 (rewritten by the frozen-protocol pass)
   never referenced `CKPT_PATH`/`USE_ARK_WEIGHTS` at all — it unconditionally
   set `args.pretrained_weights = None`. So Ark+ and SwinL were training as
   the exact same random-init model. Three real bugs, now fixed:
   - Cell 12: `USE_ARK_WEIGHTS` flipped to `True`.
   - Cell 14: now sets `args.init = "ark" if USE_ARK_WEIGHTS else "random"`,
     `args.pretrained_weights = CKPT_PATH`, `args.scale_up = True`.
   - `models.py`'s `swin_large` pretrained-load branch hardcoded
     `window_size=7`, ignoring the `_swin_window_size()` helper the
     random-init branch already used correctly — 320px needs `window_size=5`,
     not 7. Fixed to call the same helper. Separately, `load_pretrained_weights()`
     only filtered `attn_mask` keys for the window-size change, not the also
     window-size-dependent `relative_position_bias_table`/`relative_position_index`
     — `strict=False` doesn't save a same-key-different-shape error, only
     missing/unexpected keys. Added a shape-mismatch filter (same pattern
     already used in `_load_swin_pretrained_filtered` elsewhere in the file).
   - The real checkpoint (`Ark6_swinLarge768_ep50.pth.tar`, requires the
     Google Form request in the Ark repo README — not downloadable any other
     way) is now on Drive at `ark_plus_chexpert_checkpoints/`. **Verified
     locally**: loads with only expected missing keys (window-geometry
     buffers + `head.weight`/`head.bias`) and expected unexpected keys
     (Ark's pretraining-only `projector`/`omni_heads.*`, correctly dropped)
     — the actual backbone (patch embed, attention, MLP, norms) transfers
     cleanly. This was the single highest-priority item in the reconciled
     plan (v3 §1.1) — without it there was no real Ark+ in the comparison,
     and the Ark+-vs-SwinL pretraining control (the paper's strongest claim
     per v3 §5.1) didn't exist.
   - **Follow-up trap, also caught same day**: a stale checkpoint
     (`_protocol1_arkplus_screening_run_0.pth.tar`, 1 epoch, trained *before*
     this fix under the random-init bug) was still sitting on Drive. With
     `args.resume=True`, simply running the notebook would have silently
     resumed from that contaminated state instead of starting fresh from the
     real Ark+ weights — quietly undoing the whole fix. Deleted it (and its
     `_run_0_epoch_table.csv`) before any real run started. **If Ark+
     training is ever restarted from scratch, check for and clear any
     pre-fix checkpoint under this exp_name first** — `args.resume=True`
     will not warn you if it picks up a bad one.
8. **`engine.py`'s test-time F1/Recall/Accuracy leak the held-out test set
   into threshold selection** (found while building Gap #1): the Youden's-J
   threshold used to binarize predictions is picked from the *test* set's
   own labels (`meanF1(y_test, p_test)` etc.), then that same set is scored
   with it — same category of leak as bug #1 above, just for thresholds
   instead of checkpoint selection. AUC is unaffected (threshold-independent);
   F1/Recall/Accuracy as currently reported by the base training notebooks
   are optimistically biased and **should not be used as headline numbers**.
   Not yet fixed at the source (`engine.py`) — instead, `ArkPlus_Gaps_Colab.ipynb`
   (Gap #1) computes the leak-free version post-hoc: thresholds fit on
   validation only, applied once to test. If time allows, the same fix
   (separate val-fit threshold from test-time scoring) should go into
   `engine.py` itself so all 6 models' base pipeline numbers stop leaking,
   not just Ark+'s Gap #1 analysis.
9. **`torch.load` crashes on Colab's PyTorch (>=2.6) but not locally (2.5.1)** —
   found while actually running Ark+ in Colab. PyTorch 2.6 flipped `torch.load`'s
   `weights_only` default to `True`, which can't unpickle numpy scalars
   present in checkpoint dicts (`epoch`, `lossMIN`, etc.). This is **not**
   Ark+-specific: it hit every unguarded `torch.load` in the pipeline —
   `models.py`'s pretrained-checkpoint load (the Ark6 checkpoint itself),
   `trainer.py`'s `test_classification()` (final test-set reload, used by
   **every** model), and `engine.py`'s resume logic (used by every model,
   since `args.resume=True` everywhere). All three, plus the equivalent load
   in `ArkPlus_Gaps_Colab.ipynb`'s Gap #1 cell, now pass `weights_only=False`
   explicitly (safe: these are either our own saved checkpoints or the
   verified, officially-gated Ark+ release, not untrusted files). **Resynced
   to Drive — requires a full Colab Runtime → Restart to take effect**, same
   as any other code change (see "Code flow" above). Since this affects
   every model's resume/test path, not just Ark+, it likely would have hit
   SwinB/DenseNet-121/RadDino/ConvNeXtV2/SwinL too, whenever they first hit a
   resume or test-evaluation step — worth a quick sanity check on whichever
   model runs next, in case another `torch.load` site was missed.
10. **`pos_weight` computed against the wrong label semantics** (found while
    building the class-weighted BCE follow-up test). The first version
    computed `pos_weight = neg_count / pos_count` counting only rows with a
    *definite* 0 or 1 label, excluding uncertain (-1) and blank rows entirely.
    But this protocol trains with `uncertain_label="Zeros"` and
    `unknown_label=0` — both uncertain *and* blank become negative at
    training time. Excluding them from the weight computation understates
    the true negative count badly for any class with lots of uncertain
    labels. Verified against the real CheXpert train.csv: for Atelectasis,
    the buggy formula gave `pos_weight=0.04`; the correct one (matching what
    training actually does) gives `≈5.7` — off by ~140x, and in the wrong
    direction (the buggy version would have *down*-weighted the exact class
    the test was meant to help). Fixed in
    `ArkPlus_AbstractImprovementTest_Colab.ipynb` cell 16: `pos_weight =
    (n - pos_count) / pos_count`, i.e. everything that isn't a definite 1
    counts as negative, matching training-time semantics exactly. Caught
    before the flawed version finished training (interrupted a few epochs
    in), so no wasted GPU time, but this is exactly the kind of bug that
    would have produced a plausible-looking, silently-wrong result if it had
    run to completion.
11. **Stale cached test predictions crashed the plain-BCE screening run** —
    unrelated to bug #10, hit while finishing the screening tier's training.
    `engine.py`'s "start testing" phase checks whether a prediction/`gt.csv`
    already exists for the experiment and, if so, reads the cached file
    instead of recomputing. `_protocol1_arkplus_screening`'s folder had a
    leftover cache from a much older run (before the current "train on all
    14 labels, report on 5" convention), so the cached arrays had 5 columns;
    the current code then tried to index that 5-column array with 14-class
    indices (`test_diseases_5`, which goes up to index 8) → `IndexError`.
    Training itself was fine; only the cache-read shortcut was stale. Fixed
    by deleting the two stale files (`gt.csv` and the experiment's
    prediction `.csv`) so it recomputed fresh. **If any other model's
    screening/headline folder throws the same `IndexError` at the "start
    testing" stage, check for the same stale-cache cause before assuming a
    training bug.**
12. **Notebook cell had a literal newline embedded inside an f-string opener**
    — a self-inflicted bug from editing `ArkPlus_AbstractImprovementTest_Colab.ipynb`'s
    JSON directly: one source-list entry contained an actual `\n` byte
    instead of the two-character escape sequence, so the pasted/executed
    cell read as `print(f"` followed by a real line break — invalid syntax
    outside a triple-quoted string (`SyntaxError: unterminated f-string
    literal`). Root cause was a shell heredoc silently mangling backslash
    escaping during one edit pass. Fixed by writing the replacement through
    a standalone `.py` script file (no shell involved) instead of an inline
    heredoc, and verified by `compile()`-checking every code cell in the
    notebook. **If editing notebook JSON source lists directly again, avoid
    bash heredocs for anything containing `\n`/backslash escapes — write a
    script file instead and verify with `compile()` before telling the user
    it's fixed.**

## Minimal publishable plan — status

Per the original plan doc: 5(-6) baselines + Gap #1 (calibration/thresholds) +
Gap #3 (asymmetric/focal loss) + the free 50-epoch overfitting-dynamics
analysis (now trivial: `idxmax()` on the epoch table, since checkpoint
selection is AUC-based). Nothing built weakens this plan — if anything the
val/test leak fix and the extra SwinL control strengthen it.

**Updated 2026-08-05 (deadline day):**
- **Gap #1 — done.** Built, run, real data. Table 3's Sensitivity column and
  Figure 1 (accuracy-vs-sensitivity by threshold policy) both come from it.
- **Gap #3 (ASL/focal loss) — still not built.** Too much engineering for the
  Aug 5 deadline. A smaller stand-in was built instead: class-weighted BCE
  (one of Ark+'s original 3 stripped components, not a new loss), tested on
  the screening tier only. See "Class-weighted BCE proof-of-concept" below.
  Gap #3 itself is still fully outstanding, deferred to the Jan 2027
  manuscript.
- **The Ark+ headline run is complete** — real weights, 2 seeds, 30 epochs.
  This is the one number in the abstract that's fully protocol-compliant.
- **The other 5 architectures have not been run under this protocol at all.**
  What's in the current PDF for them is pilot data from before the frozen
  protocol existed (see "Data-integrity issues caught before submission"
  below for why that distinction had to be made explicit).
- **The SPIE supplemental PDF itself is built and submission-shaped** — see
  "SPIE supplemental PDF — status" below.

## SPIE supplemental PDF — status

`SPIE_Abstract/spie_supplemental.tex` (compiles to `spie_supplemental.pdf`).
Structure: Title/Authors → Purpose → Methods (frozen protocol table) →
Results (pilot 5-architecture table, then the real Ark+ headline result:
table, threshold-policy figure, calibration finding, the class-weighted BCE
follow-up) → Novel/Breakthrough Aspects → Related Work → Conclusion →
Disclosure of Prior/Concurrent Submissions → References.

Verified as of last compile: **4 pages** (within SPIE's 2-4 page spec —
references start on page 4, so it's within budget even before applying
SPIE's "not counting acknowledgements and references" rule), **Letter size**
(612×792pt, confirmed from the PDF's own MediaBox), **margins** match spec
(0.88in L/R, 1.0in top, 1.25in bottom, confirmed via `geometry`'s verbose
layout report), **zero LaTeX warnings**, every `\cite`/`\bibitem` pair and
every `\ref`/`\label` pair resolves (checked programmatically, not just by
eye) on the last clean compile, 2026-08-05.

**Updated 2026-08-05, later same day:**
- **Authors filled in**: Pei Lin Xie and Yi-an Su, University of British
  Columbia Okanagan (UBCO). Still open: department name and corresponding-
  author email (both currently `[Department]` / `[email]` placeholders).
- **Disclosure of Prior or Concurrent Submissions** — still `[FILL IN —
  required field]`. Only remaining true placeholder in the PDF.
- **A review-audit pass was run against the PDF** (not a rewrite — see
  "External academic-writing skill repos" below for why that distinction
  matters) using an adversarial 8-dimension challenge framework plus a
  5-dimension self-review checklist, both borrowed from third-party Claude
  Code skill repos. Two real, cheap fixes came out of it and are now in the
  PDF: (1) Purpose now discloses up front that only 1 of 6 architectures is
  complete, instead of only becoming clear once the reader reaches Results;
  (2) Table 1's Seeds row now states "reduced from 3" directly in the PDF
  (previously that fact only lived in this file / `PROTOCOL.md`, not in the
  submission itself). Full finding list, including the ones that were
  checked and came back clean, is in this conversation's transcript, not
  duplicated here.
- **`SPIE_Abstract/spie_abstract_text.tex`** — new, separate file. A clean,
  standalone 1-page PDF of just the 200-300 word technical-review abstract +
  keywords, for the user's own reference (SPIE's form wants this as pasted
  text, not a file — this PDF is not itself submitted anywhere). Same
  author block as the main PDF; keep both in sync if authors/affiliation
  change again.
- **The 200-300 word abstract is drafted** (in `spie_abstract_text.tex` and
  this conversation) — built by drafting three versions against three
  different structural methodologies (a direct version, a 5-component
  Background/Purpose/Method/Findings/Implications version, and a
  Challenge→Insight→Contribution version) and merging the strongest parts.
  All three drafts, and the merge, are real data only — no new numbers, just
  restructured prose. One overclaim was caught and fixed during this
  process: an early draft said the remaining 5 architectures "are in
  progress/being trained," which overstates their actual status (not yet
  started, per "Results status" in `PROTOCOL.md`) — corrected to "planned."
- **Still not drafted**: the 50-150 word program-display summary (shorter,
  more audience-facing than the technical abstract — separate SPIE form
  field, not part of any PDF).

## External academic-writing skill repos (used for methodology only, not installed as active tooling)

Two third-party Claude Code skill/plugin repos were cloned to
`~/.claude/external-skills/` on 2026-08-05, at the user's request, to help
draft the abstract and review the PDF:

- `Master-cai/Research-Paper-Writing-Skills` — a lightweight skill (no
  executable code, just `SKILL.md` + reference/example markdown). Also
  copied to `~/.claude/skills/research-paper-writing/` (user scope) so it's
  available as a real invocable skill in future sessions. Its abstract
  template (Challenge→Insight→Contribution) and its `paper-review.md`
  adversarial checklist were both used directly.
- `Imbad0202/academic-research-skills` — a much larger plugin (13-38 agent
  pipeline, hooks, Python enforcement scripts, real CI). **Not activated as
  a live plugin** — `/plugin install` was attempted and found unavailable in
  this specific environment (VSCode-hosted Claude Agent SDK session, not the
  standalone CLI where it may work). Instead, its `abstract_bilingual_agent`
  and `devils_advocate_reviewer_agent` persona files were read directly and
  their *substantive* review/writing methodology applied by hand — their
  machine-oriented orchestration scaffolding (contract JSON, sprint phases,
  synthesizer handoff format) was deliberately not replicated, since it only
  makes sense inside their full pipeline, which isn't running here.
- **If picking this up on a different machine**: neither repo is required
  for anything — everything they contributed (the abstract text, the two
  PDF fixes) is already committed as plain content. They're only relevant
  again if someone wants to draft *new* sections the same way, or actually
  get repo 1 running as a live plugin (would need the standalone CLI and a
  deliberate decision to trust its hooks/scripts — see this conversation's
  transcript for the full risk discussion before doing that).

## Data-integrity issues caught before submission

All three found by comparing an earlier slide/PDF against the underlying
result files — worth knowing about so they aren't reintroduced:

1. **A dataset labeled "Ark+" was actually the random-init (SwinL) run.**
   Proven two ways: it numerically matched a `random_50ep_results.txt` file
   exactly, and no real Ark+ checkpoint existed yet at the time that data was
   produced. A run without Ark+'s pretrained weights loaded is just SwinL —
   there's no such thing as "Ark+ trained from random init," that's a
   contradiction in terms for what makes it Ark+.
2. **An old "SwinB" checkpoint was actually a different, deprecated
   architecture.** Its `relative_position_index` shape (49×49, implying
   `window_size=7`) and patch-embed shape matched old Swin **V1** Base via
   `timm`, not the Swin **V2** Base (`transformers`) that "SwinB" means under
   the current protocol. Kept in the pilot table but explicitly relabeled
   "Swin Transformer V1 Base," not "SwinB," to avoid misrepresenting it as
   the current architecture.
3. **The first pilot table mixed two evaluation methodologies** — 3
   architectures' numbers came from one source, 2 from another, inconsistently.
   Rebuilt from a single consistent source (`results.txt`) for all 5 once the
   inconsistency was noticed.

Also refused, both times asked: stating any architecture is unqualifiedly
"best" (SwinL wins 3/6 pilot metrics but is *last* on sensitivity — the
honest framing is hedged, not a ranking claim), and fabricating a numeric
improvement estimate for any not-yet-run intervention.

## Class-weighted BCE proof-of-concept

Built same-day (Aug 5) as a fast, real alternative to fabricating an
improvement estimate for the abstract's "planned interventions" list — see
bugs #10-12 above for what went wrong building it, and `PROTOCOL.md`'s
"Results status" for where the code and checkpoints live.

**Real result** (1 seed, 20% screening subset, naive 0.5 threshold): F1 rose
substantially on both classes the intervention targets — Atelectasis
0.02→0.33, Consolidation 0.01→0.19 — while AP moved slightly *down* on every
one of the 5 competition classes (−0.01 to −0.02). Read honestly, not as an
unambiguous win: this pattern is consistent with `pos_weight` shifting the
model's output probabilities upward (so more predictions cross a fixed
threshold) rather than actually improving ranking quality, and it may
substantially overlap with what validation-tuned thresholding (already in
the PDF as Figure 1) recovers *without any retraining at all*. Whether
class-weighting adds anything beyond what free threshold-tuning already
gives is genuinely unresolved — flagged as such in the PDF rather than
claimed as a clean additive win. Screening-tier, 1-seed — not a headline-tier
confirmed result.

## Explicit guidance received and followed

- Reviewers expect the 3-seed headline spread specifically; do not reduce
  headline seeds under time pressure, even though epochs can be shortened
  safely (AUC-based checkpoint selection makes a shorter run still valid,
  just with less chance of finding an even-better epoch).
  **Superseded 2026-08-03**: with the Aug 5 abstract deadline 2 days out,
  explicitly decided to override this and cut to 2 headline seeds (13, 42;
  dropped 2024) *and* 30 epochs (down from 50), across all 6
  `Colab_Training_Notebooks/*.ipynb`. This was a deliberate, acknowledged
  trade-off after being reminded of the original guidance — not an oversight.
  If there's runway after the abstract deadline, consider adding the 3rd
  seed back for the final manuscript (27 Jan 2027) to restore the spread
  reviewers expect.
- Frame everything as a question being tested, not a claim of a new method —
  applies to Log-CPB, ASL, GRN discussion equally.
- `CheX-DS` (arXiv:2505.11168) already covers DenseNet+Swin-B+ASL on this
  task — must be read and cited in Related Work, or a reviewer who knows it
  will reject for the omission.

## Open decisions (unresolved as of this file's writing)

1. Warmup epochs: currently 1, plan doc wants 2 ("since 50 epochs") — not yet
   changed, needs a call. Lowest-priority open item in the whole project.
2. ~~Whether to build Gap #1 (calibration/thresholds) now~~ — resolved, built,
   done. See "SPIE supplemental PDF — status" above.
3. Real-world confirmation of the dataloader speedup changes (see bug #6
   above) — needs a fresh Colab restart and a shared progress-log snippet.
   Still outstanding, still low-priority relative to everything below.
4. **New, highest priority**: the other 5 architectures (SwinL, SwinB V2,
   DenseNet-121, RadDino, ConvNeXtV2) still need to actually run under this
   frozen protocol — nothing currently reported for them beyond old pilot
   data. This is the real gap between the Aug 5 abstract and the Jan 2027
   final manuscript.
5. Whether class-weighted BCE's F1 gain (see "Class-weighted BCE
   proof-of-concept" above) is additive over validation-tuned thresholding
   or substantially redundant with it — not yet tested, would need running
   the plain-BCE screening checkpoint through the same threshold-tuning
   analysis Gap #1 already does and comparing.
6. Two PDF placeholders (author info, disclosure statement) — waiting on the
   user, not an engineering task.

## How to pick this up cold

1. `git pull` — gets `PROTOCOL.md`, this file, and every notebook/code change.
2. Read `PROTOCOL.md`'s "Results status" section first — it says, as of
   right now, which of the 6 architectures actually have a real result under
   the frozen protocol (as of 2026-08-05: only Ark+) vs. old pilot data.
3. Check whether any Colab training runs are already in progress (Drive
   folders `<model>_chexpert_checkpoints/` under experiment names
   `_protocol1_<model>_screening` / `_headline`) before starting anything new,
   to avoid an accidental duplicate/colliding run.
4. `PROTOCOL.md`'s "Open items" section is the actual TODO list.
5. The submittable deliverable is `SPIE_Abstract/spie_supplemental.tex` — see
   "SPIE supplemental PDF — status" above for its current state and the two
   remaining placeholders. If asked to work on "the abstract," this file (not
   a separate abstract document) is almost always what's meant — the actual
   200-300 word abstract/50-150 word summary are separate text fields typed
   directly into SPIE's submission form, not yet drafted anywhere in the repo.
