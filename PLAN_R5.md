# Round 5 plan: frozen-to-convergence comparator and the short-record check

Author: Claude (2026-12-18), at the user's request ("do the comparator and the under 5s check and submit jobs for
them"). Follows PLAN_R4.md and DECISIONS.md D-2026-12-18-1. Written before any round-5 job was submitted.

## 1. Situation

The manuscript (`paper/main.tex`) leaves two gaps open, both of which a referee can ask about.

- **Fine-tuning comparison.** The paper compares stage 2 (transformer layers unfrozen, LLRD 0.85) with the stage-1
  checkpoint of the same run, a head trained for 2,000 steps with the encoder frozen. That shows stage 2 adds
  something over a briefly trained head; it does not show that fine-tuning beats a frozen ECG-FM whose head is trained
  to convergence. The paper says this question is open. (Observed in the round-3 logs: one stage-1 epoch is 1,406
  optimiser steps, and stage 1 validates only at epoch ends, so the stage-1 checkpoint carried into stage 2 is the
  epoch-0 one, at step 1,406; the 2,000-step cap ends stage 1 part-way through epoch 1, with no further validation.)
- **Records shorter than the 5 s window.** The 1,291 CODE-15% records shorter than 5 s form a single window from the
  first sample, zero-padded to 5 s with the padding masked. The paper says no other treatment was tested. In the
  held-out set, 283 records are shorter than 5 s (275 CODE-15%, 8 SaMi-Trop); all 8 positives among them are
  SaMi-Trop records.

## 2. Candidates

### 2.1 Experiment 1: F1 / F1R, frozen encoder trained to convergence (6 training runs)

| Key | Config | Differs from | Change |
|---|---|---|---|
| F1 | `r5_F1_s42..44` | `r3_W1_s42..44` | `two_stage: false`, `stage1_max_steps: 0` |
| F1R | `r5_F1R_s42..44` | `r3_W1R_s42..44` | the same two fields |

`experiments/make_configs.py` `r5_frozen`: stage 2 is skipped and stage 1 runs to the stopping rule stage 2 had: at
most 16 epochs (`max_epochs`), early stopping with patience 3 on validation S7 TPR@5% (`val_challenge_s7`),
`stage1_lr` 2e-4, warm-up + cosine over the 16-epoch horizon. With `two_stage: false` stage 1 gets the whole 71 h
budget (`chagas/training.py` `_train_member`: `stage1_hours = max_hours` when `two_stage` is false), so
`stage1_budget_frac` (0.05) does not throttle it. Everything else (backbone, learnable 12-layer aggregation, MLP head,
data, cap, validation split, augmentation, 5 s windows, seeds) is identical. `tests/test_r5.py` asserts that the
configs differ from round 3 in exactly these two fields plus name and description. Runs go through
`experiments/run_r3.sh` like round 3 (Test A and C, 2.5 s test-time windows, report, `run_info.json`).

### 2.2 Experiment 2: records shorter than 5 s (code change, one GPU inference job, CPU analysis)

- `preprocess.short_record_mode` (`chagas/config.py`), default `"pad"` (the current behaviour, bit-identical,
  omitted from serialised configs so every existing YAML, its SHA-256 and every manifest are unchanged); `"tile"`
  repeats the record cyclically from its first sample until the window is full (`valid_len = window_size`, nothing
  masked). Honoured by the training crop (`random_window`), the inference windows (`extract_windows` →
  `window_and_pad`) and single-window mode. Tests in `tests/test_windows.py`.
- `experiments/predict_batched.py --short-record-mode {pad,tile}` overrides the loaded model's setting for that
  inference only (like `--window-stride`); the judged `run_model.py` path is untouched.
- `experiments/batch_r5_short.sh`: the round-3 entry (`results/entry_final_r3/model`) re-scored on Test A with
  `tile` → `results/entry_final_r3_tile/`; check that records ≥ 5 s are unchanged; then `short_records.py`.
- `experiments/short_records.py` (CPU, saved predictions): entry, W1 three-seed ensemble and B0 three-seed ensemble on
  views A, B, S7: TPR@5% and AUROC as published and with the < 5 s records removed (paired: the same patient
  resamples, the removed records weighted zero); the < 5 s subset itself (n, positives, mean probability by class,
  AUROC); and, once the tile predictions exist, the entry with tiling and the paired difference tile minus pad.
  Output `results/SHORT_RECORDS.{md,csv}`, `SHORT_RECORDS_subset.csv`.

## 3. Decision rule (written before the runs)

**Reference:** W1 (three seeds, round-3 runs). **Comparisons:** F1 vs W1 (primary; the two differ only in whether
stage 2 runs) and F1R vs W1R (secondary), each as the seed mean and as the three-seed ensemble, with the paired
patient-bootstrap SE (1,000 resamples, the round-3 tables' resamples) on **S7 TPR@5%** and **S10+ AUROC**. S10 AUROC and
the length-cue gap are diagnostics.

With Δ = frozen minus fine-tuned:

- **"Fine-tuning beats a frozen encoder trained to convergence"** if W1 exceeds F1 by more than one SE on S10+ AUROC
  without being lower by more than one SE on S7 TPR@5%, or exceeds it by more than one SE on S7 TPR@5% without being
  lower by more than one SE on S10+ AUROC (the round-3 rule's structure).
- **"Frozen encoder matches"** if both differences are within one SE.
- **"Frozen encoder better"** under the mirror condition.
- **Any other pattern: "mixed"**, reported as such.

The verdict is reported in the paper whichever way it falls; the one-SE margin is a heuristic, not a test, and the
paper says so. Applied mechanically by `experiments/r5_verdict.py` (`results/R5_VERDICT.md`), for seed means and
ensembles, primary and secondary.

**Convergence check.** For each F1 (and F1R) run record the selected stage-1 epoch and whether early stopping fired
before epoch 16 (`results/R5_CONVERGENCE.csv`, from each run's `chagas_manifest.json`). If any F1 run's selected
checkpoint is epoch 16 or later and early stopping never fired, F1 is reported as "not converged within the 16-epoch
budget" and the verdict is qualified.

**Short records.** The handling is reported as **sensitive** if removing the < 5 s records or tiling them changes
view-A or S7 TPR@5% by more than one paired SE; otherwise **insensitive**. No decision depends on it; the paper reports
the numbers. Because no held-out CODE-15% record shorter than 5 s is positive, the subset AUROC mixes source and label
and is reported with that caveat.

## 4. Cost

- Smoke (`r5_smoke`, 400-record set, 2 epochs × 20 batches, frozen only): ~20-30 min on one Titan RTX.
- Array: 6 runs, at most 4 at once (`%4`). A round-3 W1 run took 1 h 48 min including scoring (stage 1: one epoch;
  stage 2: five epochs). A frozen epoch has no encoder backward pass; at most 16 of them plus the same scoring:
  ~1.5-3 h per run, two waves → ~4-6 h wall-clock when the GPUs are free.
- Short-record job: one Titan RTX, Test A inference with the three-member entry (~30-60 min) plus a CPU analysis.
- Tables: CPU, ~1 h (two `aggregate.py` calls per prediction set).

## 5. Outputs

| File | From |
|---|---|
| `experiments/configs/r5/r5_{F1,F1R}_s{42,43,44}.yaml`, `configs/r5_smoke.yaml` | `make_configs.py` |
| `experiments/results/r5_*/` | `batch_r5.sh` → `run_r3.sh` |
| `experiments/results/R5_TABLE_{A,C}.*` (baseline W1), `R5_TABLE_R_{A,C}.*` (baseline W1R) | `batch_r5_table.sh` |
| `experiments/results/R5_VERDICT.{md,csv}`, `R5_CONVERGENCE.csv` | `r5_verdict.py` (in `batch_r5_table.sh`) |
| `experiments/results/entry_final_r3_tile/` | `batch_r5_short.sh` |
| `experiments/results/SHORT_RECORDS.{md,csv}`, `SHORT_RECORDS_subset.csv` | `short_records.py` |

## 6. What is not done here

No change to the shipped `train_model.py` / `run_model.py` behaviour (both new options default to the current one); no
new hidden-test submission; no retraining with tiled short records (the check re-scores the trained entry only, so it
measures the inference-time treatment, not a model trained with it). The paper hook-up (`paper/make_assets.py`
macros/table for R5) is a separate step.
