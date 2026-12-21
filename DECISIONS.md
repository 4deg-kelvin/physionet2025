# Decision log — branch `improve/robust-finetune`

One entry per decision that shaped the work, newest last. Each records what was decided,
why, the evidence at the time, what was rejected, and status. Results live in
`experiments/README.md`; method provenance in `PROVENANCE.md`.

Format: **D-<date>-<n>**. Status: `active` | `superseded by D-…` | `open`.

---

## D-2026-08-14-1 — Test on `jag-standard` with `gpu:titanrtx:1`, allocator capped to 14.5 GiB
- **Decision:** All GPU jobs use partition `jag-standard` (not `jag-important`), a TitanRTX, and
  `torch.cuda.set_per_process_memory_fraction(14.5 / total)`.
- **Why:** User asked not to use `jag-important`. The grader's T4 is Turing SM 7.5; TitanRTX is the
  only Turing card on jag-*, so it takes the same `get_device_capability()[0] >= 8` (TF32) branch
  as the T4 and lacks native bf16 like the T4. It has 24 GB vs the T4's 16 GB, hence the cap.
- **Rejected:** a6000ada (SM 8.9; different TF32 path, bf16 available, would hide T4 failures);
  titanv (12 GB, stricter than the T4, risks false OOM).
- **Status:** active.

## D-2026-08-14-2 — Train on a 100k patient-grouped subsample for all ablations
- **Decision:** Ablation rows train on all 6,528 positives + 93,472 sampled negatives from the
  patient-grouped train split; the full 292,885 split is reserved for the final config.
- **Why:** Full training was ~10 h/run; the encoder is frozen or lightly tuned and the sampler
  draws positives at 5×, so positives bind learning. User chose "subsampled".
- **Rejected:** full data per row (~10 h each, 10 rows); 40k "fast" (directional only).
- **Status:** active.

## D-2026-08-14-3 — Patient-grouped split, natural test prevalence, three views A/B/C
- **Decision:** Split on CODE-15 `patient_id` (1.48 exams/patient); test keeps 2.27% prevalence;
  score view A (full), B (CODE-15 only) and C (organiser-style perturbation of A).
- **Why:** The repo's `train_val_test_sets.csv` leaks 45.5% of test exams' patients into train.
  TPR@5% is capped at 0.05/prevalence, so a rebalanced test set is uninterpretable. B removes the
  SaMi-Trop=positive / PTB-XL=negative source shortcut; C targets the perturbations the
  organisers documented (noise, device filters, resampling; Reyna et al. 2025 §2.2).
- **Rejected:** the repo's record-level split; rebalanced test set; leave-one-source-out (SaMi-Trop
  is all-positive, so it cannot be ranked).
- **Status:** active.

## D-2026-09-21-1 — New `chagas/` package with a thin `team_code.py`; legacy files kept
- **Decision:** Implement the plan as a new package; `fm.py`, `dataloader.py`, `utils.py`,
  `augmentations.py` stay in the tree but nothing on the judged path imports them.
- **Why:** The audit found three hand-synchronised preprocessing copies and a 74 KB `fm.py` with
  four unreachable loss classes; maintainability was an explicit user requirement. Keeping the
  legacy files preserves history and the team's authorship.
- **Rejected:** editing `fm.py` in place (skew risk, unreviewable diff); deleting legacy files.
- **Status:** active.

## D-2026-09-21-2 — Keep the team's core idea; borrow only cited, evidence-backed methods
- **Decision:** ECG-FM backbone + hook-captured 12 layers + static softmax aggregation + MLP head
  + age/sex remain the model. Every added method is one a top-3 team or a peer-reviewed paper
  measured on the *hidden* sets (two-stage FT, soft labels, w_pos=5 + 5× oversampling, FiLM,
  augmentation, model selection on the challenge score).
- **Why:** User instruction ("keep the core idea"; "cite … make clear if it's not mine"). The
  hidden-set gap (median −64% to ELSA-Brasil) is the problem, not in-distribution fit.
- **Rejected:** replacing the backbone with the winner's ST-MEM ViT (would abandon the core idea);
  uncited heuristics.
- **Status:** active.

## D-2026-09-21-3 — Default config = ladder row 5; optional methods behind flags, default off
- **Decision:** FiLM, soft labels, augmentation and two-stage FT are on by default; aux heads,
  ranking loss, GRL and the PMA gate are off until an ablation row justifies them.
- **Why:** The four defaults each have hidden-set evidence from ≥2 sources; the optional four have
  one source each (or none for PMA on this task).
- **Status:** active.

## D-2026-09-21-4 — Departures from cited augmentation recipes
- **Decision:** `crop_shift` randomises the crop *start* instead of prepending zeros;
  `baseline_wander`/`gaussian_noise` amplitudes are relative to record std.
- **Why:** The padding mask requires the valid region to be a prefix; the augmentations run before
  the per-record z-score, so absolute amplitudes from Hong et al. would not transfer.
- **Status:** active (documented in `PROVENANCE.md`).

## D-2026-09-21-5 — Two PLAN §5 tolerances replaced by measured bounds, not loosened silently
- **Decision:** Pad-invariance (item 3) asserts exact token counts and mask behaviour and *reports*
  the pooled-feature delta (0.78 masked vs 1.29 unmasked); resample invariance (item 2) asserts
  RMS < 0.15, corr > 0.99, and |Δ logit| < 0.25 (measured 0.0102).
- **Why:** ECG-FM's conv frontend uses `Fp32GroupNorm` over time, so trailing zeros change valid
  positions; 300 Hz genuinely removes >100 Hz QRS content. Both are backbone properties.
- **Open risk:** padding distortion is a function of record length, which correlates with source.
- **Status:** active.

## D-2026-09-22-1 — Interpret "run both" as ladder rows 2 and 3
- **Decision:** After rows 0/5, the user said "yes run both"; the immediately preceding list named
  "rows 2 and 3" first. Rows 2 (+soft labels/weighting) and 3 (+augmentation) are submitted;
  second-seed repeats and the source-independent soft-label variant are deferred.
- **Why:** Rows 2 and 3 attribute row 5's gain and its widened source separation
  (PTB-XL/CODE-15-negative probability ratio ~5× → ~80×), which is the open question.
- **Status:** active.

## D-2026-09-22-2 — Add per-epoch validation print and per-stage best score to the manifest
- **Decision:** `ChagasModule.on_validation_epoch_end` prints one line per epoch;
  `chagas_manifest.json` gains `training[].best_by_stage` and the full history.
- **Why:** The progress bar is disabled for SLURM logs, so rows 0/5 were only observable through
  checkpoint mtimes, and the manifest did not record which epoch was selected. Logging only; no
  effect on training. Gated by the test suite on SLURM before rows 2/3 start.
- **Status:** active.

## D-2026-09-22-3 — Rows 2/3 run only after the test suite passes (SLURM `afterok`)
- **Decision:** `batch_slurm_tests.sh` is submitted first; rows 2 and 3 depend on it with
  `--dependency=afterok`.
- **Why:** The harness edit above touches the training loop; a failed test cancels the chain
  instead of burning two GPU runs on a broken loop. Mirrors the `afterok` guard that already
  saved a wasted run when the first split job timed out on 2026-08-14.
- **Status:** active.

## Open decisions
- Whether the source-valued soft labels (PTB-XL 0.0 vs CODE-15-neg 0.2) cost anything on the
  hidden cohorts. Row 2 vs row 0 answers the in-distribution part; a variant with a single
  negative target is the proposed follow-up.
- Whether Test C is strong enough to discriminate robustness (both rows moved < 0.01). If rows
  2/3 also show no C−A separation, strengthen C or accept it as a sanity check only.
- Second seeds for rows 0 and 5 (TPR@5% sd ≈ 0.012 at 1,662 positives; the observed +0.023 is ~2σ).

## D-2026-09-25-1 — Rows 2/3 read as inconclusive on attribution; row 1 must run next
- **Decision:** Do not accept or reject the soft-label/weighting change on rows 2/3 alone. Run row 1
  (padding mask + butterworth cleaner + early stopping, nothing else) to attribute the C collapse.
- **Why:** Row 0→1 changes three things and row 1 was never run (D-2026-09-22-1 jumped to rows 2/3).
  Row 2's C fell from 0.408 to 0.351 (gap −0.004 → −0.076), far beyond the ~0.012 noise; the cause is
  either the new cleaner (0.5–100 Hz passes more of the injected noise than neurokit's default) or
  the sharper, source-valued targets. These need different fixes.
- **Status:** open — awaiting user go-ahead for row 1 (~5 h GPU).

## D-2026-09-25-2 — Augmentation judged by Test C and the PTB-XL probability, not by Test A
- **Decision:** Keep augmentation on in the default config despite A −0.020 vs row 2.
- **Why:** It halves the C−A gap and raises PTB-XL mean probability from 0.078 to 0.316, i.e. it
  removes the sampling-rate fingerprint (PTB-XL 500 Hz vs 400 Hz elsewhere). Hidden SaMi-Trop 3 is
  partly 500 Hz; a model that has learned "500 Hz ⇒ negative" would score those records as negatives.
- **Rejected:** dropping augmentation to recover A (optimises the wrong distribution).
- **Status:** active.

## D-2026-09-25-3 — Row 5's source separation (PTB-XL 0.008) is an open risk, not a win
- **Decision:** Before the full-data final, run row 4 (+FiLM only) and a `demographics: none` variant of
  row 5 to find which component re-learns the source cue that augmentation had removed.
- **Why:** Row 3 → 5 adds FiLM and unfreezing; PTB-XL is European with a different age/sex mix, so
  demographics alone could identify it. The hidden cohorts are all Brazilian: a demographic source
  cue learned here transfers as an age prior, not as disease signal.
- **Status:** open.

## D-2026-09-25-4 — "run both" = row 1 + (row 4 and row 5b), three jobs, test-gated
- **Decision:** Submit row 1 (skipped defect-fix step), row 4 (+FiLM only) and a new row 5b
  (row 5 with `demographics: none`), each `afterok` the test suite. Row 5b is added to
  `make_configs.py` so it regenerates with the other rows.
- **Why:** The user's "run both" answered a two-item list whose second item contained two runs.
  Row 1 attributes the Test-C collapse (D-2026-09-25-1); rows 4 and 5b bracket FiLM's role in the
  source separation (D-2026-09-25-3).
- **Status:** active.

## D-2026-09-26-1 — The Test-C collapse is attributed to the defect-fix step, most likely the cleaner
- **Decision:** Treat the 0.5–100 Hz butterworth cleaner (audit D8) as the prime suspect for the C
  collapse (row 1: A 0.442 but C 0.341, gap −0.101; row 0 gap −0.004). Soft labels are cleared
  (row 2 recovers +0.010 C). Prepare three variants to isolate and fix it: row 1 with
  `clean: neurokit` (isolates the cleaner from padding mask/early stop), row 5 with
  `bandpass_high_hz: 45` (fast vectorised cleaner, cutoff from Physiol. Meas. 2026 / Hong et al.
  used 60), and row 5 with `clean: neurokit` (the legacy cleaner, 12× slower at inference).
- **Why:** The 100 Hz cutoff was my choice (to keep high-frequency QRS content); the evidence says it
  passes injected noise into fixed backbone features. A cutoff in the 45–60 Hz range is what the two
  cited Chagas papers used. Padding-mask and early-stop are retained unless row 1b says otherwise.
- **Status:** open — configs prepared; launch awaits user go-ahead (~5 h each).

## D-2026-09-26-2 — FiLM demographics confirmed; row 5's source separation attributed to unfreezing
- **Decision:** Keep FiLM (row 4: +0.027 A, +0.035 C vs row 3). Row 4's PTB-XL mean probability
  (0.243) is far from row 5's (0.008), so the strong source cue comes from stage-2 fine-tuning.
- **Status:** active; row 5b (no demographics) pending to confirm.

## D-2026-09-26-3 — Final config uses `demographics: none`; cleaner variants re-based on row 5b
- **Decision:** Row 5b (no demographics) replaces row 5 as the base for the final config and for the
  cleaner variants 5c/5d (`make_configs.py` updated; `final_full` likewise). The shipped default in
  `chagas/config.py` is NOT changed until the cleaner question is settled.
- **Why:** Row 5b matches row 5 on every view (A +0.003, B +0.006, C +0.005; noise ≈ 0.012) while
  cutting the PTB-XL source separation 9× (0.008 → 0.072). D-2026-09-25-3 said: if FiLM's gain is
  explained by demographics, prefer none. It is. The hidden cohorts are all Brazilian, so a
  demographic PTB-XL identifier can only transfer as an age prior.
- **Rejected:** keeping FiLM for its row-4 gain (a frozen-encoder effect that fine-tuning subsumes).
- **Status:** active; open items: cleaner (5c vs 5d vs 5b), then second seed, then full-data final.

## D-2026-09-26-4 — Batch 1 (rows 1b, 5c, 5d) then one full-data final; winner pre-registered
- **Decision:** User approved "the 3 experiments and one final". Rows 1b/5c/5d are submitted now,
  test-gated. The final (`final_full`, 292,885 records, 2 seeds) is launched by me as soon as batch 1
  reports, with the cleaner chosen by this rule, fixed in advance:
  1. Candidates: 5b (0.5–100 Hz, C 0.430), 5c (0.5–45 Hz), 5d (neurokit).
  2. Pick the highest Test C among candidates whose Test A is within 0.005 of the best A.
  3. Ties within 0.012 (one-seed noise) go to the vectorised butterworth (5b/5c) over neurokit,
     because the grader's 48 h inference limit on ~81k records favours the 12× faster cleaner.
  4. Row 1b is diagnostic only (confirms the cleaner attribution); it does not enter the pick.
- **Why:** Pre-registering avoids choosing the cleaner on a post-hoc reading of three noisy numbers,
  and lets the final start without another round-trip.
- **Status:** active.

## D-2026-09-28-1 — Cleaner = butterworth 0.5–45 Hz (row 5c); shipped defaults flipped; final launched
- **Decision:** Apply D-2026-09-26-4: 5c wins (A 0.437 within 0.005 of 5b's 0.438; C 0.434 highest;
  gap −0.003; B 0.448 best in ladder). `chagas/config.py` defaults now `demographics="none"`,
  `bandpass_high_hz=45.0`, so the judged container (no `CHAGAS_CONFIG`) trains exactly the final
  config. `final_full` builds on row 5c. Final submitted (2 seeds, 292,885 records, 71 h budget each).
- **Correction:** the "neurokit is 12× slower at inference" claim (D-2026-09-26-1) is not supported by
  batch 1 wall times (confounded by co-scheduling; 5d 70 min vs 5b 40 min vs 5c 93 min). Speed was not
  needed to break a tie: 5d lost on Test A outright (0.418).
- **Noise caveat:** 5c vs 5b differences are inside one-seed noise (~0.012). The pick is principled
  (pre-registered) rather than statistically decisive; the two-seed final reports mean ± sd.
- **Status:** active.

## D-2026-09-28-2 — Test gate caught the default flip; final resubmitted
- **What happened:** `test_two_stage_freezing_llrd_and_dropout_modes` asserted FiLM parameters are
  trainable under `default_config()`; the shipped default became `demographics="none"` in
  D-2026-09-28-1, so the gate failed (84/85) and the dependent final (17641239) was held
  (`DependencyNeverSatisfied`) and cancelled.
- **Decision:** Pin `cfg.model.demographics = "film"` inside that test. Its subject is the
  freezing / LLRD / dropout mechanics, which are independent of the shipped default; the FiLM
  path still needs coverage even though it is off by default. No assertion was weakened.
- **Status:** active. Final resubmitted behind a fresh test gate.

## D-2026-09-29-1 — Full-data final rejected as shipped; stage-2 schedule is scale-dependent
- **Finding:** `final_full` (2 seeds) scores TPR@5% 0.427 ± 0.011 on A (≈ ladder 5c) but AUROC 0.791 vs 0.842 on
  the same test set and 0.792 vs 0.847 on source-free view B; PTB-XL cue returns (0.02).
- **Cause:** in every two-stage run stage 2 peaks at its first validation and then drifts. Validation/checkpointing
  is per epoch, so the first checkpoint arrives after ~1.4k optimiser steps on 100k but ~4.6k on 292k — past the
  peak. The shipped procedure's quality therefore depends on training-set size, and the grader trains on the full set.
- **Decision:** do not submit the current default. Candidate fixes (need user go-ahead, full-data runs):
  (A) keep all positives, cap negatives at ~94k inside `train_model` — reproduces the validated 5c regime exactly;
  (B) make stage 2 step-based: validate every ~500 optimiser steps and cap stage 2 at a fixed step count, so
      checkpoint timing is independent of data size;
  (C) lower stage-2 LR toward McKeen et al. 2025's full-FT rate (1e-6) to widen the useful window.
  Recommendation: A and B in parallel, one seed each on full data; A is the safe fallback, B tests whether the
  extra negatives help once the peak is caught. C only if B is unstable.
- **Status:** open — awaiting user decision.

## D-2026-09-29-2 — Run final candidates A and B on the full training split (user approved "do both")
- **A (`finalA_negcap`):** config-only. `data.max_records = 100000` uses the existing `_subsample()` (all
  positives kept, negatives thinned, seeded) inside `train_model`, so a full-data retrain reproduces the
  validated 100k ladder regime (5c: A 0.437 / AUROC 0.842). No code change.
- **B (`finalB_stepval`):** new `TrainCfg.stage2_val_every_steps` (validate every N optimiser steps;
  Lightning's `val_check_interval` is converted to training batches) and `stage2_max_steps`, both default 0
  = legacy per-epoch behaviour, so every earlier config and result is unchanged (existing YAMLs only gain
  the two zero-valued fields). B uses 500 / 6000 with early-stop patience 3 (stops ≤1.5k steps past the
  last improvement); the ladder peak sat at ~1.4k stage-2 steps.
- **Tests added:** trainer wiring for both stages and both settings; `_subsample` keeps every positive,
  is seeded-deterministic, and is a no-op at 0 or above size. Gate = full suite on SLURM.
- **Both** train on `fixbranch_test/data_train_full` (292,885 records), seed 42, evaluated on A/B/C.
- **Pick rule (pre-registered):** B replaces A only if its Test A AUROC ≥ A's − 0.005 AND its TPR@5% on
  A and C are within noise (0.012) of A's or better; otherwise ship A. Rationale: A reproduces a measured
  result; B must earn the extra complexity.
- **Status:** active.

## D-2026-09-29-3 — Ship candidate A (negative cap); B rejected by the pre-registered rule
- **Result:** A: TPR@5% 0.427 / AUROC 0.835 on A, C 0.414. B: 0.440 / 0.789, C 0.439.
- **Decision:** Ship A. Rule (D-2026-09-29-2) required B's AUROC ≥ A's − 0.005; B is 0.046 lower. The shipped default
  in `chagas/config.py` is now `data.max_records = 100000` and was verified identical to `finalA_negcap.yaml` apart from
  name/description; historical ladder configs pin `max_records = 0` so they still describe what ran.
- **The tension, recorded honestly:** B wins the challenge metric (+0.013 on A ≈ 1σ, +0.025 on C ≈ 2σ) and has the
  smallest C−A gap. The rule was fixed in advance precisely so this would not be decided post hoc. B's AUROC matches the
  rejected full final (0.791), showing full-data training degrades global ranking regardless of checkpoint timing, and B
  has the study's strongest source cue (PTB-XL 0.007) — both risk factors on unseen cohorts.
- **Known caveat:** the cap is an absolute record count. On our 292k folder it gives 6.5% prevalence (validated). The
  grader trains on the full public set (≈366k records, ≈8,190 positives), where the same cap gives ≈8.2%. Untested but
  a modest shift; a ratio-based cap would be size-invariant and is the natural follow-up.
- **Status:** active. Remaining before submission: Docker build-and-run verification (not possible on the cluster).

## D-2026-09-29-4 — Stage-2 learning-rate sweep on the shipped config, 3 seeds per rate
- **Trigger:** user asked "can you not test the stage 2 learning rate sweep" after I proposed it; read as
  "can't you test it?" and run (stated to the user, with an offer to cancel).
- **Hypothesis:** stage 2 barely helps (val AUROC ~0.81 → ~0.83, peaking at its first check and then drifting)
  versus the winner's +29% from full fine-tuning. 2e-5 came from the winner's different backbone; ECG-FM's
  authors fine-tuned at 1e-6 (McKeen et al. 2025).
- **Design:** `finalA_negcap` (the shipped default) with only `train.stage2_lr` ∈ {2e-5, 5e-6, 1e-6} and
  seed ∈ {42, 43, 44} changed (verified structurally). 2e-5/s42 = the existing finalA result, so 8 new runs,
  one SLURM array (`batch_lr_sweep.sh`, at most 4 concurrent), full folder with the shipped negative cap.
- **Pre-registered rule:** per LR take 3-seed means of Test-A TPR@5%, Test-A AUROC and C−A. Adopt a lower LR only
  if (1) its mean TPR@5% beats 2e-5's by more than the SE of the difference (≈ 0.011·√(2/3) ≈ 0.009), (2) its mean
  AUROC ≥ 2e-5's − 0.005, and (3) its mean C−A is not worse by > 0.012. If both qualify, take the higher mean
  TPR@5%. Otherwise keep 2e-5. Diagnostics reported regardless: stage-2 best epoch and stage-2 val gain over stage 1.
- **Status:** active.

## D-2026-09-29-5 — Persist training loss, learning rate and validation metrics to CSV
- **Decision:** `_make_trainer` attaches a Lightning `CSVLogger` and a `LearningRateMonitor` (per step) when
  `train.csv_log` (default true) and a log dir are given. Output: `model_folder/metrics/member<k>/stage<n>/metrics.csv`
  with `train_loss_step`, `train_loss_epoch`, one `lr-*` column per param group (so LLRD is visible), and all
  `val_*` metrics. Logged every `train.log_every_n_steps` (default 50) optimiser steps.
- **Why:** previously the trainer ran with `logger=False`, so loss and LR were computed and discarded; only
  validation metrics survived (manifest history). User asked for per-epoch loss/LR logging.
- **Placement:** inside model_folder (grader rules), outside `_work` (which is deleted after training). Test asserts
  no fallback `lightning_logs/` directory is created.
- **Process:** built on side branch `improve/csv-logger` (worktree `improve_csvlog_wt`) so the running LR sweep
  (array 17656806, which imports code from `improve_wt` as each task starts) stays on one code version. Tests:
  89/89 on SLURM job 17657002 (CPU-only; GPUs were occupied by the sweep). Merge into `improve/robust-finetune`
  after the sweep completes.
- **Status:** active; merge pending.

## D-2026-09-30-1 — LR sweep: keep stage2_lr = 2e-5; my hypothesis was wrong
- **Result (3 seeds each):** 2e-5: 0.436 ± 0.010; 5e-6: 0.423 ± 0.002; 1e-6: 0.404 ± 0.004 (Test-A TPR@5%).
  AUROC flat (0.829 / 0.834 / 0.830). C−A: −0.007 / −0.001 / +0.001.
- **Decision:** keep 2e-5 per the pre-registered rule (lower rates had to win by > 0.009; they lose by 0.013 and 0.032).
  No config change.
- **What the sweep did and did not show:** predicted — the stage-2 peak moves later at lower rates (0.7 → 1.7 → 5.7
  epochs). Not predicted — stage 2's validation gain is ~+0.02 at every rate and the challenge score drops. So "stage 2
  barely helps" is real but is not caused by the learning rate. Remaining candidates: the 10 s input vs ECG-FM's 5 s
  pretraining segments, the frozen conv frontend, or a label-noise ceiling.
- **Side findings:** lower LR → weaker PTB-XL source cue (0.029 → 0.068 → 0.113) and ~5× lower seed variance. A
  trade-off, not adopted: it costs the metric.
- **By-product:** the shipped config's estimate is now 3-seed: A 0.436 ± 0.010 (the earlier single-seed 0.427 was the
  low draw), AUROC 0.829, B 0.438, C 0.429.
- **Merged** `improve/csv-logger` (D-2026-09-29-5) into this branch now that the sweep has finished.
- **Status:** active.

## D-2026-09-30-2 — Record length is a label shortcut in CODE-15; round 1's gains are mostly not real
- **Finding:** CODE-15 prevalence 3.05% (7.34 s records) vs 0.24% (10.24 s), 12.7×; duration alone gives AUROC 0.681 on
  view B; every model (incl. row 0) scores CODE-15 negatives higher when they are short (shipped: 0.62 vs 0.39). Hidden
  cohorts are all ~10 s. Within the 7.3 s group: row 0 = 0.377 / 0.807, shipped (3 seeds) = 0.384 / 0.787,
  shipped ensemble = 0.404 / 0.801 (TPR@5% / AUROC; SE ±0.0125 / ±0.007).
- **Consequences:** (1) view B was mislabelled "shortcut removed" — only the source cue was. (2) The round-1 ladder's
  single-model gain over the original is inside the noise once length is controlled. (3) D-2026-09-29-3 (ship candidate
  A) stands only as "no worse than the original"; it is not a demonstrated improvement.
- **Decision:** round 2 per `PLAN_R2.md`: within-length views (S7 primary, S10/S10+ secondary), length-matched
  negative sampling, fixed 5 s windows (ECG-FM's native input), WiSE-FT, seed ensemble; pre-registered rule in §5.
  New features default off; the shipped default does not move until the rule says so.
- **Also from the literature review (8 CinC 2025 papers):** internal scores moved opposite to hidden scores in five
  papers; a frozen encoder beat a fine-tuned one on hidden data for rank 7 and for the team's own entry; ELR was never
  ablated; heterogeneous ensembles with a weak member hurt; nobody reported the length–label association.
- **Status:** active.

## D-2026-10-01-1 — Round 2 implemented behind flags; shipped default unchanged
- **Decision:** every PLAN_R2.md §3 change is a config flag whose default is round-1 behaviour:
  `data.match_negatives_on: none`, `preprocess.window_mode: single` (+ `max_windows: 4`), `train.wise_ft: off`
  (+ `wise_ft_alphas`, `wise_ft_save_all`). `tests/test_config_r2.py` asserts `default_config()` ==
  `configs/finalA_negcap.yaml` (name/description aside), that each flag defaults to round 1, that every committed
  config equals `make_configs.py` output, and that the 9 r2 configs differ from finalA only in their flags (+ seed).
  `window_mode: single` is asserted bit-exact against a verbatim copy of the round-1 pipeline (train and eval, with
  augmentation), `match_negatives_on: none` against a verbatim copy of round-1 `_subsample`.
- **Historical configs:** regenerating added only the 9 new default-valued lines to each of the 19 YAMLs; nothing
  needed pinning. The 8 `configs/lrsweep/*.yaml` were hand-made in 74512a6 (not by `make_configs.py`); they are left
  untouched as the record of what ran (they also lack the later `csv_log` fields).
- **Status:** active.

## D-2026-10-01-2 — Round-2 implementation choices the plan did not fix
- **Durations** are read from all 366,185 headers (not derived) and cross-checked in full against
  `signal_lengths.csv` (SLURM 17682272: 0 unreadable, 0 missing, 0 mismatches). The 9 MB CSV is committed.
- **Matched sampling:** groups short/mid/long plus `unknown` (unparsable header). Quotas by largest remainder; a
  group short of negatives is taken whole and the shortfall is redistributed by the positives' proportions; groups
  with no positives receive negatives only when all others are exhausted.
- **Observation, not acted on (plan fixes the design):** matching is marginal over all sources, as specified. On the
  train split it leaves a residual length cue *within* CODE-15: CODE-15 positives are 95% short, SaMi-Trop positives
  ~51% long, PTB-XL negatives all long, so the matched negatives are ~85% short overall and CODE-15 prevalence among
  kept records becomes ~5.9% (short) vs ~2.1% (long), a 2.8x ratio instead of 12.7x (my arithmetic from the split
  counts, not measured on a run). Matching within source (CODE-15 negatives to CODE-15 positives) would remove it.
  The length-cue gap of M1/MW will show whether this matters; a `"source_duration"` variant is the natural follow-up.
- **Windows:** `K = min(4, ceil(T/5 s))` exactly as written, so 10.24 s CODE-15 records get 3 windows (7.34 s and
  10.0 s get 2). Window logits (and aux/domain logits) are averaged per record; ensemble members are still averaged
  on probabilities. In multi mode `crop_shift` is skipped without drawing from the RNG. Validation uses the same
  multi-window path as inference.
- **WiSE-FT:** ties in validation challenge go to the smaller alpha (towards the frozen encoder, the more robust end
  in the cited evidence); integer/bool buffers come from the nearer endpoint (alpha >= 0.5 -> stage 2); alpha 0/1 are
  copies, not arithmetic. Each alpha's threshold is calibrated in its own validation pass, so the extra final
  calibration pass is skipped when WiSE-FT runs. WiSE passes are not counted against the time budget (3 validations).
  Per-alpha folders (`model/wise_ft/member<k>/alpha<a>/`) are written only with `wise_ft_save_all` (experiments);
  the selected alpha is stored in the checkpoint (`chagas.wise_ft_alpha`) and the manifest.
- **Evaluation:** bootstrap = plain resampling of test records (not label-stratified), 1,000 resamples, seed fixed
  per view, computed with integer weights on pre-sorted scores (tested equal to explicit resampling). The
  duration-only baseline is the indicator "record < 7.5 s". S-views are also reported on Test C (`S7·C` etc.).
  Within-length *validation* metrics use CODE-15 records only (source id 0, which also covers `unknown`).
- **Batched inference:** `predict_batched.py` writes `stem, record, binary, prob`; `eval_report.py --preds-a/-c`
  reads it. For MW the shipped (selected) model is not re-inferred: the selected alpha folder's predictions are
  copied to the run's top level; the smoke asserts the two are identical.
- **RESCORED.md** lives under `experiments/results/`, which `.gitignore` excludes; it and its CSVs are force-added.
- **Status:** active.

## D-2026-10-01-3 — run_info.json is written by the experiment runners, counts by training
- **Decision:** `experiments/run_info.py` writes `results/<run>/run_info.json`, called at start and end by
  `run_ladder.sh` and `run_r2.sh`. It records git commit + dirty flag (tracked files, ignoring `experiments/logs`
  and `experiments/results`), config path + SHA-256, seed, host, SLURM ids, GPU, python/torch/lightning/numpy
  versions, SHA-256 of `pip freeze`, start/end times. The train/val counts by source x label x length group are
  computed inside `chagas.training` (`data_summary`) and written to `chagas_manifest.json`, which run_info copies.
- **Why:** the judged container must not shell out to `git`/`pip`, and only the training entry knows the split.
- **Status:** active.

## D-2026-10-01-4 — Acceptance: the duration-only 0.681 is an all-CODE-15 number, not a view-B number
- **Finding:** with the tools (`experiments/acceptance_r2.py`, SLURM 17682392) every hand-computed target of
  2026-09-30 reproduces to its last digit except the duration-only AUROC "on view B": the score "1 for records
  < 7.5 s" gives **0.6767** on view B (CODE-15 test records, 68,575) but **0.6805** on all 342,755 CODE-15 records and
  0.6815 on the training split. No other simple definition gives 0.681 on view B (−duration 0.671, per-exact-length
  training prevalence 0.680, ordinal short/mid/long 0.676). So the 0.681 in PLAN_R2.md §1 was computed on all CODE-15
  records; the conclusion (length alone is a strong cue) is unchanged.
- **Decision:** keep the definition (indicator of < 7.5 s, scored on the view); report 0.677 for view B and note the
  discrepancy. The acceptance script prints both lines.
- **Status:** active.

## D-2026-10-01-5 — Round-2 verdict: the pre-registered rule adopts nothing; 10 s-format gain flagged for the user
- **Result (3 seeds; paired bootstrap vs B0):** S7 TPR@5%: M1 −0.002 ± 0.005, W1 −0.004 ± 0.004, MW(α=1) −0.009 ± 0.005.
  S7 AUROC: W1 +0.008 ± 0.002, MW +0.008 ± 0.003 (bar was 0.010). S10+ AUROC: M1 +0.037 ± 0.009, W1 +0.056 ± 0.010,
  MW +0.062 ± 0.011. Length-cue gap: 0.170 → 0.036 (M1), 0.097 (W1), 0.009 (MW). Pooled A falls for M1/MW (−0.035/−0.033),
  as predicted. Frozen (α=0) is clearly worse than fine-tuned (S7 0.343 vs 0.375).
- **Decision:** by PLAN_R2 §5, applied mechanically, no configuration replaces B0. The shipped default is unchanged.
- **Flag (not acted on):** the rule made S10+ a guard, not a criterion. The hidden cohorts are all ~10 s recordings, and on
  that format W1 and MW improve AUROC by 4–5.5 SE while S7 moves by ≤ 2 SE. Adopting W1 or MW would be a post-hoc
  departure from the rule, so it is the user's call, not mine. If chosen: MW(α=1) as a 3-seed ensemble is the candidate that
  both removes the cue and scores best on S10/S10+; W1 is the lower-risk option (pooled A −0.008 only).
- **Infrastructure note:** array task 6 (MW seed 42) hit NODE_FAIL three times on jagupard27 and completed on its fourth
  attempt on jagupard26; the table job was also held after a failed launch and re-run with `--exclude=jagupard27`.
- **Status:** active; adoption question open.

## D-2026-10-01-6 — Manuscript: lead with the record-length shortcut, generate every number from saved results
- **Request:** a LaTeX/PDF write-up of the work so far in the form expected by the *Physiological Measurement* focus
  collection "Detection of Neglected Tropical Diseases from the Cardiac Signals" (IOP; deadline 31 Dec 2026).
- **Decision (framing):** the paper's claim is the record-length label shortcut in CODE-15% and its effect on
  evaluation, not a better model. The evidence supports that claim (prevalence 3.05% vs 0.24%; duration-only AUROC
  0.677; pooled gain 0.412 → 0.436 vanishing within length groups) and does not support "our model improved": the
  within-length single-model score is unchanged and the pre-registered round-2 rule adopted nothing. Negative results
  (lower stage-2 LR, all negatives, WiSE-FT) are reported as such. The 10 s-format AUROC gain is stated as a
  hypothesis that the hidden cohorts would have to confirm.
- **Decision (format):** IOP `iopjournal` class, structured abstract (Objective / Approach / Main results /
  Significance, 245 words; limit 250), author-year references, about 4,200 words of body text (limit 8,000).
- **Decision (reproducibility):** `main.tex` holds no hand-typed result. `paper/make_assets.py` writes `numbers.tex`,
  `tables/*.tex` and `figures/*.pdf` from `experiments/results`; `bash paper/build.sh` rebuilds the PDF without
  running a model. Built with tectonic because the cluster has no TeX installation.
- **Not mine to decide (left as `TODO(authors)`):** author list and order (placeholder: the CinC 2025 team), funding,
  CRediT roles, repository URL, and the wording of the generative-AI disclosure in the acknowledgements.
- **Corrections made while writing:** W1 S7 TPR@5% standard error is 0.004 (0.0045), not 0.005; M1 S10+ AUROC
  difference is +0.037 (0.0375), not +0.038. README and D-2026-10-01-5 updated to match the table.
- **Status:** draft; needs author review before submission.

## D-2026-10-15-1 — Round 3: fixed validation protocol (pre-cap, seed-independent, length-stratified, S7 monitor)
- **Finding:** the validation set was carved after the negative cap and shuffled with `train.seed`, so each seed
  validated on different records at 6.5% prevalence (test and hidden data are at natural prevalence), validation was
  length-matched whenever training was, checkpoints were selected on pooled `val_challenge` (inflated by the length
  cue, D-2026-09-30-2), and PTB-XL was grouped per record at training time but per patient in the held-out split.
- **Decision:** `train.val_protocol: fixed` for round 3 and the entry: split before the cap, `val_seed` 12345
  independent of the training seed, strata source × label × length group, PTB-XL grouped by patient, monitor
  `val_challenge_s7` with S7/S10+ metrics logged. Legacy remains the default so rounds 1–2 reproduce.
- **Why:** seeds should differ only in initialisation and sampling; ensemble members should be selected on the same
  data; checkpoint selection must not reward the shortcut. See PLAN_R3.md §2.
- **Not changed:** the held-out test split (20% of patient groups, source × label strata, seed 12345). 31 runs are
  scored on it and a re-split cannot create more 10 s positives (317 in CODE-15). Re-audited (SPLIT_AUDIT.md).
- **Status:** active.

## D-2026-10-15-2 — Round 3: S10+ AUROC becomes the primary metric, S7 TPR@5% the guard
- **Decision:** PLAN_R3.md §5. The entry is to be scored on hidden cohorts that are all ~10 s recordings, so the 10 s
  format is the primary view; S7 guards against losing within-format performance. Round 2 had S7 primary and S10+ as
  a guard (PLAN_R2 §5), which adopted nothing although W1 gained +0.056 ± 0.010 S10+ AUROC.
- **Why recorded:** changing the primary metric after seeing round-2 results is exactly the kind of move a
  pre-registered rule exists to prevent. It is made before round 3 is launched, applies to new runs under a new
  validation protocol with a re-run baseline, and the round-2 verdict stands as written (D-2026-10-01-5).
- **Caveat carried:** S10+ includes SaMi-Trop positives, so a source cue can contribute; the per-source
  mean-probability diagnostic is reported alongside and W1S is judged on it.
- **Status:** active.

## D-2026-10-15-3 — Prevalence-based negative cap for the entry
- **Finding:** `data.max_records: 100000` is an absolute count. On our 292,885-record training split it gives 6.5%
  training prevalence; on the organisers' full set (~366k records) it would give 8.2%, a setting never validated.
- **Decision:** `data.cap_mode: prevalence`, `cap_prevalence: 0.065` for all round-3 runs and the entry; `count` stays
  the default so committed configs reproduce. The negative budget is n_pos·(1−p)/p, drawn uniformly or length-matched
  exactly as before.
- **Status:** active.

## D-2026-10-15-4 — Round 3 matrix: B0, W1 (5 seeds), W1R, W1S, W1-TTA
- **Decision:** 14 training runs (PLAN_R3 §3–4). Chosen for expected gain per GPU-hour on the 10 s format: the ranking
  loss acts on the ranking the score measures and already exists; PTB-XL removal tests the remaining source cue with
  no new code; two extra W1 seeds settle the ensemble size; overlapping-window inference costs no training.
- **Deferred:** stage-2 regularisation (lower LLRD factor, frozen bottom layers), distillation, ELR, domain heads.
- **Infrastructure:** jagupard27 is healthy today (state allocated, no reason); it is not excluded. SLURM requeues on
  NODE_FAIL as it did in round 2.
- **Status:** active; outcome to be recorded after `aggregate.py --rule r3`.

## D-2026-10-15-5 — Round-3 protocol implemented behind flags; implementation choices
- **Flags (all default to round-2 behaviour; `default_config()` still equals `finalA_negcap.yaml`):**
  `train.val_protocol: legacy|fixed` (+ `train.val_seed: 12345`), `train.monitor` now validated against
  `config.MONITOR_METRICS` (adds `val_challenge_s7`, `val_auroc_s7`, `val_auroc_s10p`), `data.cap_mode: count|prevalence`
  (+ `cap_prevalence: 0.065`), `data.exclude_sources: []`, `data.ptbxl_database_csv: null`,
  `preprocess.window_stride_seconds: null`. Regenerating added only these 7 default-valued lines to the 29 generated YAMLs.
- **Fixed split:** scan -> split (from all scanned records, `val_seed`) -> cap the training half only. Strata are
  (source, any-positive, length group of the group's first record); each stratum shuffles with its own generator seeded by
  `(val_seed, crc32(stratum))`, so excluding a source (W1S) removes exactly that source's records from validation and moves
  nothing else. Legacy keeps the shared generator and the old key (pinned partition in `tests/test_val_protocol.py`).
- **PTB-XL patient groups are gated to `fixed`.** Under legacy the strata are shuffled in sorted order by one generator;
  PTB-XL's stratum comes before SaMi-Trop's, and `Generator.shuffle` of n items consumes n-1 draws, so grouping PTB-XL by
  patient (17,400 train records -> 15,095 patients) would also change which SaMi-Trop positives are validated. The table is
  not in `data_train_full` (WFDB files only), so r3 configs point `data.ptbxl_database_csv` at
  `physionet2025/training_data/ptb-xl-.../ptbxl_database.csv`; with no path, `ptbxl_database.csv` is looked for at the top
  of the data folder and one level down. Key = stem without `_hr` and leading zeros, as `build_split.py`.
- **Prevalence cap** ignores `max_records`; negatives = `round(n_pos (1-p)/p)`, drawn as `match_negatives_on` says; if
  fewer exist, all are kept.
- **Per-view validation metrics** mirror `experiments/scoring.view_mask` in `chagas.model.view_mask` (scoring imports pandas);
  equality is tested. They are NaN (logged) / `null` (manifest) when a view lacks a class. `resolve_monitor` checks the
  validation entries before training: an unscorable view falls back to `val_challenge` with a `RuntimeWarning`, and the
  manifest's new `split` block records the monitor actually used. `best_by_stage` is chosen by that monitor. WiSE-FT alpha
  selection still uses `val_challenge` (unchanged; no r3 config uses WiSE-FT).
- **Window stride lives in `preprocess`, not `model`** (all window settings and the only consumer, `preprocess_array`, are
  there). Strided starts every `stride` from 0 plus a right-aligned last window; more than `max_windows` are thinned to evenly
  spaced ones keeping the first and last. Test-time use is `predict_batched.py --window-stride` (not an environment variable
  in `load_model`), so the judged path reads nothing new. `run_r3.sh` writes `predictions_{A,C}_tta.csv`, `report_tta.md`,
  `report_tta_*.csv`; `aggregate.py` reads them with the run spec `run:tta` (per-run suffix rather than a global
  `--predictions-suffix` flag, so one table can mix normal and TTA groups).
- **`aggregate.py --rule r3`:** primary = S10+ AUROC delta > 1 SE with S7 TPR@5% delta >= -1 SE; secondary = S7 TPR@5% delta
  > 1 SE with S10+ AUROC delta >= -1 SE; `--rule r2` stays the default.
- **Status:** implemented and unit-tested; round-3 smoke and array not yet run.

## D-2026-10-16-1 — Round-3 verdict: W1R (5 s windows + hard-negative ranking loss), 3-seed ensemble, is the entry
- **Result (fixed validation protocol; 3 seeds; paired bootstrap; array 17885830, tables 17885831 / 17899069):**
  vs B0 — S10+ AUROC: W1 +0.043 ± 0.010, W1R +0.046 ± 0.012, W1S +0.038 ± 0.011, W1-TTA +0.041 ± 0.010; S7 TPR@5%:
  W1 −0.002 ± 0.005, W1R +0.004 ± 0.005, W1S −0.001 ± 0.005. All four pass the primary criterion against B0.
  vs W1 — S10+ AUROC: W1R +0.003 ± 0.007, W1S −0.005 ± 0.008, TTA −0.001 ± 0.001 (none > 1 SE); S7 TPR@5%: W1R
  +0.006 ± 0.005 (> 1 SE, S10+ not lower → secondary criterion), W1S +0.001 ± 0.004, TTA 0. Ensembles: W1R S7 0.410
  (+0.021 ± 0.007 vs W1 ensemble), S10+ AUROC 0.841; 5-seed W1 ensemble vs 3-seed: S10+ +0.003 ± 0.003 (not > SE).
  Length-cue gap: B0 +0.15, W1 +0.08, W1R +0.01, W1S +0.07. Source gap (SaMi-Trop − CODE-15 positives): B0 −0.04,
  W1 −0.02, W1S −0.01 (did not grow).
- **Decision (PLAN_R3 §5 applied as written):** candidate = **W1R**; ensemble size **3**; TTA **not** adopted (no gain);
  W1S not adopted. The entry is `final_r3`: shipped config + fixed validation protocol + prevalence cap 0.065 +
  S7 monitor + 5 s multi-window + ranking loss (Hong et al. 2025; 2.5 / 0.5 / top 20%) + `ensemble_members: 3`.
- **Caveat recorded:** W1R beat W1 on S7 by 1.2 SE, the weakest margin that satisfies the rule. Its stronger evidence is
  indirect: it removed the residual length-cue gap (+0.08 → +0.01) and gave the best ensemble on both views. W1
  remains the fallback if the entry's time-budget check fails.
- **Protocol effect:** B0 under the fixed protocol scored S7 0.386 / S10+ 0.781 vs 0.384 / 0.779 in round 2 — unchanged.
- **Status:** active; time-budget and container checks passed (D-2026-10-16-2).

## D-2026-10-16-2 — Entry checks pass: time budget, container, end-to-end
- **Time budget (SLURM 17902758, Titan RTX, 14.5 GiB cap, `data_train_full` 292,885 records):** the unmodified
  `train_model.py` with the default config trained the three members in 14,896 s (4.1 h; 1.4 h per member), and
  inference over 2 × 73,300 records took 3,139 s. At a 2.5× T4 slowdown the training projection is ~10.3 h against the
  organisers' 72 h, a margin far beyond the 30% required (PLAN_R3 §9.2). The TimeLimitCallback split (71 h / 3 members)
  is never reached.
- **Entry scores (3-member ensemble from one call):** S7 TPR@5% 0.416 / AUROC 0.808; S10+ AUROC 0.854; S10 AUROC 0.765;
  pooled A 0.454 / 0.845 — consistent with the round-3 W1R seed ensemble (0.410 / 0.841 on S7 / S10+).
- **Container (17902785 / 17902786):** the Apptainer rendering of the unmodified Dockerfile builds (22 min, rootless) and
  `train_model.py` → `run_model.py` → `evaluate_model.py` run inside it on the 400-record set with the default config
  (400/400 outputs). The organisers' Docker build itself is not exercised here (no daemon on the cluster); the
  rendering follows the Dockerfile step for step.
- **Decision:** `final_r3` (commit 3103ff9) is the entry to submit for external scoring; no further change before that.
- **Status:** active.

## D-2026-10-16-3 — Manuscript revised after an independent review; PTB-XL grouping difference in the entry is deliberate
- **Review (Fable, read-only) and rewrite (Opus):** 15 required and 4 optional changes applied: full round-3 rule stated in
  Methods (W1R qualified by its second clause), S10-only round-3 gain reported (+0.084 ± 0.027) against the SaMi-Trop
  source-cue objection, why W1 rather than MW was carried in and that the entry has no length-matched sampling, the
  held-out split named as the selection set of three rounds, "pre-registered" replaced by "fixed in writing before the
  runs", rounds named, original vs post-Challenge entry disambiguated, T4 time stated as a projection with its factor,
  source-cue diagnostics defined in Methods. Abstract 250 words; 13 pages.
- **Entry grouping:** the organisers' data folder has no `ptbxl_database.csv`, so the entry groups PTB-XL records
  individually (validation 29,273 records) while the round-3 runs grouped them by patient (29,250). All PTB-XL records are
  negative; the paper states the difference. Not a defect; no re-run.
- **Status:** active; `TODO(authors)` items remain (authors, funding, CRediT, AI disclosure, three literature numbers).

## D-2026-10-19-1 — Submission package frozen: tag `r3-submission`
- **Audits:** two independent read-only audits (runtime conformance, Dockerfile) found no FAIL (SUBMISSION_AUDIT.md). Their
  WARNs were fixed in 3213fa1: checkpoint download falls back to the Hugging Face mirror and is sha256-checked, pytorch-
  lightning pinned to 2.5.2 (the version every result used), pip cache off, `.dockerignore` patterns match at any depth,
  offline env vars, `run_model -v` logs records that cannot be preprocessed. Left as is: unused `exclude_label_issues`
  option, legacy modules and two unused CSVs in the tree (not imported).
- **Re-verification after the edits:** CPU tests 17967831 (174 passed); Apptainer rebuild 17967832 (BUILD OK, sha256 check
  executed); in-container entry run 17967833 (400/400, RUN OK).
- **Decision:** the commit tagged `r3-submission` is what goes to the organisers; no further change to the judged path
  without re-running the three checks above. Not exercised: the organisers' own `docker build` (no daemon reachable).
- **Status:** active.

## D-2026-10-19-2 — Checked against the organisers' instructions; unlabelled training headers are skipped, not fatal
- **Checked (moody-challenge.physionet.org/2025/submissions, python-example-2025 `main`):** code in the root of `main`
  (done); `train_model.py` and `run_model.py` byte-identical to upstream; `helper_code.py` differs in one line
  (`np.argsort(kind='stable')` vs upstream `stable=True`, which needs numpy ≥ 2 — our image pins 1.26.4; the organisers
  substitute their own copies of these files anyway); Dockerfile "DO NOT EDIT" lines intact; versions pinned;
  g4dn.4xlarge / 60 GB / optional T4 / 72 h training / 24 h validation all within our measurements; `load_model` does the
  setup; image built and run on records before submitting. Added a root README.md. Table in SUBMISSION.md.
- **Change:** the organisers say they stress-test with altered labels and data. A training header without a
  `# Chagas label:` line used to abort the whole run (`chagas/dataset.py` re-raised the tripwire). It is now skipped and
  counted (`[chagas] N of M records skipped`); a run with no labelled record still fails loudly. The held-out-label tripwire
  stays in inference (`want_label=False` there as before). Test added (`test_training_scan_skips_unlabelled_headers`).
- **Not changed:** numpy stays at 1.26.4 (the version every result and the container run used); `evaluate_model.py` stays
  at the earlier upstream version (the organisers score with their own code).
- **Re-verification:** CPU tests 17969156 (175 passed); Apptainer rebuild 17969157 (BUILD OK, sha256 OK); in-container
  entry run 17969158 (400/400, RUN OK). Tag `r3-submission` and `main` moved to this state.
- **Status:** active.

## D-2026-10-30-1 — External scores received for the post-Challenge entry (focus-issue submission F28)
- **Organisers' scores (commit 355ff92, scored 2026-10-19):** validation 0.477 (AUROC 0.794); test REDS-II 0.371 (0.745),
  SaMi-Trop 3 0.371 (0.780), ELSA-Brasil 0.125 (0.582); test mean 0.289. Original entry (CinC 2025-416): 0.323 / 0.329 /
  0.281 / 0.125, mean 0.245, rank 8/40. Gain +0.044 on the ranking metric (+0.042 REDS-II, +0.090 SaMi-Trop 3, 0 ELSA).
  0.289 lies between the official first (0.323) and second (0.283) places. `experiments/results/EXTERNAL_SCORES.{md,csv}`.
- **Reading:** the within-format internal gains transferred to REDS-II and SaMi-Trop 3; ELSA-Brasil is 0.125 for the
  winner and both of our entries, so that cohort does not separate entries at TPR@5%. The hidden AUROCs (0.745 / 0.780)
  are below our internal 10 s-format AUROC (0.854), as expected for a selection set and for cohorts of a different
  population. The paper's "untested" statements are now replaced by these numbers (section 3.7).
- **Second focus-issue entry (one remains):** not spent. Candidates with internal evidence are weak (5-seed W1R was not
  tested; 5-seed W1 gained +0.003 ± 0.003). Decision deferred to the user; recommendation: hold it until a change shows a
  within-format gain beyond one SE, or use it on a diversity ensemble (W1R + W1S) only after an internal run.
- **Status:** active.

## D-2026-10-30-2 — Manuscript reframed around the adaptation of the pretrained ECG-FM encoder
- **Request:** make the pretrained foundation model and the team's modifications (layer aggregation, two-stage fine-tuning
  with layer-wise decay, demographic encoder, 5 s windows, loss, ensembles, validation protocol) the main story; the
  record-length shortcut becomes the evaluation lesson rather than the headline; prose must read as written by a person.
- **Method:** an independent planning pass (Fable, read-only) mapped every candidate claim to its evidence and listed the
  claims the data do not support (no non-foundation-model baseline; no single change can be credited with the external
  gain; FiLM gave no within-length gain; 5 s windows confounded with cue removal); a rewrite pass (Opus) executes the plan;
  `paper/prose_check.py` measures paragraph/sentence profile, stock phrases and hedges before and after.
- **New evidence gathered for the reframing:** learned layer-aggregation weights of 48 checkpoints
  (`experiments/layer_weights.py`, SLURM 18197159, `results/entry_final_r3/layer_weights.csv`): frozen-encoder models put
  3.2× more weight on layer 7 than on layer 12 (0.129 vs 0.040); every fine-tuned model stays within 0.067–0.095 of
  uniform, identically across seeds and 5 s/10 s inputs. Reported as an observation with the optimiser-step confound stated.
- **Not changed:** results, numbers, attributions, decision-log framing, limitations (selection set; one external score).
- **Outcome:** rewrite done in two passes (Opus) with an independent accuracy-and-voice review (Fable) in between; 15 pages, abstract 249 words, body + captions ≈ 7,700 words, hedge rate 1.5 → 4.5 per 1,000 words, no stock phrases. New title: "Fine-tuning the ECG-FM foundation model for Chagas screening: what transferred to the hidden cohorts of the PhysioNet Challenge 2025". New figure 5 (layer weights), new refs dong2025, nguyen2025mol, gow2023.
- **Status:** active.

## D-2026-11-05-1 — Manuscript restructured after a referee-style read; round 4 opened for the last hidden-test entry
- **Review (Fable, fresh eyes):** the shortcut was in Table 1 on page 2 and "discovered" on page 5; Methods read as a lab
  notebook (three rounds, ~15 run labels, rules unreadable as prose); eleven Results subsections for five findings; the
  fine-tuning caveat four times; prose "sanded to one grain" (aphoristic opener → numbers → verdict clause, "from A to
  B" ×18, no asides); the subtitle promised an attribution that 4.3 disclaimed.
- **Rewrite (Opus):** title "Fine-tuning ECG-FM for Chagas screening once a recording-length shortcut is controlled:
  internal evidence and one hidden-cohort score"; the length–label association stated in 2.1 as a property of the data;
  Methods = Data and evaluation / Model and training / Experimental design with one rules table (Table 2); Results in six
  subsections; round-3 re-trained runs renamed B0′/W1′; Discussion cut ~40%; new 5-page supplement (S1 full rules, S2
  learning rate, S3 layer weights, S4 round-2/3 tables and figures, S5 ladder AUROC figure, S6 reconstruction/timing, S7
  views B and C). Body + captions 7,445 → 5,853 words; abstract 246; 12 + 5 pages. Five authors'-voice sentences added
  only where DECISIONS entries support them (D-2026-09-30-2, D-2026-09-21-5, D-2026-09-29-1/3, D-2026-10-15-4).
- **Round 4 (PLAN_R4.md):** cross-configuration ensembles from saved predictions do not beat the scored W1R ensemble
  (job 18319010); eight training runs queued (W1R seeds 45/46, MWR ×3, W1RS ×3; array 18319086). Rule written first:
  a candidate must beat the scored ensemble on S10 AUROC by > 1 SE without losing on S10+ or S7; otherwise the
  recommendation is to spend the last entry on attribution (W1′ without the ranking loss). The user decides.
- **Status:** active; round-4 runs in progress.

## D-2026-11-05-2 — Round-4 verdict: by the rule, a five-member W1R ensemble is the candidate for the last entry
- **Result (array 18319086, table 18321983; ensembles vs the scored W1R three-seed ensemble, paired bootstrap):**
  W1R×5 — S10 AUROC +0.007 ± 0.005 (1.4 SE), S10+ AUROC +0.003 ± 0.003, S7 TPR@5% +0.011 ± 0.004, pooled A +0.013 ± 0.005;
  length-cue gap 0.008, source gap −0.003 (unchanged). MWR — S10+ +0.017 ± 0.007 but S10 +0.001 ± 0.013 and S7 −0.016 ± 0.007
  (fails the guard); MWR+W1R six-member mix — S10+ +0.013 ± 0.004, S10 +0.002 ± 0.006, S7 −0.006 ± 0.005 (fails the S10
  primary). W1RS — worse on every view. W1′ (the attribution candidate) — S10 −0.007 ± 0.012, S10+ −0.008 ± 0.007, S7
  −0.021 ± 0.007, gap 0.085.
- **Rule (PLAN_R4 §3) applied as written:** W1R×5 is the only candidate that gains on S10 by more than one SE without
  losing on S10+ or S7. The S10 margin is 1.4 SE; the S7 and pooled gains are 2.5 SE. Expected external effect: small and
  non-negative (an ensemble-size change only). `experiments/configs/final_r4.yaml` = final_r3 with `ensemble_members: 5`.
  Projected training 5 × 1.4 h ≈ 7 h on a Titan RTX (~17 h on a T4); inference about 1.6× the three-member time.
- **Alternative, not chosen by the rule:** spend the entry on attribution with W1′ (no ranking loss), which the paper's
  Discussion 4.3 says is the only way to learn which change moved the hidden score. It scores lower internally on every
  view, so it buys knowledge, not score.
- **Decision:** the user's. Nothing is re-shipped; the package default stays final_r3 until the user chooses.
- **Status:** open.

## D-2026-11-13-1 — Hackathon entry H29 identified from the repository: not a filter change
- **User recollection:** the CinC 2025 hackathon entry (team Chagas_detector, H29, test mean 0.227, rank 3 of 11 scored;
  validation 0.222 / REDS-II 0.293 / SaMi-Trop 3 0.257 / ELSA-Brasil 0.132) was "the original entry with only the band-pass
  (or some filter) changed".
- **Record (every branch, all 33 commits from the official entry 73b1f95 of 2025-08-10 through 2025-09-30, plus the whole
  history for filter words):** the submitted pipeline's cleaning call `nk.ecg_clean(lead, sampling_rate=500)` is identical at
  every commit; no low-pass, high-pass, band-pass, notch, neurokit-parameter or package-version change exists before the 2026
  ablation (0.5–45 Hz, 989f080 / 462cfde). The only filter-adjacent change on hackathon day is the powerline-interference
  augmentation; the hackathon-day commits (8ec1ec9 … fa155fb, last at 21:02 BRT before the 23:59 deadline) add the powerline-interference
  and crop/shift augmentations (switched on), pos-weight 5 with 5× oversampling, age/sex through a FiLM-style encoder
  (`include_wide_feats=True`), entire-recording windowing and 11 epochs, encoder frozen; the soft-label code is present but
  off (`do_multitask` unset), so labels were hard. The one commented-out `bandpass_filter_func(... lowcut=0.5, highcut=45)` of that day is in
  the cardioformer loader (55d8601), a different model, never enabled.
- **Decision:** the paper describes H29 from the record (frozen entry + powerline/crop-shift augmentation, class weighting,
  FiLM-style demographics, hard labels; 11 epochs), led by the augmentation as the user remembers it, cites the hackathon table, and uses it as a second externally scored point; it also corrects the ELSA-Brasil
  sentence (H29 scored 0.132 there). `EXTERNAL_SCORES.csv` row updated.
- **Status:** active.

## D-2026-11-13-2 — The second focus-issue entry is not used (user decision)
- **Decision (user, 2026-11-13):** no further hidden-test submission. The round-4 candidates (D-2026-11-05-2) stay as
  internal evidence; `final_r4.yaml` is kept but is not the package default; the paper reports the external scores it has
  (official entry, hackathon entry, revised entry) and keeps the statement that the revised entry's gain is not attributable
  to a single change.
- **Status:** closed.

## D-2026-11-13-3 — Uncertainty is now a patient-level (cluster) bootstrap; every table regenerated
- **Why:** a referee-style read (Codex, gpt-6.1-sol) pointed out that the bootstrap resampled held-out records although
  CODE-15% has 1.47 examinations per patient, so SEs and CIs were optimistic.
- **Change:** `experiments/scoring.py` `bootstrap_unit="patient"` (default; `"record"` kept): each resample draws patient
  groups from the split CSV (`c15_<patient>`, `ptb_<patient>`, one group per SaMi-Trop record) with the same seed convention,
  so draws stay paired across models and views; tests in `tests/test_bootstrap_patient.py` (CPU suite 18489585 passed).
  Regenerated on SLURM: RESCORED (18489670), R2 (18489671), R3 (18489672), R3_W1 (18489673), R4 (18489674), mixes
  (18489675), per-run reports (18489676). Record-level tables kept in `experiments/results/_record_level_backup/`.
- **Effect:** SEs of paired differences grow by about 5–25% (e.g. round-2 W1 S10+ AUROC +0.056: SE 0.0102 → 0.0106; W1R vs
  W1 on S7 TPR@5% +0.006: SE 0.0049 → 0.0055, i.e. 1.3 → 1.1 SE). Rule outcomes of rounds 2 and 3 are unchanged
  (`*_rule.csv` identical). Round 4's margin (W1R×5 on S10) becomes ≈1 SE; moot, since the second entry is not used
  (D-2026-11-13-2). Paper macros regenerate from the new tables; the Methods text describes the patient-level bootstrap.
- **Status:** active.

## D-2026-12-14-1: Manuscript revised after co-author review (reviewer comments applied)

- **Decision:** the co-authors' review comments on `paper/main.tex` were applied, on top of the author-edited text the
  user supplied (new Significance sentence, S7/S10/S10+ paragraph rewritten, "cosine decay" wording, author spelling
  Ardalan). Changes: (1) the training paragraph and the Introduction now say that training had two stages, the head
  first with the encoder frozen and then the transformer layers, so the layers are no longer described as fine-tuned
  "in two stages"; (2) "cosine decay learning rate schedule" (no restarts; the schedule is plain cosine decay with 5%
  warm-up); (3) the head is described layer by layer instead of "a head of dropout"; (4) the pipeline figure shows the
  sigmoid as its own box after the mean of the K window logits (the code applies the sigmoid to the averaged logit,
  `chagas/model.py` `predict_proba`), and the caption says so; (5) "on average 1.47 examinations per patient", since the
  count varies between patients; (6) the 50/60 Hz notch filters are named once, in a rewritten filter sentence that
  keeps the attribution (Butterworth band-pass after Hong et al 2025; cut-offs, zero-phase application and the two
  notches ours) and says the standardisation is per lead over the whole record, as in `zscore_per_record`.
- **Consequence:** the abstract was trimmed to 249 words to absorb the longer Significance sentence (limit 250).
  13 + 6 pages, no overfull boxes; Overleaf bundle `paper/overleaf_20261214.zip`. `TODO(authors)` items unchanged.
- **Status:** active.

## D-2026-12-18-1: Manuscript revised after the second external review

- **Decision:** the two external review documents (A1-A26 wording items, N1-N12 methodological items; C1-C13 and
  I1-I11 were never supplied) were adjudicated item by item and applied to `paper/main.tex` and
  `paper/supplement.tex`. Applied: A1-A20 and A22-A26 (A11 deleted; A1, A2 and A21 through a rewritten abstract,
  A21 first sentence only), N1-N12, and the extra instances of the same patterns (subsection title of 4.2, "rather
  than" at the frozen-arm sentence, the hackathon-team sentence, "did not prevent it", the filter imperative, the
  colon reveal in the limitations, "so we did not train more members"). Merged pairs: A4 + A23 (+ N4), A6 + A25,
  and A1 + A21 (+ A2) in the abstract. Hidden-cohort duration is attributed to the organisers' description
  ("approximately 10 s", `reyna2025`), with no claim that a distribution was published.
- **User instruction (2026-12-18), overriding the N8 item:** the paper names no commit hash or submission number.
  "commit 355ff92", "submission F28 of the focus issue" and "(commit fa155fb)" were removed from `main.tex`; the
  section on the hidden cohorts keeps the date (19 October 2026), the seeds (42-44) and the fact that the organisers
  ran the unmodified entry scripts. The repository tag `r3-submission` in the data statement is a tag name and stays.
- **New macros (paper/make_assets.py):** `\nTestPatients` 50,744 and `\nTrainPatients` 202,976 (`numbers.tex`;
  distinct split groups per side of `split.csv`); `\nTopFiveRecords` 3,665, `\nTopFivePatients` 2,486,
  `\patientSensA` 0.446, `\patientSensSseven` 0.413 (`numbers_r3.tex`, `top5_patient_macros`; entry
  `predictions_A.csv` joined to the split's patient groups, stable sort by probability, top `int(0.05 n)`; a positive
  patient counts as found when one of its positive records is in the top set); `\ppvReds` 15%, `\ppvSami` 15%,
  `\ppvElsa` 5% (`numbers_ext.tex`; TPR@5% x 0.02 / 0.05 from `EXTERNAL_SCORES.csv`, prevalence after the organisers'
  oversampling, Reyna et al. table 2). `\nTopFivePatients` groups PTB-XL by patient, as the split and the bootstrap
  do; grouping PTB-XL by record, as the adjudication's draft computation did, gives 2,507. No other macro changed.
- **Supplement:** note 6 renamed "Reconstruction, timing and reproducibility" and given a paragraph on seeds, software
  versions, the tie rule of TPR@5% and the configuration file of every run.
- **Orchestrator pass after the writer:** five sentences re-plained (hidden-cohort duration "where that holds", the
  patient-level sensitivity sentence, a duplicated hard-label clause removed, the post-hoc discovery sentence un-fronted,
  the hidden-cohort prevalence sentence). Figure 2 input box checked: 300-1000 Hz is the sampling-rate set of the
  hidden cohorts (REDS-II and ELSA-Brasil 300 Hz, SaMi-Trop 3 300-1000 Hz).
- **Consequence:** abstract 247 words including the four labels (limit 250). main.pdf 14 pages (references now run
  onto page 14), supplement 6; no overfull boxes, no unresolved references. Overleaf bundle
  `paper/overleaf_20261218.zip`; single-file `paper/main_standalone.tex` regenerated (untracked, compiles alone to the
  same 14 pages).
- **Status:** active.

## D-2026-12-18-2: Round 5: frozen-to-convergence comparator and short-record check

- **Decision:** run two checks that close gaps the manuscript leaves open (user request, 2026-12-18). (1) F1 / F1R:
  the round-3 W1 / W1R runs with stage 2 skipped and stage 1 (frozen ECG-FM encoder, learnable 12-layer aggregation,
  MLP head) trained to stage 2's stopping rule (16 epochs max, patience 3 on validation S7 TPR@5%), three seeds each.
  (2) Records shorter than the 5 s window: a new `preprocess.short_record_mode` (`pad` = current, default; `tile` =
  repeat the record cyclically to fill the window, nothing masked), an inference-only override
  `predict_batched.py --short-record-mode`, the round-3 entry re-scored with `tile`, and `experiments/short_records.py`
  (published vs < 5 s records removed vs tiled, paired patient bootstrap).
- **Why:** the paper compares stage 2 only with a stage-1 head trained for one epoch (step 1,406 of a 2,000-step cap;
  stage 1 validates at epoch ends only), so "fine-tuning beats a frozen encoder trained to convergence" was untested;
  and the < 5 s treatment (zero-pad, masked) was never compared with an alternative.
- **Rule summary (PLAN_R5.md section 3, written before submission):** F1 vs W1 primary, F1R vs W1R secondary, seed
  mean and ensemble; "fine-tuning better" / "frozen matches" / "frozen better" / "mixed" from one-SE margins on S10+
  AUROC and S7 TPR@5% (round-3 rule structure; a heuristic, reported whichever way it falls); qualified as "not
  converged within the 16-epoch budget" if any frozen run selects its last epoch without early stopping. Short
  records "sensitive" if removal or tiling moves view-A or S7 TPR@5% by more than one paired SE; no decision depends
  on it.
- **Shipped behaviour:** unchanged. `short_record_mode` defaults to `pad` and is omitted from serialised configs while
  at its default, so every existing YAML, config SHA-256 and model manifest is byte-identical (`make_configs.py`
  regenerated: only `configs/r5/` and `configs/r5_smoke.yaml` are new). `batch_r3_smoke.sh` takes an optional
  `SMOKE_CFG` (default `r3_smoke.yaml`, behaviour unchanged) and also runs `--short-record-mode tile`.
- **Pad-only short-record numbers (local, saved predictions):** held-out < 5 s: 283 records (275 CODE-15%, 8
  SaMi-Trop), 8 positives, all SaMi-Trop. Removing them moves TPR@5% by at most 0.0016 (B0, S7, 1.2 SE); entry
  A +0.0004 ± 0.0010, S7 +0.0000 ± 0.0012; W1 A +0.0002 ± 0.0011, S7 −0.0008 ± 0.0011.
- **Cost:** 6 training runs (~1.5-3 h each, 4 at a time), one smoke, one inference job, two CPU jobs.
- **Jobs:** CPU tests 19136536 (`.r5_tests_id`); smoke 19136537 (`.r5_smoke_id`); array 19136538, afterok smoke
  (`.r5_array_id`); table 19136539, afterany array (`.r5_table_id`); short-record job 19136540, afterok tests
  (`.r5_short_id`).
- **Status:** active; jobs queued.

## D-2026-12-18-3: Stage-1 checkpoint is the one-epoch checkpoint, not the 2,000-step model

- **Finding (while setting up round 5):** stage 1 runs `stage1_max_steps` = 2,000 optimiser steps but validates only at
  epoch end (`val_check_interval` 1.0); an epoch of the capped training set is 1,405-1,406 steps
  (`results/<run>/model/metrics/member0/stage1/metrics.csv` for r2_MW_s42/s43, r3_W1_s42, r3_W1R_s43). `_load_best`
  restores that single checkpoint, so the model entering stage 2, and the alpha = 0 frozen arm of round 2, is the head
  after one epoch; the last ~600 stage-1 steps are discarded.
- **Decision:** the paper now says so (Methods 2.2 and Results 3.3); no re-run, since every two-stage run in the paper
  shares the behaviour and the shipped entry trained the same way. Round 5's F1/F1R (frozen to convergence, validated
  every epoch) answers the question the one-epoch frozen arm cannot.
- **Status:** active.

## D-2026-12-19-1: Manuscript revised after the third review; round-5 result, rank-based length cue

- **Finding, round 5 (rule of D-2026-12-18-2):** fine-tuning better in all four comparisons. W1' minus F1 (mean of
  three seeds; paired SE / two-level SE): S7 TPR@5% +0.039 (0.008 / 0.014), S10+ AUROC +0.023 (0.009 / 0.011), S10
  AUROC +0.032 (0.019 / 0.021). W1R minus F1R: +0.047 (0.011 / 0.016), +0.025 (0.008 / 0.013), +0.027 (0.015 / 0.019).
  All nine seed pairs agree in sign on these three metrics. Every frozen run stopped early (4-8 epochs). Removing or
  tiling the 283 held-out records shorter than 5 s moves the entry's TPR@5% by at most 0.0004 (views A, B, S7).
- **Finding, length cue:** the length-cue gap (difference in mean probability between short and long CODE-15% negatives)
  depends on the probability scale. The length-cue AUROC (`scoring.length_cue_auroc`, 0.5 = no separation) is 0.86 for
  B0', 0.75 for W1', 0.73 for W1R, 0.74 for the entry, 0.53 for MW (alpha = 1) and 0.56 for MWR. W1R's fall in gap
  (+0.08 to +0.01), which D-2026-10-16-1 counted in its favour, came from compressed probabilities. Only length-matched
  negatives bring the cue near 0.5. The choice of W1R still follows from the second clause of the round-3 rule
  (S7 +0.0061 +/- 0.0055), but the two-level SE of that gain is 0.016. The shipped entry does not change.
- **Finding, labels:** a patient's other short records agree with a positive short record in 60% of cases (7,292 of
  12,170), the long ones in 5% (33 of 707). 85 S10 negatives belong to patients positive on a short record; the entry
  ranks them above the other negatives with AUROC 0.859. Entry S10 AUROC: 0.765 published, 0.766 without the 85,
  0.815 with the 85 counted as positives.
- **Decision:** (1) the paper reports the length-cue AUROC in place of the gap; the gap stays in the rule texts, the
  supplementary tables and the sentence that discloses its use in round 3. (2) Round 4 is reported (five-seed W1R
  qualified, MWR and W1RS did not, no second entry). (3) ELSA-Brasil: the earlier text blamed the resolution of TPR@5%;
  it now gives positives found (35 and 37 of about 280) and the SE (0.020). (4) Comparisons that carry a conclusion get
  a two-level SE, sqrt(SE_paired^2 + sd_a^2/n_a + sd_b^2/n_b). (5) Supplementary note 8 holds the length-label analysis.
  (6) The title stays.
- **Reviewer comments ruled on:** accepted: C5, C6, C8-C10, C13, I2, I3, I5, I8, I9. Accepted with changes: C1-C3, C7, C11,
  I4, I6, I7, I10, A28. C4: the repeated 0.801 is correct (round-2 B0 ensemble, S7 and S10+); only the label was added.
  C12 and I11: facts only the authors have remain open. I1: answered by round 5. A27 rejected, because ELSA-Brasil has
  about 280 positives and the score does not take "few distinct values". Nested cross-validation (I4, I6) rejected: about
  110 GPU-h, and it would still inherit choices made on these data.
- **New files:** `experiments/configurations.py`, `length_rank.py`, `length_association.py`, `two_level.py`,
  `batch_r5_checks.sh`, `tests/test_length_checks.py`; `paper/numbers_r5.tex`; tables `tab_frozen`, `tab_round3_full`,
  `tab_round4`, `tab_twolevel`, `tab_length`. `tab_alpha` removed (its rows are in supplementary table S3).
  REPRODUCE.md section 10 has the commands. The new result CSVs are under the ignored `experiments/results/` and need
  `git add -f`.
- **Jobs:** analyses 19160842, full test suite 19160843 (212 passed).
- **Status:** active; awaiting author review. Author items: CRediT roles, competing interests, AI-use wording, ethics
  sentence, spelling of one author name in the 2025 paper's reference, a new tag and Zenodo DOI covering rounds 4 and 5.

- **Orchestrator check of D-2026-12-19-1:** length-cue AUROCs, within-patient agreement and the S10 relabelling were
  recomputed with separate code and agree; the cohort counts were read in the organisers' PDF (arXiv 2510.02202,
  tables 1 and 2). Section 4.2 now says the format differences "would fit" two recording systems, since no source names
  them. The tag `r3-submission` was removed from the data statement because it predates rounds 4 and 5; a new tag is for
  the authors. `paper/make_standalone.py` writes the single-file version.

## D-2026-12-21-1 — Fourth review round (Saman Parvaneh's "what remains" list): rulings and edits
- **Rulings (adjudication sheet, Fable 5.2):** C4: the two 0.801 values are different quantities (round-2 B0 ensemble
  AUROC 0.8007 on S7, 0.8015 on S10+; F1 seed-mean S10+ AUROC 0.8010); section 3.5 gives the first two to four decimals and
  the abstract no longer quotes the third. C5: no change. C11: the round-2 table moves to the main text (table 5), so
  "+0.008 ± 0.002" is its W1 row. C12: `nguyen2025` follows the Crossref record of doi 10.22489/CinC.2025.416 (title
  "Finetuning Foundational ECG Models to Detect Chagas Disease"; Ardalan before Manafi); CRediT roles stay with the authors.
  I4: answered, no change beyond the count of configurations. I5/N7: 95% intervals for the round-5 differences,
  d ± t × two-level SE with Satterthwaite (1946) degrees of freedom (two per seed variance, bootstrap term taken as known);
  the normal quantile was rejected because each seed variance has two degrees of freedom. Primary pair F1 vs W1':
  S7 TPR@5% +0.007 to +0.071, S10+ AUROC +0.001 to +0.044, S10 AUROC −0.010 to +0.074 (includes zero); W1R vs F1R S10+
  AUROC −0.005 to +0.055 (includes zero). 37 configurations were scored on the held-out split; no multiplicity correction.
  I6/N3: no cross-validated estimate (D-2026-12-19-1 stands). I9: the class weight and oversampling (about 25-fold
  together) are stated as untuned and unablated; the mains augmentation's position after the filters is stated as
  inherited from the hackathon entry and untested by itself. I10: abstract cut to five numbers; glossary is table 2 of
  the main text. I11/N12: new "Conflict of interest" section (`\conflict` in the preamble) with the employment and funding
  statement and the first author's disclaimer that the study is not an ongoing Edwards Lifesciences project (stock and
  other interests: TODO(authors)); software versions in section 2.2 and supplementary note 6; tie rule in section 2.1.
  Title unchanged (author decision); author list order unchanged.
- **Checks made before writing:** hackathon-day loader (`dataloader.py` at the last hackathon commit of 2025-09-14)
  applies augmentation after `nk.ecg_clean` and before normalisation; `chagas/augment.py` stage S runs after cleaning
  and before the z-score. Run environment from each run's `run_info.json` and the conda env metadata: Python 3.9.23,
  torch 2.7.1+cu118, lightning 2.5.2, numpy 1.26.4, scipy 1.11.4, scikit-learn 1.1.1, pandas 1.4.2, neurokit2 0.2.10,
  fairseq-signals 1.0.0a0. Dockerfile: CUDA 12.1 Ubuntu 22.04 base image, torch 2.5.1 from the cu118 index (the earlier
  supplement sentence "PyTorch 2.5.1 with CUDA 12.1" was wrong). Ties: `helper_code.compute_challenge_score` (int(0.05 n),
  10^4 permutations) and `scoring.RankedScores.metrics` (floor(0.05 n), tied records share the remaining slots) agree in
  expectation. Count of 37 from `experiments/results`: 8 ladder steps, row1b/row5d, B0, final_full and finalB_stepval,
  two lower learning rates, round 2 (5), round 3 (6), round 4 (3), round 5 (2), the entry, the entry with short records
  tiled, and four mixed ensembles (R3_MIX_A: 3, R4_TABLE_A: 1). Smoke runs are not counted.
- **Deviations from the sheet:** (1) Step 2 did not introduce oversampling: steps 0-1 sampled the classes equally
  (pos_weight 1, oversample 14.3); step 2 set pos_weight 5 and oversample 5. Section 2.2 says so. (2) The mixed ensembles
  were round-4 candidates that failed that round's rule (D-2026-11-05-1, R3_PROGRESS), so the supplement says that
  instead of "no decision used them". (3) Step 0 also used the neurokit cleaner, so the supplement says "Step 0 and the
  two steps repeated with the original signal cleaner ran neurokit2 0.2.10". (4) Welch is not cited; the text cites only
  Satterthwaite (1946), in the main text and in the caption of table S4. (5) Several new sentences were reworded to
  remove fronted phrases; the colon in the supplementary tie sentence was split into two sentences.
- **Assets:** `make_assets.py` gains `two_level_interval`, `interval_text`, the `...CI` and `\nConfigsScored` macros,
  `\bzEnsSsevenAucFour`/`\bzEnsStenPlusAucFour`, an interval row in `tab_frozen` and an interval column in
  `tab_twolevel`, with asserts for every statement the text makes about them. Supplementary tables renumbered
  (S1 learning rate, S2 round 3, S3 round 4, S4 two-level, S5 length); `\stabGlossary` and `\stabRoundTwo` removed.
- **Status:** active; awaiting author review. Author items: CRediT roles, stock or other interests, company check of the
  conflict-of-interest wording, confirmation of the count of 37.
- **Orchestrator check of D-2026-12-21-1:** main text now also mentions the four mixed ensembles under round 4, to match
  supplementary note 1; two sentences reworded (frozen-table caption, mains-filter sentence). Title kept as the authors set
  it. The manuscript's own author order is the authors' choice and was not changed.

## D-2026-12-21-2 — Main text condensed to the 8,000-word limit; detail moved to the supplement
- **What:** the condensation sheet of review 5 (planner Fable 5.2; 58 edits to `main.tex`, 9 to `supplement.tex`) was
  applied as written, then read in context and touched up (see deviations). No table, figure, number, conclusion or
  reference changed; title, authors, abstract, conclusion and declarations untouched. Table, figure, `\stab` and `\mtab`
  numbers unchanged. Pages: main 16 → 15, supplement 8 → 9.
- **Cut as repetition:** label quality by source (intro and 2.1); wang2025 frozen-vs-fine-tuned (intro and 2.4);
  duration-only AUROC restated in 3.1; "the final model uses neither" (kept once, 2.1); fine-tuning gains restated in
  4.1; "cannot identify the contribution of each change" (kept once, 4.3); paired SEs recited in 3.3 beside table 7;
  definitions repeated in the captions of tables 5, 6 and 7; the hackathon recipe listed twice.
- **Deleted without destination (no reviewer asked for them):** the opening paragraph of 4.2 (65-team medians, one
  team's local-versus-hidden example) with its verification comment; the future-work sentence citing nguyen2025 in 4.2;
  the medical-imaging shortcut sentence (zech2018, degrave2021 move into the geirhos2020 citation); dong2025's inference
  detail; wang2025's other encoder; the winner's per-cohort scores; "the yield scales with prevalence"; the ELSA-Brasil
  AUROC sentence of 3.6 (both values are in table 8, the entry's also in 4.3).
- **Moved to the supplement (the finding stays in the main text):** note 1: the dead-code padding mask (ladder, step 1),
  the definition of the source gap, and the round-3 validation-protocol mechanics with the origin of the 6.5% training
  prevalence (new paragraph before round 4). Note 2: the all-negatives run and its 500-step validation check. Note 4:
  the W1R, five-seed W1R, MWR and round-3 B0' ensemble numbers, and the W1S source-gap result. Note 5: the step-by-step
  mean probability of PTB-XL records. Note 6: why layer outputs are read with forward hooks; the patient-level
  sensitivity counts (N1; main 2.1 keeps "within 0.01 of the record-level TPR@5%"); the hackathon entry's due date and
  augmentation specifics. Note 7: the two scores of step 1 with the original cleaner and the cleaner's attenuation of
  the band above 45 Hz (`supplement.tex` now loads `numbers_filter.tex`).
- **Reviewer points not kept whole in the main text:** N1 (the four counts, now note 6), C8 (the two equal scores of
  step 1 with neurokit, now note 7), I7 (the entry's ELSA-Brasil AUROC sentence; table 8 and 4.3 keep the value).
- **Counter:** `paper/prose_check.py` now skips the bodies of `tikzpicture` and `tabular` environments (figure-2 drawing
  code and the cells of the three tables typed in main.tex). The six generated tables are `\input` and were never
  counted, so this treats all tables alike. On HEAD d4094e4 the patched script reads 8,823 (unpatched 9,702).
- **Counts after the edits:** `prose_check.py` "words (body, prose paragraphs only)" 7,865 (abstract 247 included;
  paragraphs under 25 words excluded, as before). Body prose from Introduction to the end of the Conclusion, counted by a
  script that drops comments, table and figure environments, section headings and labels, strips formatting macros
  (`\emph`, `\textit`, ...) and tokenises the rest with `prose_check.strip_tex` (a macro, a `$...$` span or a
  citation counts as one word; no paragraph floor): 7,123 (8,037 at HEAD); with the 10 figure and table captions,
  7,614 (8,565). Abstract 247 by the same tokeniser, 240 words in the rendered PDF, labels included.
- **Deviations from the sheet (writer's reading):** intro: the section pointer now follows the claim it supports
  ("differs by recording length (section 2.1), ... so we compare"); 2.1: bootstrap "resamples the patient groups
  defined above"; 2.5: "so that it transfers" restored (a prevalence does not transfer by itself); 3.1: "Record length
  alone separates the labels of the held-out CODE-15% records"; 3.2: "The difference in S10 AUROC from B0' was ..." (the
  macro carries a sign and its SE, so "higher by" read badly); 3.3: the S10+ and S10 parentheses name the difference
  and the two-level SE; 3.5: MWR's length-cue AUROC is stated as the mean of its seeds; 3.6: hackathon entry "was"; 4.1:
  the three effects of fixed windows keep an antecedent ("these three effects") and the third effect keeps its wording;
  4.2: "any of our scores or the gap between internal and hidden scores" (no "here"). Supplement: in note 2 the moved
  sentence on the selected epoch was dropped, because the note already says both peaks came within the first two epochs
  for every seed; in note 6 "For the post-Challenge entry" and "It added" (the note uses "the entry" for the
  post-Challenge entry), and the closing "Its other components are listed in the main text" was dropped.
- **Assets:** `main.pdf`, `supplement.pdf`, `main_standalone.tex` and `overleaf_20261221.zip` regenerated; the bundle's
  main.tex, supplement.tex and main_standalone.tex compile (15, 9, 15 pages; no undefined references, no overfull boxes).
- **Status:** active; awaiting author review. Section 7 reserve cuts of the sheet not taken.
