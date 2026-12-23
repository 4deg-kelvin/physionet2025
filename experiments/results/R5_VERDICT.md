# Round 5 verdict (PLAN_R5.md section 3; mechanical)

Δ = frozen minus fine-tuned ± paired patient-bootstrap SE (A predictions).  The one-SE margin is a heuristic, not a test.

| comparison | kind | Δ S10+ AUROC | Δ S7 TPR@5% | Δ S10 AUROC (diagnostic) | verdict |
|---|---|---|---|---|---|
| F1 vs W1 (primary) | seed mean | -0.0226 ± 0.0088 | -0.0389 ± 0.0080 | -0.0320 ± 0.0188 | fine-tuning better |
| F1 vs W1 (primary) | ensemble | -0.0304 ± 0.0091 | -0.0421 ± 0.0089 | -0.0445 ± 0.0187 | fine-tuning better |
| F1R vs W1R (secondary) | seed mean | -0.0250 ± 0.0079 | -0.0469 ± 0.0105 | -0.0271 ± 0.0147 | fine-tuning better |
| F1R vs W1R (secondary) | ensemble | -0.0328 ± 0.0072 | -0.0683 ± 0.0112 | -0.0382 ± 0.0142 | fine-tuning better |

## Convergence of the frozen runs (16-epoch cap, patience 3)

```
group        run  epochs_run  selected_epoch  early_stop_fired  converged  stage2_present
   F1  r5_F1_s42           5               2              True       True           False
   F1  r5_F1_s43           8               5              True       True           False
   F1  r5_F1_s44           5               2              True       True           False
  F1R r5_F1R_s42           5               2              True       True           False
  F1R r5_F1R_s43           4               1              True       True           False
  F1R r5_F1R_s44           4               1              True       True           False
```

## Length-cue gap (diagnostic)

```
group  gap_mean   gap_sd  ens_gap
   W1  0.084720 0.007974 0.084720
   F1  0.077211 0.004753 0.077211
  F1R  0.005919 0.001597 0.005919
  W1R  0.009008 0.003231 0.009008
   B0  0.154767 0.012257 0.154767
```
