# Aggregate (A predictions; baseline `W1R`; 1000 paired patient-level resamples)

TPR@5% = challenge score.  `mean ± sd` over seeds; ensemble = mean of probabilities with a 95% bootstrap CI; Δ = difference vs the baseline ± paired-bootstrap SE.

## S7 — CODE-15, duration < 7.5 s (no source or length cue) -- PRIMARY (n = 40867, positives = 1259)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.3895 ± 0.0205 | 0.7970 ± 0.0038 | 0.4098 [0.3729, 0.4420] | 0.8113 [0.7937, 0.8274] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3426 ± 0.0047 | 0.7693 ± 0.0014 | 0.3415 [0.3086, 0.3777] | 0.7751 [0.7573, 0.7924] | -0.0469 ± 0.0105 | -0.0277 ± 0.0050 | -0.0683 ± 0.0112 | -0.0362 ± 0.0053 |

## S10 — CODE-15, duration >= 9.9 s (closest format to the hidden cohorts) (n = 26435, positives = 77)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.3550 ± 0.0198 | 0.7595 ± 0.0196 | 0.4026 [0.2625, 0.5385] | 0.7733 [0.7032, 0.8382] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3247 ± 0.0130 | 0.7324 ± 0.0035 | 0.3247 [0.2121, 0.4521] | 0.7351 [0.6593, 0.8036] | -0.0303 ± 0.0478 | -0.0271 ± 0.0147 | -0.0779 ± 0.0498 | -0.0382 ± 0.0142 |

## S10+ — CODE-15 >= 9.9 s negatives + all >= 9.9 s positives (secondary) (n = 26598, positives = 240)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4472 ± 0.0064 | 0.8270 ± 0.0157 | 0.4667 [0.4097, 0.5385] | 0.8410 [0.8113, 0.8707] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.4139 ± 0.0173 | 0.8020 ± 0.0064 | 0.4208 [0.3651, 0.4877] | 0.8082 [0.7776, 0.8417] | -0.0333 ± 0.0211 | -0.0250 ± 0.0079 | -0.0458 ± 0.0239 | -0.0328 ± 0.0072 |

## A — full held-out (source and length cues available) (n = 73300, positives = 1662)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4250 ± 0.0153 | 0.8315 ± 0.0028 | 0.4374 [0.4072, 0.4658] | 0.8451 [0.8327, 0.8568] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3590 ± 0.0068 | 0.8036 ± 0.0037 | 0.3592 [0.3310, 0.3880] | 0.8100 [0.7973, 0.8228] | -0.0660 ± 0.0087 | -0.0279 ± 0.0035 | -0.0782 ± 0.0099 | -0.0351 ± 0.0035 |

## B — CODE-15 only (source cue removed; length cue still available) (n = 68575, positives = 1336)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4286 ± 0.0168 | 0.8305 ± 0.0035 | 0.4386 [0.4054, 0.4743] | 0.8441 [0.8304, 0.8573] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3588 ± 0.0053 | 0.8020 ± 0.0068 | 0.3600 [0.3277, 0.3949] | 0.8073 [0.7919, 0.8220] | -0.0699 ± 0.0101 | -0.0286 ± 0.0042 | -0.0786 ± 0.0113 | -0.0368 ± 0.0044 |

## Length-cue gap (CODE-15 negatives: mean prob short − long; ~0 = no length cue)

| config | gap (mean ± sd over seeds) | ensemble gap |
|---|---|---|
| W1R | 0.0090 ± 0.0032 | 0.0090 |
| F1R | 0.0059 ± 0.0016 | 0.0059 |

## Round-3 decision rule (mechanical; seed means): primary = S10+ AUROC, secondary = S7 TPR@5%

```
group  S10+_auroc_gain_gt_se  S7_tpr_not_lower  S7_tpr_gain_gt_se  S10+_auroc_not_lower  gap_shrinks  primary  secondary  qualifies  S10+_d_auroc  S7_d_challenge
  F1R                  False             False              False                 False         True    False      False      False     -0.024961       -0.046863
```
