# Aggregate (C predictions; baseline `W1R`; 1000 paired patient-level resamples)

TPR@5% = challenge score.  `mean ± sd` over seeds; ensemble = mean of probabilities with a 95% bootstrap CI; Δ = difference vs the baseline ± paired-bootstrap SE.

## S7 — CODE-15, duration < 7.5 s (no source or length cue) -- PRIMARY (n = 40867, positives = 1259)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.3881 ± 0.0210 | 0.7944 ± 0.0034 | 0.4059 [0.3695, 0.4411] | 0.8090 [0.7918, 0.8256] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3402 ± 0.0017 | 0.7685 ± 0.0018 | 0.3407 [0.3067, 0.3757] | 0.7735 [0.7552, 0.7910] | -0.0479 ± 0.0105 | -0.0259 ± 0.0048 | -0.0651 ± 0.0117 | -0.0355 ± 0.0051 |

## S10 — CODE-15, duration >= 9.9 s (closest format to the hidden cohorts) (n = 26435, positives = 77)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.3506 ± 0.0225 | 0.7460 ± 0.0197 | 0.3896 [0.2615, 0.5257] | 0.7589 [0.6896, 0.8280] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3463 ± 0.0075 | 0.7199 ± 0.0014 | 0.3506 [0.2236, 0.4737] | 0.7222 [0.6463, 0.7946] | -0.0043 ± 0.0450 | -0.0262 ± 0.0147 | -0.0390 ± 0.0502 | -0.0367 ± 0.0137 |

## S10+ — CODE-15 >= 9.9 s negatives + all >= 9.9 s positives (secondary) (n = 26598, positives = 240)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4500 ± 0.0144 | 0.8223 ± 0.0157 | 0.4792 [0.4213, 0.5455] | 0.8374 [0.8066, 0.8677] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.4153 ± 0.0064 | 0.8002 ± 0.0061 | 0.4167 [0.3651, 0.4888] | 0.8062 [0.7750, 0.8394] | -0.0347 ± 0.0211 | -0.0222 ± 0.0077 | -0.0625 ± 0.0252 | -0.0312 ± 0.0068 |

## A — full held-out (source and length cues available) (n = 73300, positives = 1662)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4216 ± 0.0151 | 0.8274 ± 0.0025 | 0.4380 [0.4048, 0.4665] | 0.8417 [0.8289, 0.8537] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3578 ± 0.0050 | 0.7995 ± 0.0042 | 0.3574 [0.3304, 0.3883] | 0.8053 [0.7924, 0.8178] | -0.0638 ± 0.0089 | -0.0280 ± 0.0035 | -0.0806 ± 0.0102 | -0.0364 ± 0.0035 |

## B — CODE-15 only (source cue removed; length cue still available) (n = 68575, positives = 1336)

| config | seeds | TPR@5% | AUROC | ens TPR@5% | ens AUROC | Δ TPR@5% | Δ AUROC | Δ ens TPR@5% | Δ ens AUROC |
|---|---|---|---|---|---|---|---|---|---|
| W1R | 3 | 0.4244 ± 0.0161 | 0.8242 ± 0.0028 | 0.4386 [0.4044, 0.4743] | 0.8381 [0.8239, 0.8521] | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| F1R | 3 | 0.3553 ± 0.0048 | 0.7950 ± 0.0072 | 0.3585 [0.3248, 0.3933] | 0.7994 [0.7831, 0.8148] | -0.0691 ± 0.0106 | -0.0293 ± 0.0043 | -0.0801 ± 0.0116 | -0.0387 ± 0.0045 |

## Length-cue gap (CODE-15 negatives: mean prob short − long; ~0 = no length cue)

| config | gap (mean ± sd over seeds) | ensemble gap |
|---|---|---|
| W1R | 0.0079 ± 0.0028 | 0.0079 |
| F1R | 0.0049 ± 0.0013 | 0.0049 |

## Round-3 decision rule (mechanical; seed means): primary = S10+ AUROC, secondary = S7 TPR@5%

```
group  S10+_auroc_gain_gt_se  S7_tpr_not_lower  S7_tpr_gain_gt_se  S10+_auroc_not_lower  gap_shrinks  primary  secondary  qualifies  S10+_d_auroc  S7_d_challenge
  F1R                  False             False              False                 False         True    False      False      False     -0.022161       -0.047922
```
