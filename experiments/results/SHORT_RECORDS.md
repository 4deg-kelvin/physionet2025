# Records shorter than the 5 s window (round 5, PLAN_R5.md)

Saved held-out predictions (view A file); 1000 paired patient-level resamples, the same as the round-3 tables.  `lt5_removed` scores the same model without the records shorter than 5 s; `tile` is the entry re-scored with those records tiled to 5 s (`predict_batched.py --short-record-mode tile`).  Δ = variant minus published ± paired SE; *sensitive* = |Δ TPR@5%| > 1 SE on A or S7.

## The < 5 s records

| model | n | positives (CODE-15%) | median s | mean p, positives | mean p, negatives | mean p, all negatives (A) | AUROC [95% CI] |
|---|---|---|---|---|---|---|---|
| entry | 283 | 8 (0) | 4.37 | 0.6370 | 0.5825 | 0.5890 | 0.929 [0.827, 0.989] |
| W1 | 283 | 8 (0) | 4.37 | 0.7050 | 0.4477 | 0.5275 | 0.965 [0.925, 0.992] |
| B0 | 283 | 8 (0) | 4.37 | 0.7783 | 0.4526 | 0.5255 | 0.955 [0.900, 0.995] |
| entry (tile) | 283 | 8 (0) | 4.37 | 0.6258 | 0.5832 | 0.5890 | 0.888 [0.708, 0.988] |

No CODE-15% record shorter than 5 s is positive: every positive of the subset is SaMi-Trop, so the subset AUROC separates sources as much as labels, and in views B and S7 removing the subset removes negatives only.

## A — full held-out (source and length cues available) (n = 73300, positives = 1662)

| model | variant | n | TPR@5% [95% CI] | AUROC [95% CI] | Δ TPR@5% | Δ AUROC | sensitive |
|---|---|---|---|---|---|---|---|
| entry | published | 73300 | 0.4543 [0.4236, 0.4819] | 0.8447 [0.8320, 0.8562] |  |  |  |
| entry | lt5_removed | 73017 | 0.4547 [0.4237, 0.4831] | 0.8444 [0.8314, 0.8556] | +0.0004 ± 0.0010 | -0.0003 ± 0.0004 | no |
| W1 | published | 73300 | 0.4260 [0.3965, 0.4527] | 0.8406 [0.8276, 0.8521] |  |  |  |
| W1 | lt5_removed | 73017 | 0.4262 [0.3966, 0.4537] | 0.8402 [0.8271, 0.8517] | +0.0002 ± 0.0011 | -0.0004 ± 0.0002 | no |
| B0 | published | 73300 | 0.4356 [0.4053, 0.4631] | 0.8415 [0.8282, 0.8537] |  |  |  |
| B0 | lt5_removed | 73017 | 0.4353 [0.4044, 0.4631] | 0.8411 [0.8278, 0.8533] | -0.0003 ± 0.0010 | -0.0004 ± 0.0003 | no |
| entry | tile | 73300 | 0.4543 [0.4236, 0.4819] | 0.8445 [0.8319, 0.8560] | +0.0000 ± 0.0001 | -0.0002 ± 0.0001 | no |

## B — CODE-15 only (source cue removed; length cue still available) (n = 68575, positives = 1336)

| model | variant | n | TPR@5% [95% CI] | AUROC [95% CI] | Δ TPR@5% | Δ AUROC | sensitive |
|---|---|---|---|---|---|---|---|
| entry | published | 68575 | 0.4521 [0.4199, 0.4873] | 0.8391 [0.8250, 0.8528] |  |  |  |
| entry | lt5_removed | 68300 | 0.4521 [0.4192, 0.4864] | 0.8387 [0.8245, 0.8525] | +0.0000 ± 0.0008 | -0.0004 ± 0.0000 |  |
| W1 | published | 68575 | 0.4289 [0.3960, 0.4629] | 0.8361 [0.8212, 0.8491] |  |  |  |
| W1 | lt5_removed | 68300 | 0.4281 [0.3960, 0.4622] | 0.8357 [0.8208, 0.8487] | -0.0007 ± 0.0010 | -0.0004 ± 0.0000 |  |
| B0 | published | 68575 | 0.4386 [0.4065, 0.4734] | 0.8427 [0.8293, 0.8567] |  |  |  |
| B0 | lt5_removed | 68300 | 0.4379 [0.4056, 0.4728] | 0.8423 [0.8289, 0.8564] | -0.0007 ± 0.0008 | -0.0004 ± 0.0000 |  |
| entry | tile | 68575 | 0.4521 [0.4199, 0.4873] | 0.8390 [0.8249, 0.8528] | +0.0000 ± 0.0000 | -0.0001 ± 0.0000 |  |

## S7 — CODE-15, duration < 7.5 s (no source or length cue) -- PRIMARY (n = 40867, positives = 1259)

| model | variant | n | TPR@5% [95% CI] | AUROC [95% CI] | Δ TPR@5% | Δ AUROC | sensitive |
|---|---|---|---|---|---|---|---|
| entry | published | 40867 | 0.4162 [0.3815, 0.4492] | 0.8080 [0.7905, 0.8251] |  |  |  |
| entry | lt5_removed | 40592 | 0.4162 [0.3812, 0.4480] | 0.8070 [0.7894, 0.8242] | +0.0000 ± 0.0012 | -0.0009 ± 0.0001 | no |
| W1 | published | 40867 | 0.3884 [0.3538, 0.4230] | 0.8017 [0.7839, 0.8189] |  |  |  |
| W1 | lt5_removed | 40592 | 0.3876 [0.3528, 0.4214] | 0.8006 [0.7828, 0.8179] | -0.0008 ± 0.0011 | -0.0010 ± 0.0001 | no |
| B0 | published | 40867 | 0.3948 [0.3595, 0.4261] | 0.8020 [0.7850, 0.8188] |  |  |  |
| B0 | lt5_removed | 40592 | 0.3932 [0.3588, 0.4251] | 0.8010 [0.7839, 0.8179] | -0.0016 ± 0.0013 | -0.0010 ± 0.0001 | yes |
| entry | tile | 40867 | 0.4162 [0.3814, 0.4492] | 0.8078 [0.7903, 0.8250] | +0.0000 ± 0.0004 | -0.0001 ± 0.0000 | no |
