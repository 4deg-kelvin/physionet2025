"""The trained configurations of the paper: name -> runs under ``experiments/results``.

One list shared by the analysis scripts that score saved predictions
(``length_rank.py``, ``two_level.py``, ``length_association.py``).  A ``p`` suffix marks
the round-3 re-trained models (``B0p`` is the paper's B0', ``W1p`` its W1').  The round-2
configuration with both interventions is the fully fine-tuned model (``alpha1.00``): the
``predictions_A.csv`` of an ``r2_MW_*`` run directory belongs to the interpolation weight
selected on validation and is not the paper's MW.
"""

from __future__ import annotations

from typing import Dict, Tuple

SEEDS: Tuple[int, ...] = (42, 43, 44)
FIVE_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)


def _seeds(pattern: str, seeds: Tuple[int, ...] = SEEDS) -> Tuple[str, ...]:
    return tuple(pattern.format(s) for s in seeds)


CONFIGURATIONS: Dict[str, Tuple[str, ...]] = {
    # round 1: the ablation ladder (single runs), its end point B0 and the uncapped run
    "step0": ("row0_baseline",),
    "step1": ("row1_defect_fixes",),
    "step2": ("row2_soft_labels",),
    "step3": ("row3_augmentation",),
    "step4": ("row4_film",),
    "step5": ("row5_two_stage_ft",),
    "step5b": ("row5b_no_demographics",),
    "step5c": ("row5c_bandpass45",),
    "B0": ("finalA_negcap", "lrsweep_lr2e5_s43", "lrsweep_lr2e5_s44"),
    "uncapped": ("final_full_seed42", "final_full_seed43"),
    # round 2
    "M1": _seeds("r2_M1_s{}"),
    "W1": _seeds("r2_W1_s{}"),
    "MW": _seeds("r2_MW_s{}/alpha1.00"),
    "MW_a0.50": _seeds("r2_MW_s{}/alpha0.50"),
    "MW_a0.00": _seeds("r2_MW_s{}/alpha0.00"),
    # round 3, fixed validation protocol
    "B0p": _seeds("r3_B0_s{}"),
    "W1p": _seeds("r3_W1_s{}"),
    "W1px5": _seeds("r3_W1_s{}", FIVE_SEEDS),
    "W1R": _seeds("r3_W1R_s{}"),
    "W1S": _seeds("r3_W1S_s{}"),
    "W1ptta": _seeds("r3_W1_s{}:tta"),
    # round 4
    "W1Rx5": _seeds("r3_W1R_s{}", FIVE_SEEDS),
    "MWR": _seeds("r4_MWR_s{}"),
    "W1RS": _seeds("r4_W1RS_s{}"),
    # round 5, frozen encoder
    "F1": _seeds("r5_F1_s{}"),
    "F1R": _seeds("r5_F1R_s{}"),
    # the post-Challenge entry: three W1R members, saved as their averaged predictions
    "entry": ("entry_final_r3",),
}
