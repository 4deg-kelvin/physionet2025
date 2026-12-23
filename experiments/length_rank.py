#!/usr/bin/env python
"""How far does the recording length show in the scores?  Rank-based checks, saved predictions.

The mean-probability gap of rounds 1-5 (``scoring.length_cue_gap``) depends on the scale of
the predicted probabilities, which the ranking loss and the soft targets change.  This
script measures the same cue by rank, on view A of the held-out set:

``LENGTH_RANK.csv``, ``LENGTH_RANK_runs.csv``
    the length-cue AUROC (``scoring.length_cue_auroc``: short against long CODE-15%
    negatives, 0.5 = not separated) of every configuration of the paper, as seed mean, sd
    and seed ensemble, and of every run; the mean-probability gap beside it.
``DURATION_ONLY.csv``
    AUROC for the Chagas label of the recording duration itself (seconds), per evaluation
    set; the direction of the association is chosen per set.
``HARD_NEG_PROXY.csv``
    the length of the negatives the ranking loss would select.  Training batches were not
    saved, so batches are simulated from held-out negatives: batch size, positive
    oversampling and training prevalence as in the round-3 configs, and the ``round(0.2 k)``
    highest-scoring of the ``k`` negatives selected as in ``chagas.losses``.

    python experiments/length_rank.py          # batch_r5_checks.sh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
for _p in (REPO_ROOT, EXPERIMENTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scoring as S  # noqa: E402
from aggregate import check_aligned, load_run, mean_ensemble  # noqa: E402
from chagas.metrics import compute_auc  # noqa: E402
from configurations import CONFIGURATIONS  # noqa: E402

RESULTS = EXPERIMENTS_DIR / "results"

#: The negatives-per-batch simulation, from experiments/configs/r3/r3_W1R_s42.yaml.
BATCH_SIZE = 16
POSITIVE_OVERSAMPLING = 5.0
TRAIN_PREVALENCE = 0.065
TOP_FRACTION = 0.2
N_BATCHES = 20_000
HARD_NEG_SEED = 11
HARD_NEG_CONFIGS = ("W1p", "W1R", "B0p", "F1", "F1R")


def length_rank(frames: Dict[str, pd.DataFrame]) -> tuple:
    """``(per configuration, per run)`` length-cue AUROC and mean-probability gap."""
    configs: List[Dict[str, object]] = []
    runs: List[Dict[str, object]] = []
    for name, members in CONFIGURATIONS.items():
        aurocs = [S.length_cue_auroc(frames[r]) for r in members]
        gaps = [S.length_cue_gap(frames[r])["gap"] for r in members]
        runs += [{"config": name, "run": r, "length_auroc": a, "gap": g} for r, a, g in zip(members, aurocs, gaps)]
        configs.append({
            "config": name, "n_runs": len(members),
            "length_auroc_mean": float(np.mean(aurocs)),
            "length_auroc_sd": float(np.std(aurocs, ddof=1)) if len(members) > 1 else float("nan"),
            "length_auroc_ens": S.length_cue_auroc(mean_ensemble([frames[r] for r in members])),
            "gap_mean": float(np.mean(gaps)),
        })
    return pd.DataFrame(configs), pd.DataFrame(runs)


def duration_auroc(df: pd.DataFrame) -> pd.DataFrame:
    """AUROC of the duration in seconds for the Chagas label, per evaluation set."""
    rows = []
    for view in S.VIEW_ORDER:
        sub = df[S.view_mask(df, view)]
        auroc = compute_auc(sub["label"].to_numpy(dtype=float), sub["duration_s"].to_numpy(dtype=float))[0]
        rows.append({"view": view, "n": len(sub), "positives": int(sub["label"].sum()),
                     "auroc_longer_positive": auroc, "auroc_best_direction": max(auroc, 1.0 - auroc)})
    return pd.DataFrame(rows)


def hard_negative_shares(scores: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                         n_batches: int = N_BATCHES) -> pd.DataFrame:
    """Share of each length group among simulated batch negatives and among the selected ones.

    ``scores`` and ``groups`` describe the held-out negatives.  A batch holds
    ``k ~ BATCH_SIZE - Binomial(BATCH_SIZE, p)`` negatives, ``p`` the positive share after
    oversampling, drawn without replacement.
    """
    weight = POSITIVE_OVERSAMPLING * TRAIN_PREVALENCE
    p_pos = weight / (weight + 1.0 - TRAIN_PREVALENCE)
    names, codes = np.unique(groups, return_inverse=True)
    in_batch = np.zeros(names.size)
    in_top = np.zeros(names.size)
    for _ in range(n_batches):
        k = BATCH_SIZE - rng.binomial(BATCH_SIZE, p_pos)
        if k < 1:
            continue
        idx = rng.choice(scores.size, size=k, replace=False)
        top = idx[np.argsort(-scores[idx])[: max(1, int(round(TOP_FRACTION * k)))]]
        in_batch += np.bincount(codes[idx], minlength=names.size)
        in_top += np.bincount(codes[top], minlength=names.size)
    return pd.DataFrame({"length_group": names, "share_in_batch": in_batch / in_batch.sum(),
                         "share_selected": in_top / in_top.sum()})


def hard_negatives(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rng = np.random.default_rng(HARD_NEG_SEED)
    out = []
    for name in HARD_NEG_CONFIGS:
        for run in CONFIGURATIONS[name]:
            neg = frames[run][frames[run]["label"] == 0]
            code15 = neg["source"].astype(str).str.startswith("CODE")
            groups = np.where(code15, "CODE-15 " + neg["length_group"].astype(str), neg["source"].astype(str))
            shares = hard_negative_shares(neg["prob_filled"].to_numpy(dtype=float), groups, rng)
            out.append(shares.assign(config=name, run=run))
    return pd.concat(out, ignore_index=True)[["config", "run", "length_group", "share_in_batch", "share_selected"]]


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    durations = S.load_durations()
    names = sorted({r for members in CONFIGURATIONS.values() for r in members})
    frames = {r: load_run(args.results_dir, r, "A", durations) for r in names}
    check_aligned(list(frames.values()))

    configs, runs = length_rank(frames)
    configs.to_csv(args.results_dir / "LENGTH_RANK.csv", index=False)
    runs.to_csv(args.results_dir / "LENGTH_RANK_runs.csv", index=False)
    print(configs.round(4).to_string(index=False))

    duration = duration_auroc(frames[names[0]])
    duration.to_csv(args.results_dir / "DURATION_ONLY.csv", index=False)
    print(duration.round(4).to_string(index=False))

    hard = hard_negatives(frames)
    hard.to_csv(args.results_dir / "HARD_NEG_PROXY.csv", index=False)
    print(hard.groupby(["config", "length_group"])[["share_in_batch", "share_selected"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
