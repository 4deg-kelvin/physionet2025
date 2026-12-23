#!/usr/bin/env python
"""Seed variation beside patient sampling, and the entry's scores by sex (saved predictions).

The paired SE of ``aggregate.py`` resamples held-out patients and leaves the trained models
fixed.  For the comparisons the paper's conclusions rest on, this script adds the variation
between training seeds:

    SE_two = sqrt(SE_paired^2 + sd_a^2 / n_a + sd_b^2 / n_b),

with ``sd`` the standard deviation of the score over the ``n`` seeds of each configuration.

``TWO_LEVEL.csv``     seed-mean difference, paired SE, seed SDs and two-level SE per comparison
``SEED_PAIRS.csv``    differences between two seeds of one configuration in paired SEs: how often
                      a one-SE margin separates models that differ only in the seed
``SEX_STRATA.csv``    the post-Challenge entry within S7, S10+ and S10 by sex, with 95% intervals

The bootstrap is ``scoring.bootstrap_metrics`` with ``aggregate.py``'s seeds and patient
groups, so the paired SEs equal those of the aggregate tables.  CPU only:

    sbatch experiments/batch_r5_checks.sh
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
for _p in (REPO_ROOT, EXPERIMENTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scoring as S  # noqa: E402
from aggregate import check_aligned, load_run  # noqa: E402
from chagas.metrics import challenge_score, compute_auc  # noqa: E402
from configurations import CONFIGURATIONS  # noqa: E402

RESULTS = EXPERIMENTS_DIR / "results"
CODE15_EXAMS = REPO_ROOT / "code15_exams.csv"

VIEWS = ("S7", "S10", "S10+")
METRICS = ("challenge", "auroc")
#: (a, b): the difference is a minus b.
COMPARISONS = (("W1p", "F1"), ("W1R", "F1R"), ("W1p", "B0p"), ("W1R", "W1p"), ("MWR", "W1R"), ("W1", "B0"))
#: Configurations whose seeds are compared pairwise: every one with at least three seeds that
#: the paper trains (the five-seed groups contain the three-seed ones, so each pair counts once).
SEED_PAIR_CONFIGS = ("B0", "M1", "W1", "MW", "B0p", "W1px5", "W1Rx5", "W1S", "MWR", "F1", "F1R")
SEED_PAIR_SCORES = (("S7", "challenge"), ("S10+", "auroc"), ("S10", "auroc"))


def two_level_se(se_paired: float, seeds_a: Sequence[float], seeds_b: Sequence[float]) -> float:
    """SE of a difference of seed means: patient sampling plus seed variation (module docstring)."""
    var = sum(np.var(s, ddof=1) / len(s) for s in (seeds_a, seeds_b))
    return float(np.sqrt(se_paired ** 2 + var))


class Scores:
    """Point scores and bootstrap draws of every run within one view."""

    def __init__(self, view: str, frames: Mapping[str, pd.DataFrame], n_boot: int) -> None:
        self.runs = list(frames)
        ref = frames[self.runs[0]]
        mask = S.view_mask(ref, view)
        y = ref.loc[mask, "label"].to_numpy(dtype=float)
        probs = [frames[r].loc[mask, "prob_filled"].to_numpy(dtype=float) for r in self.runs]
        codes = S.group_codes(ref.loc[mask, "stem"].tolist())
        draws = S.bootstrap_metrics(y, probs, n_boot, S.view_seed(view), groups=codes)
        self.draws = dict(zip(METRICS, draws))
        self.points = {"challenge": np.array([challenge_score(y, p) for p in probs]),
                       "auroc": np.array([compute_auc(y, p)[0] for p in probs])}

    def of(self, runs: Sequence[str], metric: str) -> Tuple[np.ndarray, np.ndarray]:
        """``(points, draws)`` of ``runs``: shapes ``(n,)`` and ``(n, n_boot)``."""
        idx = [self.runs.index(r) for r in runs]
        return self.points[metric][idx], self.draws[metric][idx]


def comparisons(scores: Mapping[str, Scores]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (a, b), view, metric in itertools.product(COMPARISONS, VIEWS, METRICS):
        pa, da = scores[view].of(CONFIGURATIONS[a], metric)
        pb, db = scores[view].of(CONFIGURATIONS[b], metric)
        se = float((da.mean(axis=0) - db.mean(axis=0)).std(ddof=1))
        d = float(pa.mean() - pb.mean())
        rows.append({
            "a": a, "b": b, "view": view, "metric": metric, "mean_a": pa.mean(), "mean_b": pb.mean(), "d": d,
            "se_paired": se, "sd_a": pa.std(ddof=1), "sd_b": pb.std(ddof=1), "se_two_level": two_level_se(se, pa, pb),
            # seeds are not paired across configurations, so every a-seed meets every b-seed
            "seed_pairs_same_sign": int((np.sign(pa[:, None] - pb[None, :]) == np.sign(d)).sum()),
            "seed_pairs": pa.size * pb.size,
        })
    return pd.DataFrame(rows)


def seed_pairs(scores: Mapping[str, Scores]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for config, (view, metric) in itertools.product(SEED_PAIR_CONFIGS, SEED_PAIR_SCORES):
        runs = CONFIGURATIONS[config]
        points, draws = scores[view].of(runs, metric)
        for i, j in itertools.combinations(range(len(runs)), 2):
            d, se = float(points[i] - points[j]), float((draws[i] - draws[j]).std(ddof=1))
            rows.append({"config": config, "view": view, "metric": metric, "run_a": runs[i], "run_b": runs[j],
                         "d": d, "se_paired": se, "ratio": abs(d) / se})
    return pd.DataFrame(rows)


def record_sex(df: pd.DataFrame, split_csv: Path) -> np.ndarray:
    """``"F"`` / ``"M"`` per CODE-15% or SaMi-Trop record: exam table, or the header's ``# Sex:`` line."""
    exams = pd.read_csv(CODE15_EXAMS, usecols=["exam_id", "is_male"], dtype={"exam_id": str})
    sex = dict(zip(exams["exam_id"], np.where(exams["is_male"].astype(bool), "M", "F")))
    split = pd.read_csv(split_csv, usecols=["stem", "path"], dtype=str).set_index("stem")["path"]
    for stem in df.loc[~df["source"].astype(str).str.startswith("CODE"), "stem"]:
        sex[stem] = re.search(r"^# Sex: *([FM])", Path(split[stem] + ".hea").read_text(), re.M).group(1)
    return df["stem"].map(sex).to_numpy()


def sex_strata(entry: pd.DataFrame, n_boot: int, split_csv: Path = S.DEFAULT_SPLIT) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for view in VIEWS:
        sub = entry[S.view_mask(entry, view)]
        sex = record_sex(sub, split_csv)
        for value in ("F", "M"):
            d = sub[sex == value]
            y, p = d["label"].to_numpy(dtype=float), d["prob_filled"].to_numpy(dtype=float)
            ch, au = S.bootstrap_metrics(y, [p], n_boot, S.view_seed(view), groups=S.group_codes(d["stem"].tolist()))
            (ch_lo, ch_hi, _), (au_lo, au_hi, _) = S.ci(ch[0]), S.ci(au[0])
            rows.append({"view": view, "sex": value, "n": len(d), "positives": int(y.sum()),
                         "challenge": challenge_score(y, p), "challenge_lo": ch_lo, "challenge_hi": ch_hi,
                         "auroc": compute_auc(y, p)[0], "auroc_lo": au_lo, "auroc_hi": au_hi})
    return pd.DataFrame(rows)


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--n-boot", type=int, default=S.DEFAULT_N_BOOT)
    args = ap.parse_args(argv)

    needed = {c for pair in COMPARISONS for c in pair} | set(SEED_PAIR_CONFIGS)
    runs = sorted({r for c in needed for r in CONFIGURATIONS[c]})
    durations = S.load_durations()
    frames = {r: load_run(args.results_dir, r, "A", durations) for r in runs}
    check_aligned(list(frames.values()))
    scores = {view: Scores(view, frames, args.n_boot) for view in VIEWS}

    table = comparisons(scores)
    table.to_csv(args.results_dir / "TWO_LEVEL.csv", index=False)
    print(table.round(4).to_string(index=False))

    pairs = seed_pairs(scores)
    pairs.to_csv(args.results_dir / "SEED_PAIRS.csv", index=False)
    print(pairs.assign(over_one_se=pairs["ratio"] > 1).groupby(["view", "metric"])
          .agg(pairs=("ratio", "size"), over_one_se=("over_one_se", "sum"), median=("ratio", "median"), max=("ratio", "max"))
          .round(2).to_string())

    sex = sex_strata(load_run(args.results_dir, CONFIGURATIONS["entry"][0], "A", durations), args.n_boot)
    sex.to_csv(args.results_dir / "SEX_STRATA.csv", index=False)
    print(sex.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
