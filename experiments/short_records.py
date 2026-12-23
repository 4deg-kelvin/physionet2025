#!/usr/bin/env python
"""Round 5 (PLAN_R5.md): how much do records shorter than the 5 s window matter?

A record shorter than one 5 s window is the one case in which the 5 s-window models still
see zero padding (masked; ``preprocess.short_record_mode: "pad"``).  This script measures,
from saved held-out predictions only (no model is run):

* for the round-3 entry (``entry_final_r3``), the W1 three-seed ensemble and the B0
  three-seed ensemble, on views A, B and S7: TPR@5% and AUROC **as published** and with
  the records shorter than 5 s **removed** from the scoring set, with the paired
  difference (removed minus published) and its bootstrap SE;
* on the < 5 s records themselves: n, positives, mean probability of positives and of
  negatives, and AUROC when both classes have at least ``MIN_CLASS`` records;
* when ``results/entry_final_r3_tile/predictions_A.csv`` exists (``batch_r5_short.sh``:
  the same entry re-scored with ``--short-record-mode tile``), the entry with tiling on
  A, B and S7 and the paired difference tile minus pad.  Without that file the block is
  skipped, so the script runs before the GPU job has finished.

Bootstrap: the same patient-level (cluster) resamples as ``aggregate.py`` /
``eval_report.py`` (``scoring.view_seed``, 1,000 resamples, the split's patient groups).
"Removed" is scored on each resample by giving the < 5 s records weight zero, so the
published and the removed score of a resample come from the same draw of patients and
their difference is paired; the capacity of TPR@5% (``int(0.05 n)``) is recomputed from
the remaining weight, as it would be on the smaller set.

Sensitivity (PLAN_R5.md): the handling is "sensitive" if removing the < 5 s records, or
tiling them, changes view-A or S7 TPR@5% by more than one paired SE.

    python experiments/short_records.py            # writes results/SHORT_RECORDS.{md,csv}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

RESULTS = EXPERIMENTS_DIR / "results"
SHORT_SECONDS = 5.0
VIEWS: Tuple[str, ...] = ("A", "B", "S7")
#: AUROC on the < 5 s subset only when both classes have at least this many records.
MIN_CLASS = 5
#: name -> runs whose probabilities are averaged (one run = the model as saved).
MODELS: Dict[str, Tuple[str, ...]] = {
    "entry": ("entry_final_r3",),
    "W1": ("r3_W1_s42", "r3_W1_s43", "r3_W1_s44"),
    "B0": ("r3_B0_s42", "r3_B0_s43", "r3_B0_s44"),
}
TILE_RUN = "entry_final_r3_tile"


def load_model_frame(results_dir: Path, runs: Sequence[str], durations: pd.DataFrame) -> pd.DataFrame:
    """Saved view-A predictions of ``runs`` (mean of probabilities when more than one)."""
    frames = [load_run(results_dir, r, "A", durations) for r in runs]
    check_aligned(frames)
    return frames[0] if len(frames) == 1 else mean_ensemble(frames)


def paired_scores(
    y: np.ndarray,
    variants: Sequence[Tuple[np.ndarray, np.ndarray]],
    codes: Optional[np.ndarray],
    n_boot: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Point and bootstrap ``(challenge, auroc)`` for ``(prob, keep-mask)`` variants.

    Every variant sees the same resamples (``scoring.bootstrap_weights``); a record outside
    its keep-mask gets weight zero.  Returns ``(point_ch, point_au, boot_ch, boot_au)`` with
    shapes ``(V,)`` and ``(V, n_boot)``.
    """
    ranked = [(S.RankedScores.build(y, p), keep.astype(np.float64)) for p, keep in variants]
    point = [r.metrics(keep[None, :]) for r, keep in ranked]
    point_ch = np.array([float(c[0]) for c, _a in point])
    point_au = np.array([float(a[0]) for _c, a in point])
    boot_ch = np.empty((len(ranked), n_boot))
    boot_au = np.empty((len(ranked), n_boot))
    start = 0
    for w in S.bootstrap_weights(len(y), n_boot, seed, groups=codes):
        stop = start + w.shape[0]
        for i, (r, keep) in enumerate(ranked):
            boot_ch[i, start:stop], boot_au[i, start:stop] = r.metrics(w * keep[None, :])
        start = stop
    return point_ch, point_au, boot_ch, boot_au


def score_views(
    frames: Dict[str, pd.DataFrame],
    *,
    stem_groups: Optional[Dict[str, str]],
    unit: str,
    n_boot: int,
    seed: int,
    tile: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One row per (model, view, variant): published, < 5 s removed, and tiled (entry)."""
    ref = next(iter(frames.values()))
    rows: List[Dict[str, object]] = []
    for view in VIEWS:
        mask = S.view_mask(ref, view)
        sub = ref.loc[mask]
        y = sub["label"].to_numpy(dtype=float)
        keep = ~(sub["duration_s"].to_numpy(dtype=float) < SHORT_SECONDS)
        codes = S.group_codes(sub["stem"].astype(str).tolist(), unit, stem_groups)
        variants: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        for name, f in frames.items():
            p = f.loc[mask, "prob_filled"].to_numpy(dtype=float)
            variants.append((name, "published", p, np.ones_like(keep)))
            variants.append((name, "lt5_removed", p, keep))
        if tile is not None:
            p = tile.loc[mask, "prob_filled"].to_numpy(dtype=float)
            variants.append(("entry", "tile", p, np.ones_like(keep)))
        pch, pau, bch, bau = paired_scores(
            y, [(p, k) for _n, _v, p, k in variants], codes, n_boot, S.view_seed(view, seed))
        published = {n: i for i, (n, v, _p, _k) in enumerate(variants) if v == "published"}
        for i, (name, variant, _p, k) in enumerate(variants):
            base = published[name]
            row: Dict[str, object] = {
                "model": name, "view": view, "variant": variant,
                "n": int(k.sum()), "positives": int(y[k.astype(bool)].sum()),
                "challenge": pch[i], "auroc": pau[i],
            }
            row["challenge_lo"], row["challenge_hi"], row["challenge_se"] = S.ci(bch[i])
            row["auroc_lo"], row["auroc_hi"], row["auroc_se"] = S.ci(bau[i])
            if variant != "published":
                row["d_challenge"] = pch[i] - pch[base]
                row["d_auroc"] = pau[i] - pau[base]
                _lo, _hi, row["d_challenge_se"] = S.ci(bch[i] - bch[base])
                _lo, _hi, row["d_auroc_se"] = S.ci(bau[i] - bau[base])
                if view in ("A", "S7"):
                    row["sensitive"] = bool(abs(row["d_challenge"]) > row["d_challenge_se"])
            rows.append(row)
    return pd.DataFrame(rows)


def short_subset(frames: Dict[str, pd.DataFrame], *, n_boot: int, seed: int,
                 unit: str, stem_groups: Optional[Dict[str, str]]) -> pd.DataFrame:
    """The < 5 s records themselves: counts, mean probabilities by class, AUROC."""
    rows = []
    for name, f in frames.items():
        sub = f[f["duration_s"].to_numpy(dtype=float) < SHORT_SECONDS]
        y = sub["label"].to_numpy(dtype=float)
        p = sub["prob_filled"].to_numpy(dtype=float)
        n_pos, n_neg = int(y.sum()), int((y == 0).sum())
        row: Dict[str, object] = {
            "model": name, "n": len(sub), "positives": n_pos,
            "positives_code15": int(((y == 1) & S._is_code15(sub)).sum()),
            "duration_min_s": float(sub["duration_s"].min()),
            "duration_median_s": float(sub["duration_s"].median()),
            "mean_prob_pos": float(p[y == 1].mean()) if n_pos else float("nan"),
            "mean_prob_neg": float(p[y == 0].mean()) if n_neg else float("nan"),
            "mean_prob_all_neg_A": float(f.loc[f["label"] == 0, "prob_filled"].mean()),
        }
        if n_pos >= MIN_CLASS and n_neg >= MIN_CLASS:
            row["auroc"] = float(compute_auc(y, p)[0])
            codes = S.group_codes(sub["stem"].astype(str).tolist(), unit, stem_groups)
            _ch, au = S.bootstrap_metrics(y, [p], n_boot, S.view_seed("lt5", seed), groups=codes)
            row["auroc_lo"], row["auroc_hi"], row["auroc_se"] = S.ci(au[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _f(x: object, fmt: str = ".4f") -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, fmt)


def to_markdown(views: pd.DataFrame, subset: pd.DataFrame, n_boot: int, unit: str, has_tile: bool) -> str:
    lines = ["# Records shorter than the 5 s window (round 5, PLAN_R5.md)", "",
             f"Saved held-out predictions (view A file); {n_boot} paired {unit}-level resamples, the "
             "same as the round-3 tables.  `lt5_removed` scores the same model without the records "
             "shorter than 5 s; `tile` is the entry re-scored with those records tiled to 5 s "
             "(`predict_batched.py --short-record-mode tile`).  Δ = variant minus published ± paired SE; "
             "*sensitive* = |Δ TPR@5%| > 1 SE on A or S7.", ""]
    if not has_tile:
        lines += ["Tiled predictions not available yet (`results/entry_final_r3_tile/predictions_A.csv`); "
                  "the tile rows are missing.", ""]
    lines += ["## The < 5 s records", "",
              "| model | n | positives (CODE-15%) | median s | mean p, positives | mean p, negatives | "
              "mean p, all negatives (A) | AUROC [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for _, r in subset.iterrows():
        auroc = (f"{r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]"
                 if "auroc" in r and pd.notna(r.get("auroc")) else f"n/a (< {MIN_CLASS} per class)")
        lines.append(f"| {r['model']} | {int(r['n'])} | {int(r['positives'])} ({int(r['positives_code15'])}) | "
                     f"{r['duration_median_s']:.2f} | {_f(r['mean_prob_pos'])} | {_f(r['mean_prob_neg'])} | "
                     f"{_f(r['mean_prob_all_neg_A'])} | {auroc} |")
    if len(subset) and int(subset["positives_code15"].max()) == 0:
        lines += ["", "No CODE-15% record shorter than 5 s is positive: every positive of the subset is "
                  "SaMi-Trop, so the subset AUROC separates sources as much as labels, and in views B "
                  "and S7 removing the subset removes negatives only."]
    for view in VIEWS:
        sub = views[views["view"] == view]
        first = sub[sub["variant"] == "published"].iloc[0]
        lines += ["", f"## {view} — {S.VIEW_DESCRIPTIONS.get(view, '')} (n = {int(first['n'])}, "
                  f"positives = {int(first['positives'])})", "",
                  "| model | variant | n | TPR@5% [95% CI] | AUROC [95% CI] | Δ TPR@5% | Δ AUROC | sensitive |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            d_ch = "" if pd.isna(r.get("d_challenge")) else f"{r['d_challenge']:+.4f} ± {r['d_challenge_se']:.4f}"
            d_au = "" if pd.isna(r.get("d_auroc")) else f"{r['d_auroc']:+.4f} ± {r['d_auroc_se']:.4f}"
            sens = r.get("sensitive")
            sens = "" if sens is None or (isinstance(sens, float) and np.isnan(sens)) else ("yes" if sens else "no")
            lines.append(f"| {r['model']} | {r['variant']} | {int(r['n'])} | "
                         f"{r['challenge']:.4f} [{r['challenge_lo']:.4f}, {r['challenge_hi']:.4f}] | "
                         f"{r['auroc']:.4f} [{r['auroc_lo']:.4f}, {r['auroc_hi']:.4f}] | {d_ch} | {d_au} | {sens} |")
    return "\n".join(lines) + "\n"


def run(results_dir: Path = RESULTS, *, n_boot: int = S.DEFAULT_N_BOOT, seed: int = S.DEFAULT_SEED,
        unit: str = S.DEFAULT_BOOTSTRAP_UNIT, split_path: Optional[str] = None,
        durations_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    durations = S.load_durations(durations_path)
    frames = {name: load_model_frame(results_dir, runs, durations) for name, runs in MODELS.items()}
    tile_path = results_dir / TILE_RUN / "predictions_A.csv"
    tile = load_run(results_dir, TILE_RUN, "A", durations) if tile_path.is_file() else None
    check_aligned(list(frames.values()) + ([tile] if tile is not None else []))
    stem_groups = S.load_groups(split_path) if unit == "patient" else None
    views = score_views(frames, stem_groups=stem_groups, unit=unit, n_boot=n_boot, seed=seed, tile=tile)
    subset_frames = dict(frames)
    if tile is not None:
        subset_frames["entry (tile)"] = tile
    subset = short_subset(subset_frames, n_boot=n_boot, seed=seed, unit=unit, stem_groups=stem_groups)
    return views, subset, to_markdown(views, subset, n_boot, unit, tile is not None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--n-boot", type=int, default=S.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=S.DEFAULT_SEED)
    ap.add_argument("--bootstrap-unit", default=S.DEFAULT_BOOTSTRAP_UNIT, choices=S.BOOTSTRAP_UNITS)
    ap.add_argument("--split", default=str(S.DEFAULT_SPLIT))
    ap.add_argument("--durations", default=str(S.DEFAULT_DURATIONS))
    ap.add_argument("--out", default=str(RESULTS / "SHORT_RECORDS"),
                    help="output prefix: <out>.md, <out>.csv, <out>_subset.csv")
    args = ap.parse_args(argv)
    views, subset, md = run(Path(args.results_dir), n_boot=args.n_boot, seed=args.seed,
                            unit=args.bootstrap_unit, split_path=args.split, durations_path=args.durations)
    print(md)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md)
    views.to_csv(out.with_suffix(".csv"), index=False)
    subset.to_csv(out.parent / f"{out.name}_subset.csv", index=False)
    print(f"wrote {out.with_suffix('.md')}, {out.with_suffix('.csv')} and {out.name}_subset.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
