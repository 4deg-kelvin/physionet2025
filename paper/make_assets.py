#!/usr/bin/env python
"""Generate every figure, table and in-text number of the manuscript from saved results.

Nothing in ``main.tex`` is typed by hand: numbers come from ``numbers.tex`` (``\\newcommand``
macros), tables from ``tables/*.tex`` and figures from ``figures/*.pdf``, all written here
from the CSVs and manifests under ``experiments/results``.  No model is run.

    python paper/make_assets.py            # then: bash paper/build.sh

Inputs (all produced by committed scripts; see experiments/REPRODUCE.md):
  experiments/data/record_durations.csv      build_durations.py
  <split.csv>                                fixbranch_test/build_split.py
  experiments/results/RESCORED_*.csv         rescore_all.py   (round 1, re-scored)
  experiments/results/R2_TABLE_{A,C}.csv     aggregate.py     (round 2; R3_, R4_, R5_TABLE_* likewise)
  experiments/results/LENGTH_RANK*.csv, DURATION_ONLY.csv, HARD_NEG_PROXY.csv   length_rank.py
  experiments/results/TWO_LEVEL.csv, SEED_PAIRS.csv, SEX_STRATA.csv             two_level.py
  experiments/results/LENGTH_ASSOCIATION*.csv                                   length_association.py
  experiments/results/R5_CONVERGENCE.csv     r5_verdict.py
  experiments/results/SHORT_RECORDS*.csv     short_records.py
  experiments/results/<run>/...              per-run predictions, summaries, manifests
  experiments/results/entry_final_r3/layer_weights.csv   softmaxed layer-aggregation weights
  experiments/results/entry_final_r3/predictions_A.csv   entry predictions (patients in its top 5%)
  experiments/results/EXTERNAL_SCORES.csv    the organisers' hidden-cohort scores
  code15_exams.csv, ptbxl_database.csv, SaMi-Trop *.hea  sex by source (sex_macros)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

PAPER = Path(__file__).resolve().parent
WT = PAPER.parent
RES = WT / "experiments" / "results"
sys.path.insert(0, str(WT / "experiments"))
sys.path.insert(0, str(WT))
import scoring  # noqa: E402  (experiments/scoring.py)
from configurations import CONFIGURATIONS  # noqa: E402  (experiments/configurations.py)

DEFAULT_SPLIT = "/juice2/scr2/kelvinkn/other_work/edwards/fixbranch_test/split/split.csv"
# Sex of each record, by source: the CODE-15% exam table (column is_male), the PTB-XL metadata
# table used by the fixed protocol (data.ptbxl_database_csv in experiments/configs/r3/*.yaml;
# sex 0 = male, 1 = female) and the "# Sex:" line of each SaMi-Trop header.
CODE15_EXAMS = WT / "code15_exams.csv"
PTBXL_DATABASE = Path("/juice2/scr2/kelvinkn/other_work/edwards/physionet2025/training_data/"
                      "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ptbxl_database.csv")
# IOP asks for a Helvetica-like sans serif; take the first one installed (fc-list), else DejaVu Sans.
SANS_CANDIDATES = ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans")

# -- palette: the validated reference palette, first three categorical slots only (the set
# that passes the colour-vision-deficiency checks for all pairs); marker shape is always a
# second encoding so no figure depends on colour alone (IOP figure guidance).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_DARK, BLUE_LIGHT = "#1c5cab", "#86b6ef"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

B0_RUNS = ["finalA_negcap", "lrsweep_lr2e5_s43", "lrsweep_lr2e5_s44"]
SEEDS = (42, 43, 44)
R2_RUNS: Dict[str, List[str]] = {
    "B0": B0_RUNS,
    "M1": [f"r2_M1_s{s}" for s in SEEDS],
    "W1": [f"r2_W1_s{s}" for s in SEEDS],
    "MW_a1.00": [f"r2_MW_s{s}/alpha1.00" for s in SEEDS],
    "MW_a0.50": [f"r2_MW_s{s}/alpha0.50" for s in SEEDS],
    "MW_a0.00": [f"r2_MW_s{s}/alpha0.00" for s in SEEDS],
}
R2_LABEL = {
    "B0": "Baseline (B0)",
    "M1": "+ matched negatives (M1)",
    "W1": "+ 5 s windows (W1)",
    "MW_a1.00": "+ both, fine-tuned ($\\alpha=1$)",
    "MW_a0.50": "+ both, $\\alpha=0.5$",
    "MW_a0.00": "+ both, frozen ($\\alpha=0$)",
}
R2_TEX = {
    "B0": "Baseline (B0)",
    "M1": "+ matched negatives (M1)",
    "W1": "+ 5 s windows (W1)",
    "MW_a1.00": "+ both, fine-tuned ($\\alpha=1$)",
    "MW_a0.50": "+ both, $\\alpha=0.5$",
    "MW_a0.00": "+ both, frozen ($\\alpha=0$)",
}
LADDER = [  # (group in RESCORED_aggregate, runs, figure label, table label)
    ("row0_baseline", ["row0_baseline"], "0  Original entry (frozen encoder)", "0\\quad Original entry (frozen encoder)"),
    ("row1_defect_fixes", ["row1_defect_fixes"], "1  + pipeline fixes, validation split", "1\\quad + pipeline fixes, validation split"),
    ("row2_soft_labels", ["row2_soft_labels"], "2  + soft labels, class weighting", "2\\quad + soft labels, class weighting"),
    ("row3_augmentation", ["row3_augmentation"], "3  + augmentation", "3\\quad + augmentation"),
    ("row4_film", ["row4_film"], "4  + FiLM demographics", "4\\quad + FiLM demographics"),
    ("row5_two_stage_ft", ["row5_two_stage_ft"], "5  + two-stage fine-tuning", "5\\quad + two-stage fine-tuning"),
    ("row5b_no_demographics", ["row5b_no_demographics"], "5b  demographics removed", "5b\\quad demographics removed"),
    ("row5c_bandpass45", ["row5c_bandpass45"], "5c  0.5-45 Hz band-pass", "5c\\quad 0.5--45 Hz band-pass"),
    ("B0 shipped (lr 2e-5)", B0_RUNS, "B0  5c, negatives capped in training (3 seeds)", "B0\\quad 5c, negatives capped in training (3 seeds)"),
    ("full-data final", ["final_full_seed42", "final_full_seed43"], "All negatives, no cap (2 seeds)", "\\phantom{B0}\\quad all negatives, no cap (2 seeds)"),
]
LR_GROUPS = [("2e-5", "B0 shipped (lr 2e-5)", B0_RUNS, "$2\\times10^{-5}$"),
             ("5e-6", "lr 5e-6", [f"lrsweep_lr5e6_s{s}" for s in SEEDS], "$5\\times10^{-6}$"),
             ("1e-6", "lr 1e-6", [f"lrsweep_lr1e6_s{s}" for s in SEEDS], "$1\\times10^{-6}$")]


def sans_font() -> tuple:
    """(family, pdf.fonttype): the first installed Helvetica-like family.  An OpenType font with
    CFF outlines (e.g. Nimbus Sans) cannot be embedded as Type 42 by matplotlib's PDF backend
    without producing an invalid font dictionary, so it is embedded as Type 3 instead."""
    from matplotlib import font_manager
    files = {f.name: f.fname for f in font_manager.fontManager.ttflist}
    family = next((name for name in SANS_CANDIDATES if name in files), "DejaVu Sans")
    return family, 42 if files.get(family, ".ttf").lower().endswith(".ttf") else 3


def style() -> None:
    family, fonttype = sans_font()
    plt.rcParams.update({
        "font.family": family, "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
        "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": fonttype, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.titlelocation": "left", "axes.titlepad": 6,
    })


# ---------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------
R3_SEEDS = (42, 43, 44)
R3_RUNS: Dict[str, List[str]] = {
    "B0": [f"r3_B0_s{s}" for s in R3_SEEDS],
    "W1": [f"r3_W1_s{s}" for s in R3_SEEDS],
    "W1x5": [f"r3_W1_s{s}" for s in (42, 43, 44, 45, 46)],
    "W1R": [f"r3_W1R_s{s}" for s in R3_SEEDS],
    "W1S": [f"r3_W1S_s{s}" for s in R3_SEEDS],
    "W1tta": [f"r3_W1_s{s}:tta" for s in R3_SEEDS],
}
# Round 3 re-trained the baseline and the windows configuration under the fixed validation
# protocol; they are different models from the round-2 runs, so they carry a prime (B0', W1').
R3_LABEL = {
    "B0": "Re-trained baseline (B0\u2032)",
    "W1": "+ 5 s windows (W1\u2032)",
    "W1x5": "W1\u2032, 5 seeds",
    "W1R": "W1\u2032 + ranking loss (W1R)",
    "W1S": "W1\u2032 without PTB-XL (W1S)",
    "W1tta": "W1\u2032, overlapping windows",
}
R3_TEX = {
    "B0": "Re-trained baseline (B0$'$)",
    "W1": "+ 5 s windows (W1$'$)",
    "W1x5": "\\quad W1$'$ with 5 seeds",
    "W1R": "W1$'$ + ranking loss (W1R)",
    "W1S": "W1$'$ without PTB-XL (W1S)",
    "W1tta": "\\quad W1$'$, windows every 2.5 s",
}
# Configuration names of experiments/configurations.py (rows of LENGTH_RANK.csv) for the groups of
# the ladder, round-2 and round-3 tables.
CUE_KEY = {
    "row0_baseline": "step0", "row1_defect_fixes": "step1", "row2_soft_labels": "step2", "row3_augmentation": "step3",
    "row4_film": "step4", "row5_two_stage_ft": "step5", "row5b_no_demographics": "step5b", "row5c_bandpass45": "step5c",
    "B0 shipped (lr 2e-5)": "B0", "full-data final": "uncapped",
}
R2_CUE_KEY = {"B0": "B0", "M1": "M1", "W1": "W1", "MW_a1.00": "MW", "MW_a0.50": "MW_a0.50", "MW_a0.00": "MW_a0.00"}
R3_CUE_KEY = {"B0": "B0p", "W1": "W1p", "W1x5": "W1px5", "W1R": "W1R", "W1S": "W1S", "W1tta": "W1ptta"}


def load_predictions(run: str, durations: pd.DataFrame, which: str = "A") -> pd.DataFrame:
    """Predictions of one run on Test A (or C); ``<run>:tta`` reads the overlapping-window pass."""
    run, _, suffix = run.partition(":")
    name = f"predictions_{which}_tta.csv" if suffix == "tta" else f"predictions_{which}.csv"
    return scoring.attach_durations(pd.read_csv(RES / run / name, dtype={"stem": str}), durations)


def gap_of(runs: Sequence[str], durations: pd.DataFrame) -> Dict[str, float]:
    rows = [scoring.length_cue_gap(load_predictions(r, durations)) for r in runs]
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("neg_mean_short", "neg_mean_long", "gap")}
    out["gap_sd"] = float(np.std([r["gap"] for r in rows], ddof=1)) if len(rows) > 1 else float("nan")
    return out


def run_views(run: str, rescored: pd.DataFrame) -> pd.DataFrame:
    """Per-view scores of one run on Test A: new-format summary.csv, else the re-scored table."""
    run, _, suffix = run.partition(":")
    path = RES / run / ("report_tta_summary.csv" if suffix == "tta" else "summary.csv")
    if path.is_file():
        s = pd.read_csv(path)
        if "S7" in set(s["view"]):
            return s.set_index("view")
    r = rescored[(rescored["run"] == run) & (rescored["predictions"] == "A")]
    if r.empty:
        raise FileNotFoundError(f"no within-length scores for run {run}")
    return r.set_index("view")


def stage2_history(run: str) -> pd.DataFrame:
    m = json.load(open(RES / run / "model" / "chagas_manifest.json"))["training"][0]
    h = [x for x in m["history"] if x["stage"] == 2]
    # the last stage-2 record is the re-validation of the restored best checkpoint
    return pd.DataFrame(h[:-1]).assign(k=lambda d: np.arange(1, len(d) + 1)), m["best_by_stage"]


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_shortcut(split: pd.DataFrame, cue_runs: pd.DataFrame, out: Path) -> None:
    """(a) Chagas prevalence by record length; (b) length-cue AUROC by configuration (LENGTH_RANK_runs.csv)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.1, 2.9), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.88})
    c15 = split[split["source"].astype(str).str.startswith("CODE")]
    g = c15.groupby("length_group")["label"].agg(["size", "sum"])
    names = [("short", "< 7.5 s\n(7.34 s)"), ("mid", "7.5-9.9 s"), ("long", "\u2265 9.9 s\n(10.24 s)")]
    ys = np.arange(len(names))[::-1]
    prev = [100.0 * g.loc[k, "sum"] / g.loc[k, "size"] for k, _ in names]
    ax1.barh(ys, prev, height=0.42, color=BLUE, zorder=3)
    for y, p, (k, _) in zip(ys, prev, names):
        ax1.text(p + 0.08, y, f"{p:.2f}%\n{int(g.loc[k, 'sum']):,} of\n{int(g.loc[k, 'size']):,}", va="center", ha="left", fontsize=8, color=INK, linespacing=1.25)
    ax1.set_yticks(ys, [n for _, n in names])
    ax1.set_xlim(0, max(prev) * 1.5)
    ax1.set_xlabel("Chagas-positive records (%)")
    ax1.set_title("(a) Prevalence by record length")
    ax1.grid(axis="y", visible=False)
    ax1.tick_params(axis="y", length=0)

    rounds = [[("step0", "Original entry (step 0)"), ("B0", "Baseline (B0)")],
              [("M1", "B0 + matched negatives (M1)"), ("W1", "B0 + 5 s windows (W1)"), ("MW", "B0 + both (MW)")],
              [("B0p", "Re-trained baseline (B0\u2032)"), ("W1p", "B0\u2032 + 5 s windows (W1\u2032)"), ("W1R", "W1\u2032 + ranking loss (W1R)")],
              [("MWR", "W1R + matched neg. (MWR)"), ("F1", "W1\u2032, frozen encoder (F1)")]]
    ticks, labels, y = [], [], 0.0
    for block in rounds:
        for key, label in block:
            values = cue_runs.loc[cue_runs["config"] == key, "length_auroc"].to_numpy()
            if len(values) > 1:
                ax2.scatter(values, [y] * len(values), s=13, color=MUTED, marker="o", zorder=2, linewidth=0)
            ax2.scatter(values.mean(), y, s=42, color=BLUE, marker="o", zorder=3, edgecolor="white", linewidth=1.1)
            ax2.text(1.03, y, f"{values.mean():.2f}", va="center", ha="left", fontsize=8, color=INK2, transform=ax2.get_yaxis_transform())
            ticks.append(y); labels.append(label)
            y -= 1.0
        y -= 0.35  # a little air between the rounds
    ax2.axvline(0.5, color=MUTED, lw=0.9, zorder=1)
    ax2.set_yticks(ticks, labels)
    ax2.set_xlim(0.46, 0.94)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax2.set_ylim(ticks[-1] - 0.6, 0.6)
    ax2.set_xlabel("Length-cue AUROC")
    ax2.set_title("(b) Short against long negatives")
    ax2.grid(axis="y", visible=False)
    ax2.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markeredgecolor="none", markersize=4, label="single seed"),
               Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=7, label="mean of seeds")]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(out)
    plt.close(fig)


def fig_inflation(agg: pd.DataFrame, rescored: pd.DataFrame, dur_only_b: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ys = np.arange(len(LADDER))[::-1]
    series = [("B", "o", BLUE, "Pooled CODE-15% (length cue available)"),
              ("S7", "s", ORANGE, "Short records (S7, < 7.5 s)"),
              ("S10", "^", AQUA, "Long records (S10, \u2265 9.9 s; 95% CI)")]
    for y, (group, runs, _, _) in zip(ys, LADDER):
        a = agg[agg["group"] == group].set_index("view")
        per = pd.concat([rescored[(rescored["run"] == r) & (rescored["predictions"] == "A")] for r in runs])
        lo = per[per["view"] == "S10"]["auroc_lo"].mean()
        hi = per[per["view"] == "S10"]["auroc_hi"].mean()
        ax.plot([lo, hi], [y, y], color=AQUA, lw=1.1, zorder=2, alpha=0.75, solid_capstyle="round")
        for view, marker, color, _ in series:
            ax.scatter(a.loc[view, "auroc_mean"], y, s=40, marker=marker, color=color, zorder=3, edgecolor="white", linewidth=1.1)
    ax.axvline(dur_only_b, color=MUTED, lw=0.9, zorder=1)
    ax.text(dur_only_b + 0.003, len(LADDER) - 0.42, "record length alone", fontsize=8, color=INK2, va="center", ha="left")
    ax.set_yticks(ys, [lab for _, _, lab, _ in LADDER])
    ax.set_ylim(-0.6, len(LADDER) - 0.05)
    ax.set_xlabel("AUROC on held-out CODE-15% records")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor="white", markersize=7, label=lab) for _, m, c, lab in series]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.3, -0.14), ncol=2, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(out)
    plt.close(fig)


def fig_stage2(out: Path) -> Dict[str, float]:
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    styles = {"2e-5": (BLUE, "o"), "5e-6": (ORANGE, "s"), "1e-6": (AQUA, "^")}
    best_epoch: Dict[str, float] = {}
    for key, _, runs, _ in LR_GROUPS:
        color, marker = styles[key]
        hs, bests, auc_peaks = [], [], []
        for r in runs:
            h, best = stage2_history(r)
            hs.append(h)
            # the checkpoint kept is the one with the best monitored validation TPR@5% (val_challenge);
            # the figure plots validation AUROC, whose own peak is recorded separately
            bests.append(best["stage2"]["epoch"] + 1)
            auc_peaks.append(int(h["val_auroc"].to_numpy().argmax()) + 1)
            ax.plot(h["k"], h["val_auroc"], color=color, lw=0.8, alpha=0.45, zorder=2)
        best_epoch[key] = float(np.mean(bests))
        best_epoch["auc:" + key] = float(np.mean(auc_peaks))
        best_epoch["maxsel:" + key] = float(max(bests))
        best_epoch["maxauc:" + key] = float(max(auc_peaks))
        n_common = min(len(h) for h in hs)
        mean = np.mean([h["val_auroc"].to_numpy()[:n_common] for h in hs], axis=0)
        mantissa, exponent = key.split("e-")
        label = "learning rate $" + mantissa + r"\times10^{-" + exponent + "}$"
        ax.plot(np.arange(1, n_common + 1), mean, color=color, lw=1.8, marker=marker, markersize=5.5, markeredgecolor="white", markeredgewidth=1.0, zorder=3,
                label=label)
    ax.set_xlabel("Stage-2 epoch (about 1,400 optimiser steps each)")
    ax.set_ylabel("Validation AUROC")
    ax.set_xticks(range(1, 12))
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)
    return best_epoch


def fig_round2(r2: pd.DataFrame, rescored: pd.DataFrame, out: Path) -> None:
    panels = [("S7", "challenge", "(a) TPR@5%\nshort records (S7)"), ("S7", "auroc", "(b) AUROC\nshort records (S7)"), ("S10+", "auroc", "(c) AUROC, mixed-\nsource 10 s (S10+)")]
    keys = list(R2_RUNS)
    ys = np.arange(len(keys))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.7), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (view, metric, title) in zip(axes, panels):
        base = r2[(r2["group"] == "B0") & (r2["view"] == view)].iloc[0]
        ax.axvline(base[f"{metric}_mean"], color=AXIS, lw=0.9, zorder=1)
        for y, key in zip(ys, keys):
            row = r2[(r2["group"] == key) & (r2["view"] == view)].iloc[0]
            seeds = [run_views(r, rescored).loc[view, metric] for r in R2_RUNS[key]]
            ax.scatter(seeds, [y + 0.17] * len(seeds), s=16, color=MUTED, marker="o", zorder=2, linewidth=0)
            ax.scatter(row[f"{metric}_mean"], y + 0.17, s=40, color=BLUE, marker="o", zorder=3, edgecolor="white", linewidth=1.1)
            ax.plot([row[f"ens_{metric}_lo"], row[f"ens_{metric}_hi"]], [y - 0.17, y - 0.17], color=INK2, lw=1.0, zorder=2, solid_capstyle="round")
            ax.scatter(row[f"ens_{metric}"], y - 0.17, s=38, facecolor="white", edgecolor=INK, marker="D", zorder=3, linewidth=1.1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(keys) - 0.4)
    axes[0].set_yticks(ys, [R2_LABEL[k] for k in keys])
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markersize=4, label="single seed"),
               Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=7, label="mean of 3 seeds"),
               Line2D([], [], marker="D", color=INK2, lw=1.0, markerfacecolor="white", markeredgecolor=INK, markersize=6, label="3-seed ensemble, 95% CI")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.6, -0.1), ncol=3, handletextpad=0.3, columnspacing=1.6)
    fig.savefig(out)
    plt.close(fig)


LAYER_CSV = RES / "entry_final_r3" / "layer_weights.csv"


def layer_table() -> pd.DataFrame:
    """Softmaxed layer-aggregation weights, one row per checkpoint, columns = layers 1..12."""
    d = pd.read_csv(LAYER_CSV)
    d["ckpt"] = d["run"] + ":" + d["member"].astype(str)
    w = d.pivot_table(index="ckpt", columns="layer", values="weight")
    meta = d.groupby("ckpt")[["run", "member", "two_stage", "window_seconds"]].first()
    return w.join(meta)


def fig_layers(out: Path) -> None:
    """Learned softmax weights over the 12 ECG-FM layers: frozen encoder, round-3 B0, entry."""
    t = layer_table()
    layers = list(range(1, 13))
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.axhline(1 / 12, color=MUTED, lw=0.7, zorder=1)
    ax.text(12.35, 1 / 12, "uniform", fontsize=8, color=INK2, va="center", ha="left")
    frozen = t.loc["row0_baseline:0", layers].to_numpy(dtype=float)
    ax.plot(layers, frozen, color=ORANGE, lw=1.6, marker="s", markersize=5, markeredgecolor="white", markeredgewidth=1.0, zorder=3,
            label="Step 0: frozen encoder, 10 s input")
    b0 = t[t["run"].str.startswith("r3_B0_")][layers].to_numpy(dtype=float)
    ax.plot(layers, b0.mean(0), color=BLUE, lw=1.6, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.0, zorder=3,
            label="Re-trained baseline B0\u2032: fine-tuned, 10 s (mean of 3 seeds)")
    entry = t[t["run"] == "entry_final_r3"][layers].to_numpy(dtype=float)
    for row in entry:
        ax.plot(layers, row, color=AQUA, lw=0.8, alpha=0.7, zorder=2)
    ax.plot(layers, entry.mean(0), color=AQUA, lw=0, marker="^", markersize=5.5, markeredgecolor="white", markeredgewidth=1.0, zorder=4)
    ax.plot([], [], color=AQUA, lw=0.8, marker="^", markersize=5.5, markeredgecolor="white", markeredgewidth=1.0,
            label="Entry: fine-tuned, 5 s windows (3 members; markers = mean)")
    ax.set_xticks(layers)
    ax.set_xlim(0.6, 12.4)
    ax.set_xlabel("Transformer layer of ECG-FM")
    ax.set_ylabel("Softmax weight")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.savefig(out)
    plt.close(fig)


def layer_macros() -> List[str]:
    """In-text numbers for the layer-weight paragraph (empty if the CSV has not been written)."""
    if not LAYER_CSV.is_file():
        return []
    t = layer_table()
    layers = list(range(1, 13))
    fz = t.loc["row0_baseline:0", layers].astype(float)
    e0 = t.loc["entry_final_r3:0", layers].astype(float)
    entry = t[t["run"] == "entry_final_r3"][layers].astype(float)
    ft = t[t["two_stage"].astype(str) == "True"][layers].astype(float)
    return [
        macro("layerFrozenMax", f"{fz.max():.3f}"), macro("layerFrozenMaxIdx", f"{int(fz.idxmax())}"),
        macro("layerFrozenMin", f"{fz[12]:.3f}"), macro("layerFrozenRatio", f"{fz.max() / fz[12]:.1f}"),
        macro("layerEntryMax", f"{e0.max():.3f}"), macro("layerEntryMaxIdx", f"{int(e0.idxmax())}"),
        macro("layerEntryMin", f"{e0.min():.3f}"),
        macro("layerEntryRange", f"{float((entry.max() - entry.min()).max()):.3f}"),
        macro("layerFtN", f"{len(ft)}"),
        macro("layerFtMaxLo", f"{ft.max(axis=1).min():.3f}"), macro("layerFtMaxHi", f"{ft.max(axis=1).max():.3f}"),
        macro("layerFtMinLo", f"{ft.min(axis=1).min():.3f}"), macro("layerFtMinHi", f"{ft.min(axis=1).max():.3f}"),
        macro("layerFtArgminTwelve", f"{int((ft.idxmin(axis=1) == 12).sum())}"),
        macro("layerFtArgmaxSixSeven", f"{int(ft.idxmax(axis=1).isin([6, 7]).sum())}"),
    ]


# ---------------------------------------------------------------------------
# tables and numbers
# ---------------------------------------------------------------------------
def f3(x: float) -> str:
    return f"{x:.3f}"


def pm(d: float, se: float) -> str:
    return f"${d:+.3f} \\pm {se:.3f}$"


def tab_data(split: pd.DataFrame, out: Path) -> None:
    rows = []
    src_names = [("CODE", "CODE-15\\%"), ("SaMi", "SaMi-Trop"), ("PTB", "PTB-XL")]
    grp_names = [("short", "$<7.5$ s"), ("mid", "7.5--9.9 s"), ("long", "$\\geq 9.9$ s")]
    for sk, sn in src_names:
        s = split[split["source"].astype(str).str.startswith(sk)]
        first = True
        for gk, gn in grp_names:
            g = s[s["length_group"] == gk]
            if g.empty:
                continue
            cells = []
            for sp in ("train", "test"):
                h = g[g["split"] == sp]
                cells += [f"{len(h):,}", f"{int(h['label'].sum()):,}"]
            prev = 100.0 * g["label"].mean()
            rows.append(f"{sn if first else ''} & {gn} & {' & '.join(cells)} & {prev:.2f} \\\\")
            first = False
        rows.append("\\hline")
    body = "\n".join(rows)
    out.write_text(
        "\\begin{tabular}{l l r r r r r}\n\\hline\n"
        " & & \\multicolumn{2}{c}{Training split} & \\multicolumn{2}{c}{Held-out split} & Prevalence \\\\\n"
        "Source & Record length & Records & Positive & Records & Positive & (\\%) \\\\\n\\hline\n" + body + "\n\\end{tabular}\n")


def tab_ladder(agg: pd.DataFrame, cue: Dict[str, float], out: Path) -> None:
    rows = []
    for group, runs, _, tex in LADDER:
        a = agg[agg["group"] == group].set_index("view")
        rows.append(f"{tex} & {f3(a.loc['A','challenge_mean'])} & {f3(a.loc['A','auroc_mean'])} & {f3(a.loc['B','auroc_mean'])} & "
                    f"{f3(a.loc['S7','challenge_mean'])} & {f3(a.loc['S7','auroc_mean'])} & {f3(a.loc['S10','auroc_mean'])} & {cue[CUE_KEY[group]]:.2f} \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c}\n\\hline\n"
        " & \\multicolumn{2}{c}{Pooled (A)} & Pooled (B) & \\multicolumn{2}{c}{Short records (S7, $<$ 7.5 s)} & Long records (S10, $\\geq$ 9.9 s) & Length-cue \\\\\n"
        "Configuration & TPR@5\\% & AUROC & AUROC & TPR@5\\% & AUROC & AUROC & AUROC \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def tab_lr(agg: pd.DataFrame, best_epoch: Dict[str, float], out: Path) -> None:
    rows = []
    for key, group, _, tex in LR_GROUPS:
        a = agg[agg["group"] == group].set_index("view")
        rows.append(f"{tex} & ${a.loc['A','challenge_mean']:.3f} \\pm {a.loc['A','challenge_sd']:.3f}$ & {f3(a.loc['A','auroc_mean'])} & "
                    f"${a.loc['S7','challenge_mean']:.3f} \\pm {a.loc['S7','challenge_sd']:.3f}$ & {f3(a.loc['S7','auroc_mean'])} & {f3(a.loc['S7','ens_challenge'])} & {best_epoch[key]:.1f} \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c}\n\\hline\n"
        "Stage-2 & \\multicolumn{2}{c}{Pooled (A)} & \\multicolumn{3}{c}{Short records (S7, $<$ 7.5 s)} & Selected stage-2 \\\\\n"
        "learning rate & TPR@5\\% & AUROC & TPR@5\\% & AUROC & Ensemble TPR@5\\% & epoch \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def tab_round2(r2: pd.DataFrame, gaps: Dict[str, Dict[str, float]], cue: Dict[str, float], out: Path) -> None:
    rows = []
    for key, label in R2_TEX.items():
        v = r2[r2["group"] == key].set_index("view")
        s7, sp, a = v.loc["S7"], v.loc["S10+"], v.loc["A"]
        if key == "B0":
            d1, d2, d3 = "--", "--", "--"
        else:
            d1, d2, d3 = pm(s7["d_challenge"], s7["d_challenge_se"]), pm(s7["d_auroc"], s7["d_auroc_se"]), pm(sp["d_auroc"], sp["d_auroc_se"])
        rows.append(f"{label} & {f3(a['challenge_mean'])} & {f3(s7['challenge_mean'])} & {d1} & {f3(s7['auroc_mean'])} & {d2} & {f3(sp['auroc_mean'])} & {d3} & ${gaps[key]['gap']:+.2f}$ & {cue[R2_CUE_KEY[key]]:.2f} \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c c}\n\\hline\n"
        " & Pooled & \\multicolumn{4}{c}{Short records (S7, $<$ 7.5 s)} & \\multicolumn{2}{c}{Mixed-source 10 s set (S10+)} & \\multicolumn{2}{c}{Length cue} \\\\\n"
        "Configuration & TPR@5\\% & TPR@5\\% & $\\Delta$ & AUROC & $\\Delta$ & AUROC & $\\Delta$ & gap & AUROC \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def fig_round3(r3: pd.DataFrame, rescored: pd.DataFrame, out: Path) -> None:
    """Round 3, same layout as figure 5: seeds, seed mean, ensemble with CI; vertical line = B0 mean."""
    panels = [("S7", "challenge", "(a) TPR@5%\nshort records (S7)"), ("S7", "auroc", "(b) AUROC\nshort records (S7)"), ("S10+", "auroc", "(c) AUROC, mixed-\nsource 10 s (S10+)")]
    keys = list(R3_RUNS)
    ys = np.arange(len(keys))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.7), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (view, metric, title) in zip(axes, panels):
        base = r3[(r3["group"] == "B0") & (r3["view"] == view)].iloc[0]
        ax.axvline(base[f"{metric}_mean"], color=AXIS, lw=0.9, zorder=1)
        for y, key in zip(ys, keys):
            row = r3[(r3["group"] == key) & (r3["view"] == view)].iloc[0]
            seeds = [run_views(r, rescored).loc[view, metric] for r in R3_RUNS[key]]
            ax.scatter(seeds, [y + 0.17] * len(seeds), s=16, color=MUTED, marker="o", zorder=2, linewidth=0)
            ax.scatter(row[f"{metric}_mean"], y + 0.17, s=40, color=BLUE, marker="o", zorder=3, edgecolor="white", linewidth=1.1)
            ax.plot([row[f"ens_{metric}_lo"], row[f"ens_{metric}_hi"]], [y - 0.17, y - 0.17], color=INK2, lw=1.0, zorder=2, solid_capstyle="round")
            ax.scatter(row[f"ens_{metric}"], y - 0.17, s=38, facecolor="white", edgecolor=INK, marker="D", zorder=3, linewidth=1.1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(keys) - 0.4)
    axes[0].set_yticks(ys, [R3_LABEL[k] for k in keys])
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor=MUTED, markersize=4, label="single seed"),
               Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=7, label="mean of seeds"),
               Line2D([], [], marker="D", color=INK2, lw=1.0, markerfacecolor="white", markeredgecolor=INK, markersize=6, label="seed ensemble, 95% CI")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.6, -0.1), ncol=3, handletextpad=0.3, columnspacing=1.6)
    fig.savefig(out)
    plt.close(fig)


def source_gap(runs: Sequence[str], durations: pd.DataFrame) -> float:
    """Source-cue diagnostic (PLAN_R3 section 5): mean probability of SaMi-Trop positives minus that of
    CODE-15 positives on Test A, averaged over runs.  A model that scores positives by their source
    rather than their ECG widens it."""
    vals = []
    for run in runs:
        pred = load_predictions(run, durations)
        pos = pred[pred["label"] == 1]
        src = pos["source"].astype(str).str.upper()
        vals.append(float(pos.loc[src.str.startswith("SAMI"), "prob"].mean() - pos.loc[src.str.startswith("CODE"), "prob"].mean()))
    return float(np.mean(vals))


def tab_round3(r3: pd.DataFrame, cue: Dict[str, float], out: Path) -> None:
    """Main-text round-3 table: the two decision metrics, S10 and the length cue."""
    rows = []
    for key, label in R3_TEX.items():
        v = r3[r3["group"] == key].set_index("view")
        s7, sp, s10 = v.loc["S7"], v.loc["S10+"], v.loc["S10"]
        d7, dp, d10 = ("--", "--", "--") if key == "B0" else (
            pm(s7["d_challenge"], s7["d_challenge_se"]), pm(sp["d_auroc"], sp["d_auroc_se"]), pm(s10["d_auroc"], s10["d_auroc_se"]))
        rows.append(f"{label} & {f3(s7['challenge_mean'])} & {d7} & {f3(sp['auroc_mean'])} & {dp} & {f3(sp['ens_auroc'])} & {f3(s10['auroc_mean'])} & {d10} & {cue[R3_CUE_KEY[key]]:.2f} \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c}\n\\hline\n"
        " & \\multicolumn{2}{c}{Short records (S7)} & \\multicolumn{3}{c}{Mixed-source 10 s set (S10+), AUROC} & \\multicolumn{2}{c}{CODE-15\\% 10 s (S10), AUROC} & Length-cue \\\\\n"
        "Configuration & TPR@5\\% & $\\Delta$ & mean & $\\Delta$ & ensemble & mean & $\\Delta$ & AUROC \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def tab_round3_full(r3: pd.DataFrame, gaps: Dict[str, Dict[str, float]], sgaps: Dict[str, float], cue: Dict[str, float], out: Path) -> None:
    """Supplementary round-3 table: every column, the mean-probability gaps included."""
    rows = []
    for key, label in R3_TEX.items():
        v = r3[r3["group"] == key].set_index("view")
        s7, sp, s10, a = v.loc["S7"], v.loc["S10+"], v.loc["S10"], v.loc["A"]
        d1, d2, d3, d4 = ("--",) * 4 if key == "B0" else (
            pm(s7["d_challenge"], s7["d_challenge_se"]), pm(s7["d_auroc"], s7["d_auroc_se"]),
            pm(sp["d_auroc"], sp["d_auroc_se"]), pm(s10["d_auroc"], s10["d_auroc_se"]))
        rows.append(f"{label} & {f3(a['challenge_mean'])} & {f3(s7['challenge_mean'])} & {d1} & {f3(s7['auroc_mean'])} & {d2} & {f3(sp['auroc_mean'])} & {d3} & {f3(sp['ens_auroc'])} & {f3(s10['auroc_mean'])} & {d4} & ${gaps[key]['gap']:+.2f}$ & {cue[R3_CUE_KEY[key]]:.2f} & ${sgaps[key]:+.2f}$ \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c c c c c c}\n\\hline\n"
        " & Pooled & \\multicolumn{4}{c}{Short records (S7)} & \\multicolumn{3}{c}{S10+, AUROC} & \\multicolumn{2}{c}{S10, AUROC} & \\multicolumn{2}{c}{Length cue} & Source \\\\\n"
        "Configuration & TPR@5\\% & TPR@5\\% & $\\Delta$ & AUROC & $\\Delta$ & mean & $\\Delta$ & ensemble & mean & $\\Delta$ & gap & AUROC & gap \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def top5_patient_macros(pred: pd.DataFrame, split: pd.DataFrame) -> List[str]:
    """Patients behind the record-level TPR@5% of the post-Challenge entry (view A and S7).

    TPR@5% counts records, as the Challenge defines it, so a patient with several examinations
    can fill several of the top 5% of slots.  Records are mapped to patients with the split's
    ``group`` column (``c15_<patient>`` from code15_exams.csv, ``ptb_<patient>``, one group per
    SaMi-Trop record), the same groups the held-out split and the bootstrap use.  The top set is
    the first ``int(0.05 * n)`` records after a stable sort by descending probability.  A
    positive patient is one with at least one positive record; it counts as found when one of
    its positive records is in the top set, so the patient-level sensitivity is the
    patient-level analogue of the record-level true positives.
    """
    groups = split.set_index("stem")["group"]
    pred = pred.assign(group=pred["stem"].map(groups))
    assert pred["group"].notna().all(), "entry predictions with no patient group in the split"

    def one(d: pd.DataFrame) -> Dict[str, float]:
        d = d.sort_values("prob", ascending=False, kind="stable")
        top = d.iloc[: int(0.05 * len(d))]
        pos_patients = d.loc[d["label"] == 1, "group"].nunique()
        found = top.loc[top["label"] == 1, "group"].nunique()
        return {"records": len(top), "patients": top["group"].nunique(), "sens": found / pos_patients}

    a = one(pred)
    s7 = one(pred[scoring.view_mask(pred, "S7")])
    return [macro("nTopFiveRecords", f"{a['records']:,}"), macro("nTopFivePatients", f"{a['patients']:,}"),
            macro("patientSensA", f3(a["sens"])), macro("patientSensSseven", f3(s7["sens"]))]


def numbers_r3(r3: pd.DataFrame, gaps: Dict[str, Dict[str, float]], sgaps: Dict[str, float], rule: pd.DataFrame, split: pd.DataFrame,
               durations: pd.DataFrame, out: Path) -> None:
    """Macros for the round-3 text (numbers_r3.tex); empty file when the table does not exist yet."""
    lines = ["% generated by paper/make_assets.py -- do not edit"]

    def macro(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def R(group: str, view: str, col: str) -> float:
        return float(r3[(r3["group"] == group) & (r3["view"] == view)].iloc[0][col])

    names = {"B0": "rThreeBz", "W1": "rThreeWone", "W1x5": "rThreeWfive", "W1R": "rThreeWoneR", "W1S": "rThreeWoneS", "W1tta": "rThreeWoneTta"}
    for key, nm in names.items():
        macro(nm + "A", f3(R(key, "A", "challenge_mean")))
        macro(nm + "Sseven", f3(R(key, "S7", "challenge_mean")))
        macro(nm + "SsevenAuc", f3(R(key, "S7", "auroc_mean")))
        macro(nm + "StenPlusAuc", f3(R(key, "S10+", "auroc_mean")))
        macro(nm + "StenAuc", f3(R(key, "S10", "auroc_mean")))
        macro(nm + "EnsStenAuc", f3(R(key, "S10", "ens_auroc")))
        macro(nm + "EnsSseven", f3(R(key, "S7", "ens_challenge")))
        macro(nm + "EnsStenPlusAuc", f3(R(key, "S10+", "ens_auroc")))
        macro(nm + "Gap", f"${gaps[key]['gap']:+.2f}$")
        macro(nm + "SrcGap", f"${sgaps[key]:+.2f}$")
        if key != "B0":
            macro(nm + "DSseven", f"${R(key, 'S7', 'd_challenge'):+.3f} \\pm {R(key, 'S7', 'd_challenge_se'):.3f}$")
            macro(nm + "DSsevenAuc", f"${R(key, 'S7', 'd_auroc'):+.3f} \\pm {R(key, 'S7', 'd_auroc_se'):.3f}$")
            macro(nm + "DStenPlusAuc", f"${R(key, 'S10+', 'd_auroc'):+.3f} \\pm {R(key, 'S10+', 'd_auroc_se'):.3f}$")
            macro(nm + "DStenAuc", f"${R(key, 'S10', 'd_auroc'):+.3f} \\pm {R(key, 'S10', 'd_auroc_se'):.3f}$")
    if rule is not None and "qualifies" in rule.columns:
        q = [g for g, ok in zip(rule["group"], rule["qualifies"]) if bool(ok)]
        short = {"B0": "B0$'$", "W1": "W1$'$", "W1x5": "W1$'$ with 5 seeds", "W1tta": "overlapping windows"}
        macro("rThreeQualifies", ", ".join(short.get(g, g) for g in q) if q else "none")
    # Validation-set size under the fixed protocol, from the first B0 manifest (identical across seeds).
    import json
    man = json.load(open(RES / R3_RUNS["B0"][0] / "model" / "chagas_manifest.json"))
    val = [r for r in man["data_summary"] if r["split"] == "val"]
    tr = [r for r in man["data_summary"] if r["split"] == "train"]
    macro("rThreeValN", f"{sum(r['n'] for r in val):,}")
    macro("rThreeValPos", f"{sum(r['n'] for r in val if int(r['label']) == 1):,}")
    macro("rThreeTrainN", f"{sum(r['n'] for r in tr):,}")
    macro("rThreeTrainPos", f"{sum(r['n'] for r in tr if int(r['label']) == 1):,}")
    # Validation positives by format: checkpoints are selected within 7.34 s CODE-15 records (S7)
    # because the 10 s format (CODE-15 and SaMi-Trop records of at least 9.9 s) has few positives.
    macro("rThreeValPosSseven", f"{sum(r['n'] for r in val if int(r['label']) == 1 and r['length_group'] == 'short' and str(r['source']).upper().startswith('CODE')):,}")
    macro("rThreeValPosStenCode", f"{sum(r['n'] for r in val if int(r['label']) == 1 and r['length_group'] == 'long' and str(r['source']).upper().startswith('CODE')):,}")
    macro("rThreeValPosSami", f"{sum(r['n'] for r in val if str(r['source']).upper().startswith('SAMI')):,}")
    macro("rThreeValPosSamiLong", f"{sum(r['n'] for r in val if r['length_group'] == 'long' and str(r['source']).upper().startswith('SAMI')):,}")
    n_pos = {sp: sum(r["n"] for r in man["data_summary"] if r["split"] == sp and int(r["label"]) == 1) for sp in ("train", "val")}
    macro("rThreeValPosShare", f"{100 * n_pos['val'] / (n_pos['train'] + n_pos['val']):.1f}")
    macro("rThreeValPosStenPlus", f"{sum(r['n'] for r in val if int(r['label']) == 1 and r['length_group'] == 'long'):,}")
    macro("rThreeValPrev", f"{100 * sum(r['n'] for r in val if int(r['label']) == 1) / sum(r['n'] for r in val):.2f}")
    # Variant-vs-W1 and ensemble-size comparisons (second aggregate call with --baseline W1).
    w1_path = RES / "R3_TABLE_W1_A.csv"
    if w1_path.is_file():
        w1 = pd.read_csv(w1_path)

        def W(group: str, view: str, col: str) -> float:
            return float(w1[(w1["group"] == group) & (w1["view"] == view)].iloc[0][col])

        for key, nm in (("W1R", "rThreeWoneR"), ("W1S", "rThreeWoneS"), ("W1tta", "rThreeWoneTta"), ("W1x5", "rThreeWfive")):
            macro(nm + "VsWoneDSseven", f"${W(key, 'S7', 'd_challenge'):+.3f} \\pm {W(key, 'S7', 'd_challenge_se'):.3f}$")
            macro(nm + "VsWoneDSsevenAuc", f"${W(key, 'S7', 'd_auroc'):+.3f} \\pm {W(key, 'S7', 'd_auroc_se'):.3f}$")
            macro(nm + "VsWoneDStenPlusAuc", f"${W(key, 'S10+', 'd_auroc'):+.3f} \\pm {W(key, 'S10+', 'd_auroc_se'):.3f}$")
            macro(nm + "VsWoneDEnsStenPlusAuc", f"${W(key, 'S10+', 'd_ens_auroc'):+.3f} \\pm {W(key, 'S10+', 'd_ens_auroc_se'):.3f}$")
            macro(nm + "VsWoneDEnsSseven", f"${W(key, 'S7', 'd_ens_challenge'):+.3f} \\pm {W(key, 'S7', 'd_ens_challenge_se'):.3f}$")
        # W1R's margin over W1 on S7 TPR@5% (the second clause of the round-3 rule): four decimals,
        # and in paired-bootstrap SEs
        macro("rThreeWoneRVsWoneDSsevenFour", f"${W('W1R', 'S7', 'd_challenge'):+.4f} \\pm {W('W1R', 'S7', 'd_challenge_se'):.4f}$")
        macro("rThreeWoneRVsWoneNse", f"{W('W1R', 'S7', 'd_challenge') / W('W1R', 'S7', 'd_challenge_se'):.1f}")
    # The entry trained as one train_model.py call (3 members) and its wall time (REPRODUCE section 9).
    entry = RES / "entry_final_r3"
    if (entry / "summary.csv").is_file():
        es = pd.read_csv(entry / "summary.csv").set_index("view")
        macro("entrySseven", f3(es.loc["S7", "challenge"])); macro("entrySsevenAuc", f3(es.loc["S7", "auroc"]))
        macro("entryStenPlusAuc", f3(es.loc["S10+", "auroc"])); macro("entryA", f3(es.loc["A", "challenge"]))
        macro("entryStenAuc", f3(es.loc["S10", "auroc"]))
        # interval from the patient-level re-scoring (summary.csv of the entry is resampled by record)
        rs = pd.read_csv(RES / "RESCORED_runs.csv")
        ten = rs[(rs["run"] == "entry_final_r3") & (rs["predictions"] == "A") & (rs["view"] == "S10")].iloc[0]
        macro("entryStenAucLo", f3(ten["auroc_lo"])); macro("entryStenAucHi", f3(ten["auroc_hi"]))
        # Record-level TPR@5% against patient-level sensitivity (repeated examinations in the top 5%).
        lines.extend(top5_patient_macros(load_predictions("entry_final_r3", durations), split))
        # The entry groups PTB-XL by record (no metadata table in the organisers' folder), so its
        # validation set differs slightly in size from the round-3 runs' (rThreeValN).
        eman = json.load(open(entry / "model" / "chagas_manifest.json"))
        macro("entryValN", f"{sum(r['n'] for r in eman['data_summary'] if r['split'] == 'val'):,}")
        log = (entry.parent.parent / "logs" / "entry_check.out").read_text() if (entry.parent.parent / "logs" / "entry_check.out").is_file() else ""
        m = re.search(r"TRAIN_SECONDS (\d+)", log)
        if m:
            hours = int(m.group(1)) / 3600
            macro("entryTrainHours", f"{hours:.1f}"); macro("entryTfourHours", f"{2.5 * hours:.0f}")
        m = re.search(r"INFER_SECONDS (\d+)", log)
        if m:
            macro("entryInferHours", f"{int(m.group(1)) / 3600:.1f}")
    out.write_text("\n".join(lines) + "\n")


def numbers_filter(agg_a: pd.DataFrame, agg_c: pd.DataFrame, out: Path) -> None:
    """Macros for the cleaner (band-pass) ablation: view-A and view-C Challenge scores of ladder
    steps 0, 1, 1b, 3, 5b, 5c, 5d (experiments/README.md 'Batch 1: cleaner ablation')."""
    lines = ["% generated by paper/make_assets.py -- do not edit"]
    names = {"row1_defect_fixes": "FiltRowOne", "row1b_neurokit": "FiltRowOneB", "row3_augmentation": "FiltRowThree", "row5b_no_demographics": "FiltRowFiveB",
             "row5c_bandpass45": "FiltRowFiveC", "row5d_neurokit": "FiltRowFiveD", "row0_baseline": "FiltRowZero"}
    for group, nm in names.items():
        a = agg_a[(agg_a["group"] == group) & (agg_a["view"] == "A")]
        c = agg_c[(agg_c["group"] == group) & (agg_c["view"] == "A")]
        if a.empty or c.empty:
            continue
        va, vc = float(a.iloc[0]["challenge_mean"]), float(c.iloc[0]["challenge_mean"])
        lines.append(f"\\newcommand{{\\{nm}A}}{{{va:.3f}}}")
        lines.append(f"\\newcommand{{\\{nm}C}}{{{vc:.3f}}}")
        lines.append(f"\\newcommand{{\\{nm}CminusA}}{{${vc - va:+.3f}$}}")
    out.write_text("\n".join(lines) + "\n")


CAPACITY = 0.05  # the Challenge's testing capacity: the top 5% of records
# Hidden test cohorts before any oversampling: (records, prevalence), Reyna et al. 2025 (arXiv:2510.02202), tables 1 and 2.
# The organisers oversampled the negatives of REDS-II (to 13,720 records) and SaMi-Trop 3 (to 53,444), not ELSA-Brasil.
HIDDEN_COHORTS = {"Reds": (560, 0.5000), "Sami": (3854, 0.2850), "Elsa": (13739, 0.0204)}
HIDDEN_PREVALENCE = 0.02  # hidden test cohorts after the organisers' oversampling of negatives (Reyna et al., table 2)


def numbers_external(out: Path) -> None:
    """Organiser-scored results (experiments/results/EXTERNAL_SCORES.csv) as macros, plus the
    differences between the post-Challenge entry and the original entry and the entry's positive
    predictive value at the 5% capacity on each hidden test cohort."""
    ext = pd.read_csv(RES / "EXTERNAL_SCORES.csv", dtype={"submission_id": str})
    lines = ["% generated by paper/make_assets.py from experiments/results/EXTERNAL_SCORES.csv -- do not edit"]
    names = {"validation": "Val", "test-reds-ii": "Reds", "test-samitrop-iii": "Sami", "test-elsa-brasil": "Elsa", "test-mean": "Mean"}
    for entry, prefix in (("original", "extOrig"), ("final_r3", "extNew"), ("hackathon", "extHack")):
        if not (ext["entry"] == entry).any():
            continue
        for cohort, suffix in names.items():
            row = ext[(ext["entry"] == entry) & (ext["cohort"] == cohort)].iloc[0]
            lines.append(f"\\newcommand{{\\{prefix}{suffix}}}{{{row['challenge_score']:.3f}}}")
            if pd.notna(row["auroc"]):
                lines.append(f"\\newcommand{{\\{prefix}{suffix}Auc}}{{{row['auroc']:.3f}}}")
    for cohort, suffix in names.items():
        a = float(ext[(ext["entry"] == "original") & (ext["cohort"] == cohort)].iloc[0]["challenge_score"])
        b = float(ext[(ext["entry"] == "final_r3") & (ext["cohort"] == cohort)].iloc[0]["challenge_score"])
        d = b - a
        lines.append(f"\\newcommand{{\\extDelta{suffix}}}{{${d:+.3f}$}}" if abs(d) >= 5e-4 else f"\\newcommand{{\\extDelta{suffix}}}{{0.000}}")
    # Positive predictive value of the post-Challenge entry at a testing capacity of 5%:
    # PPV = TPR@5% * prevalence / 0.05.  The organisers oversampled negatives so that every hidden
    # test cohort has a prevalence near 2% (2.04-2.06%, Reyna et al., table 2).
    for cohort, suffix in (("test-reds-ii", "Reds"), ("test-samitrop-iii", "Sami"), ("test-elsa-brasil", "Elsa")):
        tpr = float(ext[(ext["entry"] == "final_r3") & (ext["cohort"] == cohort)].iloc[0]["challenge_score"])
        lines.append(f"\\newcommand{{\\ppv{suffix}}}{{{100 * tpr * HIDDEN_PREVALENCE / CAPACITY:.0f}\\%}}")
        # positives in the cohort, positives found (TPR@5% times positives) and the binomial SE of the
        # post-Challenge score that follows from the number of positives alone
        records, prevalence = HIDDEN_COHORTS[suffix]
        positives = round(records * prevalence)
        lines.append(macro("extN" + suffix, f"{records:,}"))
        lines.append(macro("extPos" + suffix, f"{positives:,}"))
        lines.append(macro("extNeg" + suffix, f"{records - positives:,}"))
        lines.append(macro("extSe" + suffix, f"{np.sqrt(tpr * (1 - tpr) / positives):.3f}"))
        for entry, prefix in (("original", "extOrig"), ("final_r3", "extNew"), ("hackathon", "extHack")):
            score = float(ext[(ext["entry"] == entry) & (ext["cohort"] == cohort)].iloc[0]["challenge_score"])
            lines.append(macro(f"{prefix}{suffix}K", f"{round(score * positives):,}"))
    out.write_text("\n".join(lines) + "\n")


def ptb_mean(run: str) -> float:
    """Mean predicted probability of held-out PTB-XL records (all negative): the source cue."""
    d = pd.read_csv(RES / run / "per_source.csv")
    return float(d[d["source"].astype(str).str.startswith("PTB")]["mean_prob"].iloc[0])


def macro(name: str, value: str) -> str:
    assert name.isalpha(), name
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def sex_macros(split: pd.DataFrame) -> List[str]:
    """Percentage of female records per source, over every record of the split (training and
    held-out).  Fails loudly if any record has no recorded sex, since the text says all do."""
    src = split["source"].astype(str)
    code = split[src.str.startswith("CODE")][["stem"]]
    exams = pd.read_csv(CODE15_EXAMS, usecols=["exam_id", "is_male"], dtype={"exam_id": str})
    code = code.merge(exams, left_on="stem", right_on="exam_id", how="left")
    assert code["is_male"].notna().all(), "CODE-15% records without sex"
    female_code = 100.0 * (~code["is_male"].astype(bool)).mean()

    ptb = split[src.str.startswith("PTB")][["stem"]].copy()
    ptb["ecg_id"] = ptb["stem"].str.replace("_hr", "", regex=False).astype(int)
    ptb = ptb.merge(pd.read_csv(PTBXL_DATABASE, usecols=["ecg_id", "sex"]), on="ecg_id", how="left")
    assert ptb["sex"].notna().all(), "PTB-XL records without sex"
    female_ptb = 100.0 * (ptb["sex"] == 1).mean()

    sami = []
    for path in split[src.str.upper().str.startswith("SAMI")]["path"]:
        m = re.search(r"^# Sex: *(\S+)", Path(str(path) + ".hea").read_text(), re.M)
        assert m and m.group(1) in ("Female", "Male"), path
        sami.append(m.group(1) == "Female")
    female_sami = 100.0 * float(np.mean(sami))
    return [macro("sexFemaleCode", f"{female_code:.1f}"), macro("sexFemaleSami", f"{female_sami:.1f}"),
            macro("sexFemalePtb", f"{female_ptb:.1f}")]


def memory_macros() -> List[str]:
    """Peak stage-2 GPU memory with 5 s windows (round-2 smoke log) and with the padded 10 s
    window (the comparison line recorded with it in experiments/README.md, round-2 notes)."""
    out = []
    log = WT / "experiments" / "logs" / "r2_smoke.out"
    m = re.search(r"PEAK ALLOCATED : ([0-9.]+) GiB", log.read_text()) if log.is_file() else None
    if m:
        out.append(macro("memFiveGiB", m.group(1)))
    readme = WT / "experiments" / "README.md"
    m = re.search(r"Stage-2 memory with 5 s windows.*?\(10 s: ([0-9.]+) GiB\)", readme.read_text()) if readme.is_file() else None
    if m:
        out.append(macro("memTenGiB", m.group(1)))
    return out


def numbers(split, dur, agg, r2, r2c, gaps, best_epoch, dur_only, out: Path) -> None:
    c15 = split[split["source"].astype(str).str.startswith("CODE")]
    g = c15.groupby("length_group")["label"].agg(["size", "sum"])
    ps, pl = g.loc["short", "sum"] / g.loc["short", "size"], g.loc["long", "sum"] / g.loc["long", "size"]
    test = split[split["split"] == "test"]
    tc = test[test["source"].astype(str).str.startswith("CODE")]
    A = lambda grp, view, col, t=agg: float(t[(t["group"] == grp) & (t["view"] == view)].iloc[0][col])  # noqa: E731
    R = lambda grp, view, col: A(grp, view, col, r2)  # noqa: E731
    B0g = "B0 shipped (lr 2e-5)"
    runs = pd.read_csv(RES / "RESCORED_runs.csv")
    ladder_single = [runs_[0] for group, runs_, _, _ in LADDER if len(runs_) == 1 and group.startswith("row")]
    s7 = runs[(runs["view"] == "S7") & (runs["predictions"] == "A") & runs["run"].isin(ladder_single)]
    se_s7 = float(s7["challenge_se"].mean())
    demo_d = A("row5b_no_demographics", "S7", "challenge_mean") - A("row5_two_stage_ft", "S7", "challenge_mean")
    m = [
        macro("nAll", f"{len(split):,}"), macro("nTrain", f"{(split['split']=='train').sum():,}"), macro("nTest", f"{len(test):,}"),
        macro("nTestPos", f"{int(test['label'].sum()):,}"), macro("testPrev", f"{100*test['label'].mean():.2f}"),
        # patients on each side of the held-out split: the split's groups (CODE-15% and PTB-XL by
        # patient; SaMi-Trop has one record per patient, so each record is its own group)
        macro("nTestPatients", f"{test['group'].nunique():,}"),
        macro("nTrainPatients", f"{split.loc[split['split'] == 'train', 'group'].nunique():,}"),
        macro("nCodeShort", f"{int(g.loc['short','size']):,}"), macro("nCodeLong", f"{int(g.loc['long','size']):,}"),
        macro("nCodeShortPos", f"{int(g.loc['short','sum']):,}"), macro("nCodeLongPos", f"{int(g.loc['long','sum']):,}"),
        macro("nCodePos", f"{int(c15['label'].sum()):,}"),
        macro("nCodeMid", f"{int(g.loc['mid','size']):,}"), macro("nCodeMidPos", f"{int(g.loc['mid','sum']):,}"),
        macro("nCodeUnderFive", f"{int((c15['duration_s'] < 5.0).sum()):,}"),
        macro("examsPerPatient", f"{len(c15) / c15['group'].nunique():.2f}"),
        macro("prevShort", f"{100*ps:.2f}"), macro("prevLong", f"{100*pl:.2f}"), macro("prevRatio", f"{ps/pl:.1f}"),
        macro("shareCodePosShort", f"{100*g.loc['short','sum']/c15['label'].sum():.1f}"),
        macro("shareAllShort", f"{100*(split['length_group']=='short').mean():.0f}"),
        macro("nSsevenPos", f"{int(tc[tc['length_group']=='short']['label'].sum()):,}"),
        macro("nStenPos", f"{int(tc[tc['length_group']=='long']['label'].sum()):,}"),
        macro("nSseven", f"{int((tc['length_group']=='short').sum()):,}"), macro("nSten", f"{int((tc['length_group']=='long').sum()):,}"),
        macro("nStenPlusPos", f"{int(R('B0','S10+','positives')):,}"),
        macro("nStenPlusPosSami", f"{int(test[test['source'].astype(str).str.upper().str.startswith('SAMI') & (test['length_group'] == 'long')]['label'].sum()):,}"),
        macro("durOnlyB", f3(dur_only["B"])), macro("durOnlyA", f3(dur_only["A"])),
        # round-1 ladder
        macro("rowZeroA", f3(A("row0_baseline", "A", "challenge_mean"))), macro("rowZeroAauc", f3(A("row0_baseline", "A", "auroc_mean"))),
        macro("rowZeroSseven", f3(A("row0_baseline", "S7", "challenge_mean"))), macro("rowZeroSsevenAuc", f3(A("row0_baseline", "S7", "auroc_mean"))),
        macro("rowZeroGap", f"${gaps['row0']['gap']:+.2f}$"),
        macro("bzA", f3(A(B0g, "A", "challenge_mean"))), macro("bzAsd", f3(A(B0g, "A", "challenge_sd"))), macro("bzAauc", f3(A(B0g, "A", "auroc_mean"))),
        macro("bzBauc", f3(A(B0g, "B", "auroc_mean"))),
        macro("bzSseven", f3(A(B0g, "S7", "challenge_mean"))), macro("bzSsevenSd", f3(A(B0g, "S7", "challenge_sd"))), macro("bzSsevenAuc", f3(A(B0g, "S7", "auroc_mean"))),
        macro("bzStenAuc", f3(A(B0g, "S10", "auroc_mean"))), macro("bzStenPlusAuc", f3(R("B0", "S10+", "auroc_mean"))),
        macro("bzEnsA", f3(A(B0g, "A", "ens_challenge"))), macro("bzEnsSseven", f3(A(B0g, "S7", "ens_challenge"))), macro("bzEnsSsevenAuc", f3(A(B0g, "S7", "ens_auroc"))),
        macro("bzGap", f"${gaps['B0']['gap']:+.2f}$"), macro("bzNegShort", f"{gaps['B0']['neg_mean_short']:.2f}"), macro("bzNegLong", f"{gaps['B0']['neg_mean_long']:.2f}"),
        macro("fullAuc", f3(A("full-data final", "A", "auroc_mean"))), macro("fullA", f3(A("full-data final", "A", "challenge_mean"))),
        macro("fullSsevenAuc", f3(A("full-data final", "S7", "auroc_mean"))),
        macro("aucInflation", f"{A(B0g,'B','auroc_mean') - A(B0g,'S7','auroc_mean'):.3f}"),
        # what the cue adds to the original entry's pooled score: view A minus within-short (S7)
        macro("rowZeroInflA", f"{A('row0_baseline','A','challenge_mean') - A('row0_baseline','S7','challenge_mean'):.3f}"),
        macro("rowZeroInflAuc", f"{A('row0_baseline','A','auroc_mean') - A('row0_baseline','S7','auroc_mean'):.3f}"),
        macro("ladderGainA", f"{A(B0g,'A','challenge_mean') - A('row0_baseline','A','challenge_mean'):.3f}"),
        # the length cue alone in step 0's AUROC: pooled CODE-15 (view B, no source cue) minus within-short (S7)
        macro("rowZeroInflBAuc", f"{A('row0_baseline','B','auroc_mean') - A('row0_baseline','S7','auroc_mean'):.3f}"),
        macro("rowZeroStenAuc", f3(A("row0_baseline", "S10", "auroc_mean"))),
        # bootstrap SE of TPR@5% within 7.34 s records, mean over the single-run ladder steps
        macro("seSsevenTpr", f"{se_s7:.3f}"),
        # removing age and sex (step 5 -> 5b): the largest single-step change of S7 TPR@5% in the ladder
        macro("demoDropDSseven", f"${demo_d:+.3f}$"), macro("demoDropNse", f"{demo_d / se_s7:.1f}"),
        macro("ptbRowFour", f"{ptb_mean('row4_film'):.2f}"), macro("ptbRowFive", f"{ptb_mean('row5_two_stage_ft'):.2f}"),
        macro("ptbRowFiveB", f"{ptb_mean('row5b_no_demographics'):.2f}"),
        macro("ptbRowZero", f"{ptb_mean('row0_baseline'):.2f}"), macro("ptbRowTwo", f"{ptb_mean('row2_soft_labels'):.2f}"),
        macro("ptbRowThree", f"{ptb_mean('row3_augmentation'):.2f}"),
        macro("rowOneGap", f"${gaps['ladder:row1_defect_fixes']['gap']:+.2f}$"),
        macro("rowTwoGap", f"${gaps['ladder:row2_soft_labels']['gap']:+.2f}$"),
        # learning-rate sweep
        macro("lrMidSseven", f3(A("lr 5e-6", "S7", "challenge_mean"))), macro("lrLowSseven", f3(A("lr 1e-6", "S7", "challenge_mean"))),
        macro("lrMidA", f3(A("lr 5e-6", "A", "challenge_mean"))), macro("lrLowA", f3(A("lr 1e-6", "A", "challenge_mean"))),
        macro("bestEpHigh", f"{best_epoch['2e-5']:.1f}"), macro("bestEpMid", f"{best_epoch['5e-6']:.1f}"), macro("bestEpLow", f"{best_epoch['1e-6']:.1f}"),
        # epoch of the validation-AUROC peak (figure S1), mean over seeds, and the latest selected / AUROC-peak epoch at the base rate
        macro("aucPeakEpHigh", f"{best_epoch['auc:2e-5']:.1f}"), macro("aucPeakEpMid", f"{best_epoch['auc:5e-6']:.1f}"), macro("aucPeakEpLow", f"{best_epoch['auc:1e-6']:.1f}"),
        macro("bestEpHighMax", f"{best_epoch['maxsel:2e-5']:.0f}"), macro("aucPeakEpHighMax", f"{best_epoch['maxauc:2e-5']:.0f}"),
        # round 2
        macro("mOneA", f3(R("M1", "A", "challenge_mean"))), macro("mOneSseven", f3(R("M1", "S7", "challenge_mean"))), macro("mOneGap", f"${gaps['M1']['gap']:+.2f}$"),
        macro("mOneStenPlusAuc", f3(R("M1", "S10+", "auroc_mean"))),
        macro("wOneA", f3(R("W1", "A", "challenge_mean"))), macro("wOneSseven", f3(R("W1", "S7", "challenge_mean"))), macro("wOneGap", f"${gaps['W1']['gap']:+.2f}$"),
        macro("wOneSsevenAuc", f3(R("W1", "S7", "auroc_mean"))), macro("wOneStenPlusAuc", f3(R("W1", "S10+", "auroc_mean"))),
        macro("mwA", f3(R("MW_a1.00", "A", "challenge_mean"))), macro("mwSseven", f3(R("MW_a1.00", "S7", "challenge_mean"))),
        macro("mwSsevenSd", f3(R("MW_a1.00", "S7", "challenge_sd"))), macro("mwSsevenAuc", f3(R("MW_a1.00", "S7", "auroc_mean"))),
        macro("mwStenAuc", f3(R("MW_a1.00", "S10", "auroc_mean"))), macro("mwStenPlusAuc", f3(R("MW_a1.00", "S10+", "auroc_mean"))),
        macro("mwStenPlus", f3(R("MW_a1.00", "S10+", "challenge_mean"))), macro("bzStenPlus", f3(R("B0", "S10+", "challenge_mean"))),
        macro("mwGap", f"${gaps['MW_a1.00']['gap']:+.2f}$"),
        macro("mOneSsevenSd", f3(R("M1", "S7", "challenge_sd"))), macro("wOneSsevenSd", f3(R("W1", "S7", "challenge_sd"))),
        macro("ensGainSseven", f"{A(B0g,'S7','ens_challenge') - A(B0g,'S7','challenge_mean'):.3f}"),
        macro("mOneDSseven", f"${R('M1','S7','d_challenge'):+.3f}$"), macro("mOneDSsevenSe", f3(R("M1", "S7", "d_challenge_se"))),
        macro("wOneDSseven", f"${R('W1','S7','d_challenge'):+.3f}$"), macro("wOneDSsevenSe", f3(R("W1", "S7", "d_challenge_se"))),
        macro("wOneDSsevenAuc", f"${R('W1','S7','d_auroc'):+.3f}$"), macro("wOneDSsevenAucSe", f3(R("W1", "S7", "d_auroc_se"))),
        macro("frozenDSseven", f"${R('MW_a0.00','S7','d_challenge'):+.3f}$"),
        macro("mwDSseven", f"${R('MW_a1.00','S7','d_challenge'):+.3f}$"), macro("mwDSsevenSe", f3(R("MW_a1.00", "S7", "d_challenge_se"))),
        macro("mwDSsevenAuc", f"${R('MW_a1.00','S7','d_auroc'):+.3f}$"), macro("mwDSsevenAucSe", f3(R("MW_a1.00", "S7", "d_auroc_se"))),
        macro("mwDStenPlusAuc", f"${R('MW_a1.00','S10+','d_auroc'):+.3f}$"), macro("mwDStenPlusAucSe", f3(R("MW_a1.00", "S10+", "d_auroc_se"))),
        macro("wOneDStenPlusAuc", f"${R('W1','S10+','d_auroc'):+.3f}$"), macro("wOneDStenPlusAucSe", f3(R("W1", "S10+", "d_auroc_se"))),
        macro("mOneDStenPlusAuc", f"${R('M1','S10+','d_auroc'):+.3f}$"), macro("mOneDStenPlusAucSe", f3(R("M1", "S10+", "d_auroc_se"))),
        macro("mwEnsSseven", f3(R("MW_a1.00", "S7", "ens_challenge"))), macro("mwEnsStenPlusAuc", f3(R("MW_a1.00", "S10+", "ens_auroc"))),
        macro("bzEnsStenPlusAuc", f3(R("B0", "S10+", "ens_auroc"))), macro("wOneEnsStenPlusAuc", f3(R("W1", "S10+", "ens_auroc"))),
        # the S7 and S10+ AUROCs of the round-2 baseline ensemble round to the same three decimals; section 3.5 gives four
        macro("bzEnsSsevenAucFour", f"{A(B0g, 'S7', 'ens_auroc'):.4f}"), macro("bzEnsStenPlusAucFour", f"{R('B0', 'S10+', 'ens_auroc'):.4f}"),
        macro("frozenSseven", f3(R("MW_a0.00", "S7", "challenge_mean"))), macro("frozenSsevenAuc", f3(R("MW_a0.00", "S7", "auroc_mean"))),
        macro("frozenStenPlusAuc", f3(R("MW_a0.00", "S10+", "auroc_mean"))),
        macro("halfSseven", f3(R("MW_a0.50", "S7", "challenge_mean"))), macro("halfSsevenAuc", f3(R("MW_a0.50", "S7", "auroc_mean"))),
        macro("ftGainSseven", f"{R('MW_a1.00','S7','challenge_mean') - R('MW_a0.00','S7','challenge_mean'):.3f}"),
        # perturbed copy (Test C)
        macro("bzSsevenC", f3(A(B0g, "S7", "challenge_mean", pd.read_csv(RES / "RESCORED_aggregate_C.csv")))),
        macro("mwSsevenC", f3(float(r2c[(r2c["group"] == "MW_a1.00") & (r2c["view"] == "S7")].iloc[0]["challenge_mean"]))),
    ]
    s7_ens, s10p_ens = A(B0g, "S7", "ens_auroc"), R("B0", "S10+", "ens_auroc")
    assert f3(s7_ens) == f3(s10p_ens) and f"{s7_ens:.4f}" != f"{s10p_ens:.4f}", "section 3.5: equal to three decimals, different to four"
    m += sex_macros(split)
    m += layer_macros()
    m += memory_macros()
    out.write_text("% generated by paper/make_assets.py -- do not edit\n" + "\n".join(m) + "\n")


# ---------------------------------------------------------------------------
# rounds 4 and 5, the two-level SEs and the length association (numbers_r5.tex)
# ---------------------------------------------------------------------------
def signed(d: float, digits: int = 3) -> str:
    return f"${d:+.{digits}f}$"


def two_level_rows() -> pd.DataFrame:
    return pd.read_csv(RES / "TWO_LEVEL.csv").set_index(["a", "b", "view", "metric"])


def two_level_interval(r, n_seeds: int = 3, level: float = 0.95) -> Tuple[float, float]:
    """Interval of a difference of seed means: d +/- t * two-level SE.

    Satterthwaite (1946) degrees of freedom: each seed variance has n_seeds - 1, the bootstrap term is taken as known."""
    assert int(r["seed_pairs"]) == n_seeds * n_seeds, "every two-level row has three seeds a side"
    va, vb = r["sd_a"] ** 2 / n_seeds, r["sd_b"] ** 2 / n_seeds
    var = r["se_paired"] ** 2 + va + vb
    assert abs(var ** 0.5 - r["se_two_level"]) < 1e-9
    denom = (va ** 2 + vb ** 2) / (n_seeds - 1)
    q = stats.t.ppf(0.5 + level / 2, var ** 2 / denom) if denom > 0 else stats.norm.ppf(0.5 + level / 2)
    return r["d"] - q * var ** 0.5, r["d"] + q * var ** 0.5


def interval_text(lo: float, hi: float) -> str:
    return f"${lo:+.3f}$ to ${hi:+.3f}$"


def epochs_run(config: str) -> List[int]:
    """Epochs each seed ran before early stopping: stage 1 for the frozen runs, stage 2 for the others."""
    if config in ("F1", "F1R"):
        conv = pd.read_csv(RES / "R5_CONVERGENCE.csv")
        return conv.loc[conv["group"] == config, "epochs_run"].tolist()
    return [len(stage2_history(run)[0]) for run in CONFIGURATIONS[config]]


def tab_frozen(cue: Dict[str, float], out: Path) -> None:
    """Round 5: the frozen encoder against two-stage fine-tuning, seed mean +/- sd and difference (paired; two-level SE)."""
    two = two_level_rows()
    columns = [("S7", "challenge"), ("S7", "auroc"), ("S10+", "auroc"), ("S10", "auroc")]
    blocks = []
    for tuned, frozen, frozen_label, tuned_label in (("W1p", "F1", "Frozen encoder (F1)", "Fine-tuned (W1$'$)"),
                                                     ("W1R", "F1R", "Frozen, ranking loss (F1R)", "Fine-tuned, ranking loss (W1R)")):
        rows = [two.loc[(tuned, frozen, view, metric)] for view, metric in columns]

        def line(label: str, side: str, config: str) -> str:
            cells = [f"${r['mean_' + side]:.3f} \\pm {r['sd_' + side]:.3f}$" for r in rows]
            lo, hi = min(epochs_run(config)), max(epochs_run(config))
            return f"{label} & {' & '.join(cells)} & {cue[config]:.2f} & {lo if lo == hi else f'{lo}--{hi}'} \\\\"

        diff = " & ".join(f"{signed(r['d'])} ({r['se_paired']:.3f}; {r['se_two_level']:.3f})" for r in rows)
        interval = " & ".join(interval_text(*two_level_interval(r)) for r in rows)
        blocks.append("\n".join([line(frozen_label, "b", frozen), line(tuned_label, "a", tuned), f"\\quad difference & {diff} & & \\\\",
                                 f"\\quad 95\\% interval & {interval} & & \\\\"]))
    out.write_text(
        "\\begin{tabular}{l c c c c c c}\n\\hline\n"
        " & \\multicolumn{2}{c}{Short records (S7)} & S10+ & S10 & Length-cue & Epochs \\\\\n"
        "Configuration & TPR@5\\% & AUROC & AUROC & AUROC & AUROC & run \\\\\n\\hline\n" + "\n\\hline\n".join(blocks) + "\n\\hline\n\\end{tabular}\n")


def tab_round4(r4: pd.DataFrame, cue: Dict[str, float], out: Path) -> None:
    labels = {"W1R": "W1R (reference)", "W1Rx5": "\\quad W1R with 5 seeds", "MWR": "+ matched negatives (MWR)", "W1RS": "without PTB-XL (W1RS)"}
    rows = []
    for key, label in labels.items():
        v = r4[r4["group"] == key].set_index("view")
        s7, sp, s10 = v.loc["S7"], v.loc["S10+"], v.loc["S10"]
        d7, dp, d10 = ("--",) * 3 if key == "W1R" else (
            pm(s7["d_ens_challenge"], s7["d_ens_challenge_se"]), pm(sp["d_ens_auroc"], sp["d_ens_auroc_se"]), pm(s10["d_ens_auroc"], s10["d_ens_auroc_se"]))
        rows.append(f"{label} & {f3(s7['challenge_mean'])} & {f3(s7['ens_challenge'])} & {d7} & {f3(sp['auroc_mean'])} & {f3(sp['ens_auroc'])} & {dp} & "
                    f"{f3(s10['auroc_mean'])} & {f3(s10['ens_auroc'])} & {d10} & {cue[key]:.2f} \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c c c}\n\\hline\n"
        " & \\multicolumn{3}{c}{S7, TPR@5\\%} & \\multicolumn{3}{c}{S10+, AUROC} & \\multicolumn{3}{c}{S10, AUROC} & Length-cue \\\\\n"
        "Configuration & mean & ensemble & $\\Delta$ & mean & ensemble & $\\Delta$ & mean & ensemble & $\\Delta$ & AUROC \\\\\n\\hline\n"
        + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


def tab_twolevel(out: Path) -> None:
    labels = [("W1p", "F1", "W1$'$ $-$ F1"), ("W1R", "F1R", "W1R $-$ F1R"), ("W1p", "B0p", "W1$'$ $-$ B0$'$"),
              ("W1R", "W1p", "W1R $-$ W1$'$"), ("MWR", "W1R", "MWR $-$ W1R"), ("W1", "B0", "W1 $-$ B0 (round 2)")]
    metrics = [("S7", "challenge", "S7 TPR@5\\%"), ("S10+", "auroc", "S10+ AUROC"), ("S10", "auroc", "S10 AUROC")]
    two, blocks = two_level_rows(), []
    for a, b, label in labels:
        lines = []
        for i, (view, metric, name) in enumerate(metrics):
            r = two.loc[(a, b, view, metric)]
            lines.append(f"{label if i == 0 else ''} & {name} & {signed(r['d'])} & {r['se_paired']:.3f} & {r['sd_a']:.3f} & {r['sd_b']:.3f} & "
                         f"{r['se_two_level']:.3f} & {interval_text(*two_level_interval(r))} & {int(r['seed_pairs_same_sign'])} of {int(r['seed_pairs'])} \\\\")
        blocks.append("\n".join(lines))
    out.write_text(
        "\\begin{tabular}{l l c c c c c c c}\n\\hline\n"
        " & & & Paired & \\multicolumn{2}{c}{SD over seeds} & Two-level & 95\\% & Seed pairs with \\\\\n"
        "Comparison & Score & Difference & SE & first & second & SE & interval & the same sign \\\\\n\\hline\n" + "\n\\hline\n".join(blocks) + "\n\\hline\n\\end{tabular}\n")


def tab_length(assoc: pd.DataFrame, out: Path) -> None:
    f = pd.read_csv(RES / "LENGTH_ASSOCIATION_formats.csv").set_index("length_group")
    order = ("short", "mid", "long")
    body = [("Records", lambda r: f"{int(r['records']):,}"), ("Labelled positive (\\%)", lambda r: f"{r['positive_pct']:.2f}"),
            ("Mean age (years)", lambda r: f"{r['age_mean']:.1f}"), ("Men (\\%)", lambda r: f"{r['male_pct']:.1f}"),
            ("Right bundle branch block (\\%)", lambda r: f"{r['rbbb_pct']:.1f}"), ("Normal ECG (\\%)", lambda r: f"{r['normal_pct']:.1f}")]
    top = "\n".join(f"{name} & {' & '.join(fmt(f.loc[k]) for k in order)} \\\\" for name, fmt in body)

    def rate(first: str, second: str) -> str:
        r = assoc.loc[f"agree_{first}_{second}"]
        return f"{100 * r['value']:.0f}\\% ({int(r['k']):,} of {int(r['n']):,})"

    bottom = "\n".join(f"\\quad given a positive {first} record & {rate(first, 'short')} & & {rate(first, 'long')} \\\\" for first in ("short", "long"))
    out.write_text(
        "\\begin{tabular}{l c c c}\n\\hline\n"
        " & Short ($<7.5$ s) & 7.5--9.9 s & Long ($\\geq 9.9$ s) \\\\\n\\hline\n" + top + "\n\\hline\n"
        "\\multicolumn{4}{l}{Other records of the same patient labelled positive} \\\\\n" + bottom + "\n\\hline\n\\end{tabular}\n")


def short_record_macros() -> List[str]:
    """The held-out records shorter than 5 s: their number, and how much their handling moves the entry's TPR@5%."""
    scores = pd.read_csv(RES / "SHORT_RECORDS.csv")
    entry = scores[(scores["model"] == "entry") & (scores["variant"] != "published")]
    assert set(entry["variant"]) == {"lt5_removed", "tile"} and set(entry["view"]) == {"A", "B", "S7"}
    subset = pd.read_csv(RES / "SHORT_RECORDS_subset.csv").set_index("model").loc["entry"]
    held_out = load_predictions("entry_final_r3", scoring.load_durations())
    short = held_out[held_out["duration_s"] < 5.0]
    n_code = int(short["source"].astype(str).str.startswith("CODE").sum())
    assert len(short) == int(subset["n"]) and int(subset["positives_code15"]) == 0
    return [macro("nTestUnderFive", f"{len(short):,}"), macro("nTestUnderFiveCode", f"{n_code:,}"),
            macro("nTestUnderFiveSami", f"{len(short) - n_code:,}"), macro("nTestUnderFivePos", f"{int(subset['positives'])}"),
            macro("shortRecMaxDelta", f"{entry['d_challenge'].abs().max():.4f}")]


def frozen_run_macros() -> List[str]:
    """How the frozen-encoder runs of round 5 stopped, and where the fine-tuned checkpoints came from."""
    epochs = epochs_run("F1") + epochs_run("F1R")
    later, rates = [], []
    for run in CONFIGURATIONS["F1"] + CONFIGURATIONS["F1R"]:
        history = json.load(open(RES / run / "model" / "chagas_manifest.json"))["training"][0]["history"]
        # the last record repeats the selected epoch (threshold calibration); the first is the one-epoch model
        later += [h["val_challenge_s7"] for h in history[1:-1]]
        log = pd.read_csv(RES / run / "model" / "metrics" / "member0" / "stage1" / "metrics.csv")
        rate = log[next(c for c in log.columns if c.startswith("lr-"))].dropna()
        rates.append(float(rate.iloc[-1] / rate.max()))
    selected = [stage2_history(run)[1]["stage2"]["epoch"] + 1 for run in CONFIGURATIONS["W1p"] + CONFIGURATIONS["W1R"]]
    return [macro("fOneEpochsMin", f"{min(epochs)}"), macro("fOneEpochsMax", f"{max(epochs)}"),
            macro("fOneValLo", f"{min(later):.2f}"), macro("fOneValHi", f"{max(later):.2f}"),
            macro("fOneLrMin", f"{100 * min(rates):.0f}"), macro("ftSelectedEpochMax", f"{max(selected)}")]


def round5_assets(cue: Dict[str, float]) -> None:
    """Tables and macros of rounds 4 and 5, the two-level SEs and the length association."""
    r4, r5, r5r = (pd.read_csv(RES / name).set_index(["group", "view"]) for name in ("R4_TABLE_A.csv", "R5_TABLE_A.csv", "R5_TABLE_R_A.csv"))
    two = two_level_rows()
    assoc = pd.read_csv(RES / "LENGTH_ASSOCIATION.csv").set_index("item")
    m: List[str] = []

    # frozen encoder against fine-tuning
    for table, frozen, tuned, baseline, name, diff in ((r5, "F1", "W1p", "W1", "fOne", "ftD"), (r5r, "F1R", "W1R", "W1R", "fOneR", "ftRD")):
        for view, metric, suffix in (("S7", "challenge", "Sseven"), ("S7", "auroc", "SsevenAuc"), ("S10+", "auroc", "StenPlusAuc"), ("S10", "auroc", "StenAuc")):
            row, level = table.loc[(frozen, view)], two.loc[(tuned, frozen, view, metric)]
            # the aggregate table gives frozen minus fine-tuned; same resamples, so the SEs agree
            assert abs(row[f"d_{metric}"] + level["d"]) < 1e-9 and abs(row[f"d_{metric}_se"] - level["se_paired"]) < 1e-6, (frozen, view, metric)
            m += [macro(name + suffix, f3(row[f"{metric}_mean"])), macro(diff + suffix, signed(level["d"])),
                  macro(diff + suffix + "Se", f3(level["se_paired"])), macro(diff + suffix + "SeTwo", f3(level["se_two_level"])),
                  macro(diff + suffix + "CI", interval_text(*two_level_interval(level)))]
    # section 3.3 says which round-5 intervals exclude zero and which include it
    for key, above in {("W1p", "F1", "S7", "challenge"): True, ("W1p", "F1", "S10+", "auroc"): True, ("W1R", "F1R", "S7", "challenge"): True,
                       ("W1p", "F1", "S10", "auroc"): False, ("W1R", "F1R", "S10+", "auroc"): False}.items():
        assert (two_level_interval(two.loc[key])[0] > 0) == above, key
    # Configurations scored on the held-out split, counted from experiments/results (hand-kept; listed in supplementary note 1).
    scored = {"ladder steps 0 to 5c": 8, "steps repeated with the original cleaner": 2, "B0": 1, "all negatives": 2,
              "lower learning rates": 2, "round 2": 5, "round 3": 6, "round 4": 3, "round 5": 2, "entry": 1,
              "entry with short records repeated": 1, "mixed ensembles, round-4 candidates (R3_MIX_A: 3, R4_TABLE_A: 1)": 4}
    m.append(macro("nConfigsScored", f"{sum(scored.values())}"))
    m += frozen_run_macros() + short_record_macros()

    # length-cue AUROC
    for key, name in {"step0": "RowZero", "B0": "Bz", "B0p": "BzP", "M1": "MOne", "W1": "Wone", "MW": "MW", "W1p": "WoneP", "W1R": "WoneR",
                      "W1S": "WoneS", "MWR": "MWR", "F1": "Fone", "F1R": "FoneR", "entry": "Entry"}.items():
        m.append(macro("lenAuc" + name, f"{cue[key]:.2f}"))
    ladder = [cue[CUE_KEY[group]] for group, _, _, _ in LADDER if group.startswith("row")]
    m += [macro("lenAucLadderMin", f"{min(ladder):.2f}"), macro("lenAucLadderMax", f"{max(ladder):.2f}")]

    # two-level SEs of earlier comparisons; pairs of seeds of one configuration
    for (a, b), name in {("W1p", "B0p"): "rThreeWoneDStenPlusAuc", ("W1", "B0"): "wOneDStenPlusAuc", ("MWR", "W1R"): "rFourMwrDStenPlusAuc"}.items():
        m.append(macro(name + "SeTwo", f3(two.loc[(a, b, "S10+", "auroc")]["se_two_level"])))
    m.append(macro("rThreeWoneDStenAucSeTwo", f3(two.loc[("W1p", "B0p", "S10", "auroc")]["se_two_level"])))
    m.append(macro("rThreeWoneRVsWoneSeTwo", f3(two.loc[("W1R", "W1p", "S7", "challenge")]["se_two_level"])))
    pairs = pd.read_csv(RES / "SEED_PAIRS.csv")
    for view, name in (("S7", "Sseven"), ("S10+", "StenPlus")):
        ratio = pairs.loc[pairs["view"] == view, "ratio"]
        m.append(macro("seedPairFire" + name, f"{100 * (ratio > 1).mean():.0f}"))
    m.append(macro("seedPairN", f"{int((pairs['view'] == 'S7').sum())}"))

    # round 4
    mwr, five = (lambda view: r4.loc[("MWR", view)]), (lambda view: r4.loc[("W1Rx5", view)])
    m += [macro("rFourMwrDStenPlusAuc", pm(mwr("S10+")["d_auroc"], mwr("S10+")["d_auroc_se"])),
          macro("rFourMwrDSseven", pm(mwr("S7")["d_challenge"], mwr("S7")["d_challenge_se"])),
          macro("rFourMwrDStenAuc", pm(mwr("S10")["d_auroc"], mwr("S10")["d_auroc_se"])),
          macro("rFourMwrEnsStenPlusAuc", f3(mwr("S10+")["ens_auroc"])),
          macro("rFourMwrDEnsStenPlusAuc", pm(mwr("S10+")["d_ens_auroc"], mwr("S10+")["d_ens_auroc_se"])),
          macro("rFourMwrDEnsSseven", pm(mwr("S7")["d_ens_challenge"], mwr("S7")["d_ens_challenge_se"])),
          macro("rFourWfiveEnsSseven", f3(five("S7")["ens_challenge"])),
          macro("rFourWfiveDEnsStenAuc", pm(five("S10")["d_ens_auroc"], five("S10")["d_ens_auroc_se"]))]

    # the length association within CODE-15%
    value = assoc["value"]
    m += [macro("mhRatioAgeSex", f"{value['ratio_age_sex']:.1f}"), macro("mhRatioExam", f"{value['ratio_exam_id']:.1f}"),
          macro("lenOddsRatio", f"{value['odds_ratio_adjusted']:.1f}"),
          macro("labelAgreeShortShort", f"{100 * value['agree_short_short']:.0f}"), macro("labelAgreeShortLong", f"{100 * value['agree_short_long']:.0f}"),
          macro("nStenHiddenPos", f"{int(value['hidden_positives_s10'])}"), macro("specAucFormats", f"{value['auroc_power_above_40hz']:.2f}"),
          macro("sdLeadShort", f"{value['median_sd_lead_ii_short']:.0f}"), macro("sdLeadLong", f"{value['median_sd_lead_ii_long']:.0f}")]
    s10 = pd.read_csv(RES / "LENGTH_ASSOCIATION_s10.csv").groupby("config").mean(numeric_only=True)
    m += [macro("entryHiddenPosAuc", f"{s10.loc['entry', 'auroc_hidden_vs_negatives']:.2f}"),
          macro("entryStenAucExcl", f3(s10.loc["entry", "auroc_hidden_excluded"])), macro("entryStenAucRelabel", f3(s10.loc["entry", "auroc_hidden_positive"]))]
    for a, b, name in (("W1p", "F1", "ftDStenRelabel"), ("W1R", "F1R", "ftRDStenRelabel"), ("W1p", "B0p", "rThreeWoneDStenRelabel")):
        d = s10.loc[a] - s10.loc[b]
        assert d["auroc_published"] > 0 and d["auroc_hidden_positive"] > 0, "section 4.3 says the direction of this difference is unchanged"
        m.append(macro(name, signed(d["auroc_hidden_positive"])))
    m.append(macro("rThreeWoneDStenAucPoint", signed(two.loc[("W1p", "B0p", "S10", "auroc")]["d"])))
    duration = pd.read_csv(RES / "DURATION_ONLY.csv").set_index("view")["auroc_best_direction"]
    m.append(macro("durOnlyWithinMax", f"{duration[['S7', 'S10', 'S10+']].max():.2f}"))
    hard = pd.read_csv(RES / "HARD_NEG_PROXY.csv")
    hard = hard[hard["length_group"] == "CODE-15 short"].groupby("config")[["share_in_batch", "share_selected"]].mean() * 100
    m.append(macro("batchNegShortShare", f"{hard.loc['W1p', 'share_in_batch']:.0f}"))
    for config, name in (("W1p", "hardNegShortShare"), ("W1R", "hardNegShortShareR"), ("B0p", "hardNegShortShareBz")):
        m.append(macro(name, f"{hard.loc[config, 'share_selected']:.0f}"))
    sex = pd.read_csv(RES / "SEX_STRATA.csv").set_index(["view", "sex"])
    for view, name in (("S7", "Sseven"), ("S10+", "StenPlus"), ("S10", "Sten")):
        for s in ("F", "M"):
            r = sex.loc[(view, s)]
            m += [macro(f"entry{name}Auc{s}", f3(r["auroc"])), macro(f"entry{name}Auc{s}CI", f"{r['auroc_lo']:.3f}--{r['auroc_hi']:.3f}")]

    tab_frozen(cue, PAPER / "tables" / "tab_frozen.tex")
    tab_round4(r4.reset_index(), cue, PAPER / "tables" / "tab_round4.tex")
    tab_twolevel(PAPER / "tables" / "tab_twolevel.tex")
    tab_length(assoc, PAPER / "tables" / "tab_length.tex")
    (PAPER / "numbers_r5.tex").write_text("% generated by paper/make_assets.py -- do not edit\n" + "\n".join(m) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    args = ap.parse_args()
    style()
    (PAPER / "figures").mkdir(exist_ok=True)
    (PAPER / "tables").mkdir(exist_ok=True)

    durations = scoring.load_durations()
    split = scoring.attach_durations(pd.read_csv(args.split, dtype={"stem": str}), durations)
    rescored = pd.read_csv(RES / "RESCORED_runs.csv")
    agg = pd.read_csv(RES / "RESCORED_aggregate_A.csv")
    for name in ("R2_TABLE_A.csv", "R2_TABLE_C.csv"):
        if not (RES / name).is_file():
            raise SystemExit(f"missing {RES / name}: run `sbatch experiments/batch_r2_table.sh` first")
    r2, r2c = pd.read_csv(RES / "R2_TABLE_A.csv"), pd.read_csv(RES / "R2_TABLE_C.csv")

    gaps: Dict[str, Dict[str, float]] = {key: gap_of(runs, durations) for key, runs in R2_RUNS.items()}
    gaps["row0"] = gap_of(["row0_baseline"], durations)
    for group, runs, _, _ in LADDER:
        gaps["ladder:" + group] = gap_of(runs, durations)
    ref = load_predictions(B0_RUNS[0], durations)
    dur_only = {v: float(scoring.duration_only(ref, v)["auroc"]) for v in ("A", "B")}

    cue = pd.read_csv(RES / "LENGTH_RANK.csv").set_index("config")["length_auroc_mean"].to_dict()
    fig_shortcut(split, pd.read_csv(RES / "LENGTH_RANK_runs.csv"), PAPER / "figures" / "fig_shortcut.pdf")
    fig_inflation(agg, rescored, dur_only["B"], PAPER / "figures" / "fig_inflation.pdf")
    best_epoch = fig_stage2(PAPER / "figures" / "fig_stage2.pdf")
    fig_round2(r2, rescored, PAPER / "figures" / "fig_round2.pdf")
    if LAYER_CSV.is_file():
        fig_layers(PAPER / "figures" / "fig_layers.pdf")

    tab_data(split, PAPER / "tables" / "tab_data.tex")
    tab_ladder(agg, cue, PAPER / "tables" / "tab_ladder.tex")
    tab_lr(agg, best_epoch, PAPER / "tables" / "tab_lr.tex")
    tab_round2(r2, gaps, cue, PAPER / "tables" / "tab_round2.tex")
    numbers(split, durations, agg, r2, r2c, gaps, best_epoch, dur_only, PAPER / "numbers.tex")

    # Round 3 (PLAN_R3.md) is optional until its table job has run.
    if (RES / "R3_TABLE_A.csv").is_file():
        r3 = pd.read_csv(RES / "R3_TABLE_A.csv")
        rule_path = RES / "R3_TABLE_A_rule.csv"
        rule = pd.read_csv(rule_path) if rule_path.is_file() else None
        gaps3 = {key: gap_of(runs, durations) for key, runs in R3_RUNS.items()}
        sgaps3 = {key: source_gap(runs, durations) for key, runs in R3_RUNS.items()}
        fig_round3(r3, rescored, PAPER / "figures" / "fig_round3.pdf")
        tab_round3(r3, cue, PAPER / "tables" / "tab_round3.tex")
        tab_round3_full(r3, gaps3, sgaps3, cue, PAPER / "tables" / "tab_round3_full.tex")
        numbers_r3(r3, gaps3, sgaps3, rule, split, durations, PAPER / "numbers_r3.tex")
        print("wrote round-3 assets")
    else:
        (PAPER / "numbers_r3.tex").write_text("% round 3 not available yet: no experiments/results/R3_TABLE_A.csv\n")
    round5_assets(cue)
    numbers_filter(agg, pd.read_csv(RES / "RESCORED_aggregate_C.csv"), PAPER / "numbers_filter.tex")
    if (RES / "EXTERNAL_SCORES.csv").is_file():
        numbers_external(PAPER / "numbers_ext.tex")
    else:
        (PAPER / "numbers_ext.tex").write_text("% no external scores yet\n")
    print("wrote figures/, tables/, numbers.tex")


if __name__ == "__main__":
    main()
