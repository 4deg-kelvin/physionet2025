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
  experiments/results/R2_TABLE_{A,C}.csv     aggregate.py     (round 2)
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
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parent
WT = PAPER.parent
RES = WT / "experiments" / "results"
sys.path.insert(0, str(WT / "experiments"))
sys.path.insert(0, str(WT))
import scoring  # noqa: E402  (experiments/scoring.py)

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
# The four rows of the main-text fine-tuning table (round 2): the baseline and the three
# interpolation weights of the configuration with both interventions.
ALPHA_TEX = {
    "B0": "Baseline (B0), fine-tuned",
    "MW_a0.00": "Both interventions, stage 1 only ($\\alpha=0$)",
    "MW_a0.50": "Both interventions, halfway ($\\alpha=0.5$)",
    "MW_a1.00": "Both interventions, stage 2 ($\\alpha=1$)",
}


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
def fig_shortcut(split: pd.DataFrame, gaps: Dict[str, Dict[str, float]], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.1, 2.35), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.62})
    c15 = split[split["source"].astype(str).str.startswith("CODE")]
    g = c15.groupby("length_group")["label"].agg(["size", "sum"])
    names = [("short", "< 7.5 s\n(7.34 s)"), ("mid", "7.5-9.9 s"), ("long", "≥ 9.9 s\n(10.24 s)")]
    ys = np.arange(len(names))[::-1]
    prev = [100.0 * g.loc[k, "sum"] / g.loc[k, "size"] for k, _ in names]
    ax1.barh(ys, prev, height=0.42, color=BLUE, zorder=3)
    for y, p, (k, _) in zip(ys, prev, names):
        ax1.text(p + 0.08, y, f"{p:.2f}%\n{int(g.loc[k, 'sum']):,} of {int(g.loc[k, 'size']):,}", va="center", ha="left", fontsize=8, color=INK, linespacing=1.25)
    ax1.set_yticks(ys, [n for _, n in names])
    ax1.set_xlim(0, max(prev) * 1.75)
    ax1.set_xlabel("Chagas-positive records (%)")
    ax1.set_title("(a) CODE-15% prevalence by record length")
    ax1.grid(axis="y", visible=False)
    ax1.tick_params(axis="y", length=0)

    order = [("row0", "Original entry"), ("B0", "Round-1 baseline (B0)"), ("M1", "+ matched negatives"), ("W1", "+ 5 s windows"), ("MW_a1.00", "+ both")]
    ys = np.arange(len(order))[::-1]
    for y, (key, _) in zip(ys, order):
        d = gaps[key]
        ax2.plot([d["neg_mean_long"], d["neg_mean_short"]], [y, y], color=AXIS, lw=1.4, zorder=2, solid_capstyle="round")
        ax2.scatter(d["neg_mean_long"], y, s=74, color=BLUE_LIGHT, marker="s", zorder=3, edgecolor="white", linewidth=1.2)
        ax2.scatter(d["neg_mean_short"], y, s=26, color=BLUE_DARK, marker="o", zorder=4, edgecolor="white", linewidth=0.9)
        ax2.text(0.99, y, f"gap {d['gap']:+.2f}", va="center", ha="right", fontsize=8, color=INK2, transform=ax2.get_yaxis_transform())
    ax2.set_yticks(ys, [n for _, n in order])
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.6, len(order) - 0.4)
    ax2.set_xlabel("Mean predicted probability, CODE-15% negatives")
    ax2.set_title("(b) Models score negatives by their length")
    ax2.grid(axis="y", visible=False)
    ax2.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor=BLUE_DARK, markeredgecolor="white", markersize=7, label="Short records (S7, < 7.5 s)"),
               Line2D([], [], marker="s", color="none", markerfacecolor=BLUE_LIGHT, markeredgecolor="white", markersize=7, label="Long records (S10, \u2265 9.9 s)")]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, handletextpad=0.2, columnspacing=1.4)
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


def tab_ladder(agg: pd.DataFrame, gaps: Dict[str, Dict[str, float]], out: Path) -> None:
    rows = []
    for group, runs, _, tex in LADDER:
        a = agg[agg["group"] == group].set_index("view")
        g = gaps["ladder:" + group]
        rows.append(f"{tex} & {f3(a.loc['A','challenge_mean'])} & {f3(a.loc['A','auroc_mean'])} & {f3(a.loc['B','auroc_mean'])} & "
                    f"{f3(a.loc['S7','challenge_mean'])} & {f3(a.loc['S7','auroc_mean'])} & {f3(a.loc['S10','auroc_mean'])} & ${g['gap']:+.2f}$ \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c}\n\\hline\n"
        " & \\multicolumn{2}{c}{Pooled (A)} & Pooled (B) & \\multicolumn{2}{c}{Short records (S7, $<$ 7.5 s)} & Long records (S10, $\\geq$ 9.9 s) & Length-cue \\\\\n"
        "Configuration & TPR@5\\% & AUROC & AUROC & TPR@5\\% & AUROC & AUROC & gap \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")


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


def tab_round2(r2: pd.DataFrame, gaps: Dict[str, Dict[str, float]], out: Path, labels: Dict[str, str] = R2_TEX) -> None:
    """Round-2 table; with ``labels=ALPHA_TEX`` only the baseline and the three alpha rows."""
    rows = []
    for key in labels:
        v = r2[r2["group"] == key].set_index("view")
        s7, sp, a = v.loc["S7"], v.loc["S10+"], v.loc["A"]
        if key == "B0":
            d1, d2, d3 = "--", "--", "--"
        else:
            d1, d2, d3 = pm(s7["d_challenge"], s7["d_challenge_se"]), pm(s7["d_auroc"], s7["d_auroc_se"]), pm(sp["d_auroc"], sp["d_auroc_se"])
        rows.append(f"{labels[key]} & {f3(a['challenge_mean'])} & {f3(s7['challenge_mean'])} & {d1} & {f3(s7['auroc_mean'])} & {d2} & {f3(sp['auroc_mean'])} & {d3} & ${gaps[key]['gap']:+.2f}$ \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c}\n\\hline\n"
        " & Pooled & \\multicolumn{4}{c}{Short records (S7, $<$ 7.5 s)} & \\multicolumn{2}{c}{Mixed-source 10 s set (S10+)} & Length- \\\\\n"
        "Configuration & TPR@5\\% & TPR@5\\% & $\\Delta$ & AUROC & $\\Delta$ & AUROC & $\\Delta$ & cue gap \\\\\n\\hline\n"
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


def tab_round3(r3: pd.DataFrame, gaps: Dict[str, Dict[str, float]], sgaps: Dict[str, float], out: Path) -> None:
    rows = []
    for key in R3_RUNS:
        v = r3[r3["group"] == key].set_index("view")
        s7, sp, s10, a = v.loc["S7"], v.loc["S10+"], v.loc["S10"], v.loc["A"]
        if key == "B0":
            d1, d2, d3, d4 = "--", "--", "--", "--"
        else:
            d1, d2, d3 = pm(s7["d_challenge"], s7["d_challenge_se"]), pm(s7["d_auroc"], s7["d_auroc_se"]), pm(sp["d_auroc"], sp["d_auroc_se"])
            d4 = pm(s10["d_auroc"], s10["d_auroc_se"])
        rows.append(f"{R3_TEX[key]} & {f3(a['challenge_mean'])} & {f3(s7['challenge_mean'])} & {d1} & {f3(s7['auroc_mean'])} & {d2} & {f3(sp['auroc_mean'])} & {d3} & {f3(sp['ens_auroc'])} & {f3(s10['auroc_mean'])} & {d4} & ${gaps[key]['gap']:+.2f}$ & ${sgaps[key]:+.2f}$ \\\\")
    out.write_text(
        "\\begin{tabular}{l c c c c c c c c c c c c}\n\\hline\n"
        " & Pooled & \\multicolumn{4}{c}{Short records (S7, $<$ 7.5 s)} & \\multicolumn{3}{c}{Mixed-source 10 s set (S10+) AUROC} & \\multicolumn{2}{c}{CODE-15\\% 10 s (S10) AUROC} & Length- & Source \\\\\n"
        "Configuration & TPR@5\\% & TPR@5\\% & $\\Delta$ & AUROC & $\\Delta$ & mean & $\\Delta$ & ensemble & mean & $\\Delta$ & cue gap & gap \\\\\n\\hline\n"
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
        # W1R's margin over W1 on S7 TPR@5%, in paired-bootstrap SEs (the second clause of the round-3 rule)
        macro("rThreeWoneRVsWoneNse", f"{W('W1R', 'S7', 'd_challenge') / W('W1R', 'S7', 'd_challenge_se'):.1f}")
    # The entry trained as one train_model.py call (3 members) and its wall time (REPRODUCE section 9).
    entry = RES / "entry_final_r3"
    if (entry / "summary.csv").is_file():
        es = pd.read_csv(entry / "summary.csv").set_index("view")
        macro("entrySseven", f3(es.loc["S7", "challenge"])); macro("entrySsevenAuc", f3(es.loc["S7", "auroc"]))
        macro("entryStenPlusAuc", f3(es.loc["S10+", "auroc"])); macro("entryA", f3(es.loc["A", "challenge"]))
        macro("entryStenAuc", f3(es.loc["S10", "auroc"]))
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
    steps 1, 1b, 5b, 5c, 5d (experiments/README.md 'Batch 1: cleaner ablation')."""
    lines = ["% generated by paper/make_assets.py -- do not edit"]
    names = {"row1_defect_fixes": "FiltRowOne", "row1b_neurokit": "FiltRowOneB", "row5b_no_demographics": "FiltRowFiveB",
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
        macro("frozenSseven", f3(R("MW_a0.00", "S7", "challenge_mean"))), macro("frozenSsevenAuc", f3(R("MW_a0.00", "S7", "auroc_mean"))),
        macro("frozenStenPlusAuc", f3(R("MW_a0.00", "S10+", "auroc_mean"))),
        macro("halfSseven", f3(R("MW_a0.50", "S7", "challenge_mean"))), macro("halfSsevenAuc", f3(R("MW_a0.50", "S7", "auroc_mean"))),
        macro("ftGainSseven", f"{R('MW_a1.00','S7','challenge_mean') - R('MW_a0.00','S7','challenge_mean'):.3f}"),
        # perturbed copy (Test C)
        macro("bzSsevenC", f3(A(B0g, "S7", "challenge_mean", pd.read_csv(RES / "RESCORED_aggregate_C.csv")))),
        macro("mwSsevenC", f3(float(r2c[(r2c["group"] == "MW_a1.00") & (r2c["view"] == "S7")].iloc[0]["challenge_mean"]))),
    ]
    m += sex_macros(split)
    m += layer_macros()
    m += memory_macros()
    out.write_text("% generated by paper/make_assets.py -- do not edit\n" + "\n".join(m) + "\n")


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

    fig_shortcut(split, gaps, PAPER / "figures" / "fig_shortcut.pdf")
    fig_inflation(agg, rescored, dur_only["B"], PAPER / "figures" / "fig_inflation.pdf")
    best_epoch = fig_stage2(PAPER / "figures" / "fig_stage2.pdf")
    fig_round2(r2, rescored, PAPER / "figures" / "fig_round2.pdf")
    if LAYER_CSV.is_file():
        fig_layers(PAPER / "figures" / "fig_layers.pdf")

    tab_data(split, PAPER / "tables" / "tab_data.tex")
    tab_ladder(agg, gaps, PAPER / "tables" / "tab_ladder.tex")
    tab_lr(agg, best_epoch, PAPER / "tables" / "tab_lr.tex")
    tab_round2(r2, gaps, PAPER / "tables" / "tab_round2.tex")
    tab_round2(r2, gaps, PAPER / "tables" / "tab_alpha.tex", labels=ALPHA_TEX)
    numbers(split, durations, agg, r2, r2c, gaps, best_epoch, dur_only, PAPER / "numbers.tex")

    # Round 3 (PLAN_R3.md) is optional until its table job has run.
    if (RES / "R3_TABLE_A.csv").is_file():
        r3 = pd.read_csv(RES / "R3_TABLE_A.csv")
        rule_path = RES / "R3_TABLE_A_rule.csv"
        rule = pd.read_csv(rule_path) if rule_path.is_file() else None
        gaps3 = {key: gap_of(runs, durations) for key, runs in R3_RUNS.items()}
        sgaps3 = {key: source_gap(runs, durations) for key, runs in R3_RUNS.items()}
        fig_round3(r3, rescored, PAPER / "figures" / "fig_round3.pdf")
        tab_round3(r3, gaps3, sgaps3, PAPER / "tables" / "tab_round3.tex")
        numbers_r3(r3, gaps3, sgaps3, rule, split, durations, PAPER / "numbers_r3.tex")
        print("wrote round-3 assets")
    else:
        (PAPER / "numbers_r3.tex").write_text("% round 3 not available yet: no experiments/results/R3_TABLE_A.csv\n")
    numbers_filter(agg, pd.read_csv(RES / "RESCORED_aggregate_C.csv"), PAPER / "numbers_filter.tex")
    if (RES / "EXTERNAL_SCORES.csv").is_file():
        numbers_external(PAPER / "numbers_ext.tex")
    else:
        (PAPER / "numbers_ext.tex").write_text("% no external scores yet\n")
    print("wrote figures/, tables/, numbers.tex")


if __name__ == "__main__":
    main()
