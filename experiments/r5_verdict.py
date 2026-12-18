#!/usr/bin/env python
"""Round 5 verdict (PLAN_R5.md section 3), applied mechanically to the aggregate tables.

Comparisons: F1 vs W1 (primary; ``R5_TABLE_A.csv``, baseline W1) and F1R vs W1R
(secondary; ``R5_TABLE_R_A.csv``, baseline W1R), each for the seed mean and for the
three-seed ensemble.  With ``d`` = frozen minus fine-tuned and ``se`` its paired
patient-bootstrap SE, on S10+ AUROC and S7 TPR@5%:

* **fine-tuning better**: ``d_S10+ < -se`` and ``d_S7 <= se``, or ``d_S7 < -se`` and
  ``d_S10+ <= se`` (fine-tuned ahead by > 1 SE on one, not behind by > 1 SE on the other);
* **frozen better**: the mirror image;
* **frozen matches**: both differences within one SE;
* **mixed**: anything else.

Convergence (PLAN_R5.md): each frozen run's selected stage-1 epoch and whether early
stopping fired before the epoch cap, from its ``chagas_manifest.json``.  If a run selected
its last epoch and early stopping never fired, the verdict is qualified as "not converged
within the 16-epoch budget".

    python experiments/r5_verdict.py        # writes results/R5_VERDICT.{md,csv}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
#: (comparison, frozen group, fine-tuned group, table file stem)
COMPARISONS = (
    ("primary", "F1", "W1", "R5_TABLE_A"),
    ("secondary", "F1R", "W1R", "R5_TABLE_R_A"),
)
FROZEN_RUNS = {"F1": ("r5_F1_s42", "r5_F1_s43", "r5_F1_s44"),
               "F1R": ("r5_F1R_s42", "r5_F1R_s43", "r5_F1R_s44")}


def classify(d_s10: float, se_s10: float, d_s7: float, se_s7: float) -> str:
    """Verdict for frozen-minus-fine-tuned differences (see module docstring)."""
    if (d_s10 < -se_s10 and d_s7 <= se_s7) or (d_s7 < -se_s7 and d_s10 <= se_s10):
        return "fine-tuning better"
    if (d_s10 > se_s10 and d_s7 >= -se_s7) or (d_s7 > se_s7 and d_s10 >= -se_s10):
        return "frozen better"
    if abs(d_s10) <= se_s10 and abs(d_s7) <= se_s7:
        return "frozen matches"
    return "mixed"


def convergence(manifest_path: Path, max_epochs: int = 16) -> Dict[str, object]:
    """Selected stage-1 epoch (1-based) and whether early stopping ended stage 1.

    The manifest history holds one stage-1 record per training epoch plus a final one
    from the threshold-calibration ``validate`` call, so ``len - 1`` epochs were trained.
    """
    member = json.loads(Path(manifest_path).read_text())["training"][0]
    stage1 = [h for h in member["history"] if int(h.get("stage", 1)) == 1]
    epochs_run = max(len(stage1) - 1, 0)
    selected = int(member["best_by_stage"]["stage1"]["epoch"]) + 1
    early_stop = epochs_run < max_epochs
    return {
        "epochs_run": epochs_run,
        "selected_epoch": selected,
        "early_stop_fired": early_stop,
        "converged": not (selected >= max_epochs and not early_stop),
        "stage2_present": any(int(h.get("stage", 1)) == 2 for h in member["history"]),
    }


def verdicts(results_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for comparison, frozen, tuned, stem in COMPARISONS:
        path = results_dir / f"{stem}.csv"
        if not path.is_file():
            continue
        table = pd.read_csv(path).set_index(["group", "view"])
        s10, s7, s10o = table.loc[(frozen, "S10+")], table.loc[(frozen, "S7")], table.loc[(frozen, "S10")]
        for kind, ch, au in (("seed mean", "d_challenge", "d_auroc"), ("ensemble", "d_ens_challenge", "d_ens_auroc")):
            rows.append({
                "comparison": comparison, "frozen": frozen, "fine_tuned": tuned, "kind": kind,
                "d_S10+_auroc": float(s10[au]), "se_S10+_auroc": float(s10[au + "_se"]),
                "d_S7_tpr5": float(s7[ch]), "se_S7_tpr5": float(s7[ch + "_se"]),
                "d_S10_auroc": float(s10o[au]), "se_S10_auroc": float(s10o[au + "_se"]),
                "verdict": classify(float(s10[au]), float(s10[au + "_se"]), float(s7[ch]), float(s7[ch + "_se"])),
            })
    return pd.DataFrame(rows)


def convergence_table(results_dir: Path, max_epochs: int = 16) -> pd.DataFrame:
    rows = []
    for group, runs in FROZEN_RUNS.items():
        for run in runs:
            manifest = results_dir / run / "model" / "chagas_manifest.json"
            row: Dict[str, object] = {"group": group, "run": run}
            if manifest.is_file():
                row.update(convergence(manifest, max_epochs))
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(v: pd.DataFrame, conv: pd.DataFrame, gaps: Optional[pd.DataFrame]) -> str:
    lines = ["# Round 5 verdict (PLAN_R5.md section 3; mechanical)", "",
             "Δ = frozen minus fine-tuned ± paired patient-bootstrap SE (A predictions).  The one-SE "
             "margin is a heuristic, not a test.", "",
             "| comparison | kind | Δ S10+ AUROC | Δ S7 TPR@5% | Δ S10 AUROC (diagnostic) | verdict |",
             "|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        lines.append(f"| {r['frozen']} vs {r['fine_tuned']} ({r['comparison']}) | {r['kind']} | "
                     f"{r['d_S10+_auroc']:+.4f} ± {r['se_S10+_auroc']:.4f} | {r['d_S7_tpr5']:+.4f} ± {r['se_S7_tpr5']:.4f} | "
                     f"{r['d_S10_auroc']:+.4f} ± {r['se_S10_auroc']:.4f} | {r['verdict']} |")
    lines += ["", "## Convergence of the frozen runs (16-epoch cap, patience 3)", "",
              "```", conv.to_string(index=False), "```"]
    if "converged" in conv.columns and not conv["converged"].fillna(True).astype(bool).all():
        lines += ["", "**Qualified:** at least one frozen run selected its last epoch without early stopping: "
                  "not converged within the 16-epoch budget."]
    if gaps is not None:
        lines += ["", "## Length-cue gap (diagnostic)", "", "```", gaps.to_string(index=False), "```"]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--max-epochs", type=int, default=16)
    args = ap.parse_args(argv)
    results = Path(args.results_dir)
    v = verdicts(results)
    conv = convergence_table(results, args.max_epochs)
    gap_path = results / "R5_TABLE_A_gap.csv"
    gaps = pd.read_csv(gap_path) if gap_path.is_file() else None
    md = to_markdown(v, conv, gaps)
    print(md)
    (results / "R5_VERDICT.md").write_text(md)
    v.to_csv(results / "R5_VERDICT.csv", index=False)
    conv.to_csv(results / "R5_CONVERGENCE.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
