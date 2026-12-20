#!/usr/bin/env python
"""Where does the length-label association of CODE-15% come from?  Public metadata and waveforms.

Inputs: the public CODE-15% exam table (``code15_exams.csv``), the Challenge label of every
record (the split CSV), ``record_durations.csv``, saved held-out predictions, and for the
last check 800 held-out waveforms.  "Short" is < 7.5 s and "long" >= 9.9 s.

``LENGTH_ASSOCIATION_formats.csv``  description of CODE-15% by record length
``LENGTH_ASSOCIATION.csv``          one ``item, value, k, n`` row per number:
    * the prevalence ratio short / long, crude and Mantel-Haenszel-pooled over strata, and
      the odds ratio of a short record in a logistic model with the other metadata;
    * label agreement within patients: given a positive record, the share of the *other*
      records of that patient that are positive, by the two formats (``agree_*``);
    * S10 negatives of patients labelled positive on a short record ("hidden positives");
    * AUROCs separating short from long negatives by two signal properties
``LENGTH_ASSOCIATION_s10.csv``      S10 AUROC per run with the hidden positives counted as
    negatives (as published), left out, and counted as positives.  Every other S10 record
    keeps its label in all three, so the third moves exactly those records between classes
``LENGTH_ASSOCIATION_signal.csv``   the waveform sample, one row per record

    python experiments/length_association.py          # batch_r5_checks.sh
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
from aggregate import load_run  # noqa: E402
from chagas.metrics import compute_auc  # noqa: E402
from configurations import CONFIGURATIONS  # noqa: E402

RESULTS = EXPERIMENTS_DIR / "results"
CODE15_EXAMS = REPO_ROOT / "code15_exams.csv"
CODE15_FS = 400.0

#: Configurations whose S10 AUROC is recomputed (those compared in sections 3.2 and 3.3).
S10_CONFIGS = ("B0", "M1", "W1", "MW", "B0p", "W1p", "W1R", "W1S", "F1", "F1R", "entry")
N_WAVEFORMS = 400
WAVEFORM_SEED = 0


def load_code15(split_csv: Path = S.DEFAULT_SPLIT) -> pd.DataFrame:
    """Every CODE-15% record: label, path, split, duration, length group and exam metadata."""
    split = pd.read_csv(split_csv, dtype={"stem": str})
    records = S.attach_durations(split[split["source"].str.startswith("CODE")], S.load_durations())
    exams = pd.read_csv(CODE15_EXAMS)
    exams["stem"] = exams["exam_id"].astype(str)
    out = records.merge(exams, on="stem", how="left", validate="one_to_one")
    if out["patient_id"].isna().any():
        raise ValueError("CODE-15% records without a row in the exam table")
    return out


def describe_formats(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("length_group")
    return pd.DataFrame({
        "records": g.size(), "positive_pct": 100 * g["label"].mean(), "age_mean": g["age"].mean(),
        "male_pct": 100 * g["is_male"].mean(), "rbbb_pct": 100 * g["RBBB"].mean(),
        "normal_pct": 100 * g["normal_ecg"].mean(),
    }).reset_index()


def mantel_haenszel_ratio(d: pd.DataFrame, strata: Sequence[str]) -> float:
    """Mantel-Haenszel risk ratio of a positive label, short against long records, over ``strata``."""
    cell = d.groupby([*strata, "length_group"])["label"].agg(["size", "sum"]).unstack(fill_value=0)
    n1, n0 = cell[("size", "short")], cell[("size", "long")]
    a, c = cell[("sum", "short")], cell[("sum", "long")]
    n = n1 + n0
    both = (n1 > 0) & (n0 > 0)
    return float((a * n0 / n)[both].sum() / (c * n1 / n)[both].sum())


def short_odds_ratio(d: pd.DataFrame) -> float:
    """Odds ratio of a short record for a positive label, adjusted for the public metadata."""
    import statsmodels.api as sm

    x = d[["age", "is_male", "RBBB", "AF", "normal_ecg"]].astype(float)
    x["exam_rank"] = d["exam_id"].rank(pct=True)
    x["short"] = (d["length_group"] == "short").astype(float)
    fit = sm.Logit(d["label"].astype(float), sm.add_constant(x)).fit(disp=0)
    return float(np.exp(fit.params["short"]))


def label_agreement(d: pd.DataFrame) -> pd.DataFrame:
    """Within-patient pairing: for each positive record, the patient's *other* records.

    Row ``agree_<from>_<to>``: over ordered pairs (a positive ``from`` record, another record
    of the same patient in format ``to``), ``k`` of ``n`` second records are positive.
    """
    c = d.groupby(["patient_id", "length_group"])["label"].agg(["size", "sum"]).unstack(fill_value=0)
    rows = []
    for first in ("short", "long"):
        for second in ("short", "long"):
            same = int(first == second)  # the positive record is not paired with itself
            positives = c[("sum", first)]
            k = int((positives * (c[("sum", second)] - same)).sum())
            n = int((positives * (c[("size", second)] - same)).sum())
            rows.append({"item": f"agree_{first}_{second}", "value": k / n, "k": k, "n": n})
    return pd.DataFrame(rows)


def hidden_positive_stems(d: pd.DataFrame) -> set:
    """Long records labelled negative whose patient is labelled positive on a short record."""
    short_positive = set(d.loc[(d["length_group"] == "short") & (d["label"] == 1), "patient_id"])
    hidden = (d["length_group"] == "long") & (d["label"] == 0) & d["patient_id"].isin(short_positive)
    return set(d.loc[hidden, "stem"])


def s10_relabelled(s10: pd.DataFrame, hidden_stems: set) -> Dict[str, float]:
    """S10 AUROCs of one run under the three treatments of the hidden positives (module docstring)."""
    p = s10["prob_filled"].to_numpy(dtype=float)
    y = s10["label"].to_numpy(dtype=float)
    hidden = s10["stem"].isin(hidden_stems).to_numpy()
    rest = y == 0
    rest[hidden] = False
    return {
        "n_positives": int(y.sum()), "n_hidden": int(hidden.sum()),
        "auroc_published": compute_auc(y, p)[0],
        "auroc_hidden_excluded": compute_auc(y[~hidden], p[~hidden])[0],
        "auroc_hidden_positive": compute_auc(np.where(hidden, 1.0, y), p)[0],
        "auroc_hidden_vs_negatives": compute_auc(hidden[hidden | rest].astype(float), p[hidden | rest])[0],
    }


def waveform_sample(d: pd.DataFrame) -> pd.DataFrame:
    """Lead-II amplitude and share of power above 40 Hz of held-out negatives, per format."""
    from scipy.io import loadmat
    from scipy.signal import welch

    negatives = d[(d["split"] == "test") & (d["label"] == 0)].sort_values("stem")
    rng = np.random.default_rng(WAVEFORM_SEED)
    rows: List[Dict[str, object]] = []
    for group, seconds in (("short", 7.335), ("long", 10.24)):
        pool = negatives[negatives["duration_s"].round(3) == seconds]
        for path in rng.choice(pool["path"].to_numpy(), N_WAVEFORMS, replace=False):
            lead = loadmat(path + ".mat")["val"][1].astype(float)  # lead II, analogue-to-digital units
            f, power = welch(lead, fs=CODE15_FS, nperseg=1024)
            rows.append({"stem": Path(path).name, "length_group": group, "sd_lead_ii": lead.std(),
                         "power_share_above_40hz": power[f > 40].sum() / power[f >= 0.5].sum()})
    return pd.DataFrame(rows)


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    out = args.results_dir

    d = load_code15()
    formats = describe_formats(d)
    formats.to_csv(out / "LENGTH_ASSOCIATION_formats.csv", index=False)

    two = d[d["length_group"].isin(["short", "long"])].copy()
    two["age_band"] = (two["age"] // 10).clip(upper=9)
    two["exam_quantile"] = pd.qcut(two["exam_id"], 50, labels=False)
    prevalence = two.groupby("length_group")["label"].mean()
    items = [
        {"item": "ratio_crude", "value": prevalence["short"] / prevalence["long"]},
        {"item": "ratio_age_sex", "value": mantel_haenszel_ratio(two, ["age_band", "is_male"])},
        {"item": "ratio_exam_id", "value": mantel_haenszel_ratio(two, ["exam_quantile"])},
        {"item": "odds_ratio_adjusted", "value": short_odds_ratio(two)},
    ]

    hidden = hidden_positive_stems(two)
    durations = S.load_durations()
    s10_rows = []
    for config in S10_CONFIGS:
        for run in CONFIGURATIONS[config]:
            pred = load_run(out, run, "A", durations)
            s10_rows.append({"config": config, "run": run, **s10_relabelled(pred[S.view_mask(pred, "S10")], hidden)})
    s10 = pd.DataFrame(s10_rows)
    s10.to_csv(out / "LENGTH_ASSOCIATION_s10.csv", index=False)
    items.append({"item": "hidden_positives_s10", "value": s10["n_hidden"].iloc[0]})

    signal = waveform_sample(d)
    signal.to_csv(out / "LENGTH_ASSOCIATION_signal.csv", index=False)
    is_short = (signal["length_group"] == "short").to_numpy(dtype=float)
    items.append({"item": "auroc_power_above_40hz", "value": compute_auc(is_short, signal["power_share_above_40hz"])[0]})
    for group, sd in signal.groupby("length_group")["sd_lead_ii"].median().items():
        items.append({"item": f"median_sd_lead_ii_{group}", "value": sd})

    table = pd.concat([pd.DataFrame(items), label_agreement(two)], ignore_index=True)
    table.to_csv(out / "LENGTH_ASSOCIATION.csv", index=False)
    print(formats.round(2).to_string(index=False))
    print(table.round(4).to_string(index=False))
    print(s10.groupby("config", sort=False).mean(numeric_only=True).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
