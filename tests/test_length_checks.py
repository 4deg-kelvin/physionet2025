"""Rank-based length cue, two-level SE and within-patient label pairing
(``experiments/length_rank.py``, ``two_level.py``, ``length_association.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import configurations as C
import length_association as LA
import length_rank as LR
import scoring as S
import two_level as TL


def _negatives(short, long_, mid=(), source="CODE-15%", label=0) -> pd.DataFrame:
    """One record per probability, in the given length groups."""
    p = [*short, *long_, *mid]
    return pd.DataFrame({
        "label": label, "source": source, "prob_filled": p,
        "length_group": ["short"] * len(short) + ["long"] * len(long_) + ["mid"] * len(mid),
    })


# ---------------------------------------------------------------------------
# length-cue AUROC
# ---------------------------------------------------------------------------
def test_length_cue_auroc_counts_pairs_and_half_ties():
    df = _negatives(short=[0.9, 0.5], long_=[0.5, 0.1])
    assert S.length_cue_auroc(df) == pytest.approx((1 + 1 + 0.5 + 1) / 4)
    assert S.length_cue_auroc(_negatives([0.1, 0.2], [0.8, 0.9])) == 0.0


def test_length_cue_auroc_ignores_positives_other_sources_and_mid_lengths():
    base = _negatives([0.6, 0.4], [0.5, 0.3])
    extra = pd.concat([base, _negatives([0.0], [1.0], label=1), _negatives([0.0], [1.0], source="PTB-XL"),
                       _negatives([], [], mid=[0.99])], ignore_index=True)
    assert S.length_cue_auroc(extra) == S.length_cue_auroc(base) == 0.75


def test_length_cue_auroc_is_scale_free_where_the_gap_is_not():
    """Compressing the probabilities, as the ranking loss does, shrinks the gap only."""
    rng = np.random.default_rng(0)
    df = _negatives(rng.uniform(0.3, 1.0, 200), rng.uniform(0.0, 0.7, 200))
    squeezed = df.assign(prob_filled=0.5 + 0.02 * (df["prob_filled"] - 0.5))
    assert S.length_cue_auroc(squeezed) == pytest.approx(S.length_cue_auroc(df))
    assert S.length_cue_gap(squeezed)["gap"] == pytest.approx(0.02 * S.length_cue_gap(df)["gap"])


def test_paper_mw_is_the_fully_fine_tuned_model():
    assert C.CONFIGURATIONS["MW"] == tuple(f"r2_MW_s{s}/alpha1.00" for s in (42, 43, 44))


def test_hard_negative_shares_select_the_highest_scores():
    groups = np.array(["long"] * 500 + ["short"] * 500)
    scores = np.where(groups == "short", 1.0, 0.0) + np.linspace(0, 0.1, 1000)
    shares = LR.hard_negative_shares(scores, groups, np.random.default_rng(0), n_batches=400).set_index("length_group")
    assert shares["share_in_batch"].sum() == pytest.approx(1.0)
    assert shares.loc["short", "share_in_batch"] == pytest.approx(0.5, abs=0.04)
    assert shares.loc["short", "share_selected"] > 0.95


# ---------------------------------------------------------------------------
# two-level SE
# ---------------------------------------------------------------------------
def test_two_level_se_adds_the_variance_of_both_seed_means():
    a, b = [0.1, 0.2, 0.3], [0.5, 0.5, 0.5]
    assert TL.two_level_se(0.0, a, b) == pytest.approx(0.1 / np.sqrt(3))
    assert TL.two_level_se(0.04, a, b) == pytest.approx(np.hypot(0.04, 0.1 / np.sqrt(3)))
    assert TL.two_level_se(0.04, b, b) == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# within-patient pairing
# ---------------------------------------------------------------------------
def _exams(rows) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["patient_id", "length_group", "label"])
    return d.assign(stem=[f"r{i}" for i in range(len(d))])


def test_label_agreement_pairs_each_positive_with_the_patients_other_records():
    d = _exams([
        (1, "short", 1), (1, "short", 1), (1, "short", 0), (1, "long", 0), (1, "long", 1),
        (2, "short", 1), (2, "long", 0),
        (3, "short", 1),                    # a single record makes no pair
        (4, "long", 0), (4, "short", 0),    # no positive record makes no pair
    ])
    t = LA.label_agreement(d).set_index("item")
    # patient 1: two short positives, each with one positive and one negative other short record
    assert tuple(t.loc["agree_short_short", ["k", "n"]]) == (2, 4)
    # patient 1: 2 positives x 2 long records, one of them positive; patient 2: 1 x 1, negative
    assert tuple(t.loc["agree_short_long", ["k", "n"]]) == (2, 5)
    assert tuple(t.loc["agree_long_short", ["k", "n"]]) == (2, 3)
    assert tuple(t.loc["agree_long_long", ["k", "n"]]) == (0, 1)
    assert t.loc["agree_short_long", "value"] == pytest.approx(2 / 5)


def test_relabelling_moves_only_the_hidden_positives():
    d = _exams([(1, "short", 1), (1, "long", 0), (2, "long", 1), (2, "long", 0), (3, "long", 0)])
    hidden = LA.hidden_positive_stems(d)
    assert hidden == {"r1"}  # r3 is a negative of a patient positive on a *long* record and stays negative
    s10 = d[d["length_group"] == "long"].assign(prob_filled=[0.9, 0.8, 0.2, 0.1])
    out = LA.s10_relabelled(s10, hidden)
    assert (out["n_positives"], out["n_hidden"]) == (1, 1)
    assert out["auroc_published"] == pytest.approx(2 / 3)
    assert out["auroc_hidden_excluded"] == out["auroc_hidden_positive"] == out["auroc_hidden_vs_negatives"] == 1.0


def test_mantel_haenszel_ratio_removes_a_confounded_stratum():
    """The label rate is 0.5 in stratum 0 and 0.1 in stratum 1, equal for both formats."""
    def block(stratum, group, n, positives):
        return pd.DataFrame({"stratum": stratum, "length_group": group, "label": [1] * positives + [0] * (n - positives)})

    d = pd.concat([block(0, "short", 100, 50), block(0, "long", 20, 10), block(1, "short", 20, 2), block(1, "long", 100, 10)])
    means = d.groupby("length_group")["label"].mean()
    assert means["short"] / means["long"] > 2
    assert LA.mantel_haenszel_ratio(d, ["stratum"]) == pytest.approx(1.0)
