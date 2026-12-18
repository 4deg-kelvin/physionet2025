"""Round 5 (PLAN_R5.md): the frozen-to-convergence comparator configs, the mechanical
verdict, and the short-record scoring helper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from chagas.config import ExperimentCfg

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "experiments" / "configs"


def _diff(a, b):
    a, b = a.to_dict(), b.to_dict()
    out = {}
    for key in a:
        if isinstance(a[key], dict):
            out.update({(key, k): (a[key][k], b[key].get(k)) for k in a[key] if a[key][k] != b[key].get(k)})
        elif a[key] != b[key]:
            out[key] = (a[key], b[key])
    return out


@pytest.mark.parametrize("variant, ref", [("F1", "r3_W1"), ("F1R", "r3_W1R")])
def test_r5_configs_differ_from_round_three_only_in_stage_two(variant, ref):
    for seed in (42, 43, 44):
        ft = ExperimentCfg.from_yaml(CONFIGS / "r3" / f"{ref}_s{seed}.yaml")
        frozen = ExperimentCfg.from_yaml(CONFIGS / "r5" / f"r5_{variant}_s{seed}.yaml")
        diff = _diff(ft, frozen)
        assert set(diff) == {"name", "description", ("train", "two_stage"), ("train", "stage1_max_steps")}, diff
        assert diff[("train", "two_stage")] == (True, False)
        assert diff[("train", "stage1_max_steps")] == (2000, 0)
        t = frozen.train
        assert (t.max_epochs, t.stage1_lr, t.early_stop_patience, t.monitor, t.max_hours, t.ensemble_members) == (
            16, 2e-4, 3, "val_challenge_s7", 71.0, 1)


def test_r5_names_batch_script_and_smoke():
    import make_configs

    names = [name for name, _cfg in make_configs.r5_configs()]
    assert names == [f"r5_{v}_s{s}" for v in ("F1", "F1R") for s in (42, 43, 44)]
    assert sorted(p.stem for p in (CONFIGS / "r5").glob("*.yaml")) == sorted(names)
    batch = (REPO / "experiments" / "batch_r5.sh").read_text()
    assert batch.split("CONFIGS=(", 1)[1].split(")", 1)[0].split() == names
    assert "#SBATCH --array=0-5%4" in batch
    smoke = ExperimentCfg.from_yaml(CONFIGS / "r5_smoke.yaml")
    assert smoke.train.two_stage is False and smoke.train.max_epochs == 2
    assert smoke.train.val_protocol == "fixed" and smoke.preprocess.window_mode == "multi"


@pytest.mark.parametrize(
    "d10, d7, verdict",
    [
        (-0.020, 0.000, "fine-tuning better"),   # fine-tuned ahead on S10+ by 2 SE, S7 flat
        (0.000, -0.012, "fine-tuning better"),   # ahead on S7 by 2 SE, S10+ flat
        (-0.020, 0.012, "mixed"),                # ahead on S10+, behind on S7
        (0.005, -0.003, "frozen matches"),
        (0.020, 0.000, "frozen better"),
        (0.000, 0.012, "frozen better"),
        (0.020, -0.012, "mixed"),
    ],
)
def test_r5_verdict_classification(d10, d7, verdict):
    import r5_verdict

    assert r5_verdict.classify(d10, 0.010, d7, 0.006) == verdict


def _manifest(tmp_path, n_epochs, best):
    history = [{"stage": 1, "epoch": e, "global_step": 100 * (e + 1)} for e in range(n_epochs)]
    history.append({"stage": 1, "epoch": n_epochs, "global_step": 100 * n_epochs})  # final validate
    path = tmp_path / f"m{n_epochs}_{best}.json"
    path.write_text(json.dumps({"training": [{"history": history,
                                              "best_by_stage": {"stage1": {"epoch": best}}}]}))
    return path


def test_r5_convergence_from_the_manifest(tmp_path):
    import r5_verdict

    stopped = r5_verdict.convergence(_manifest(tmp_path, 7, 3))
    assert stopped == {"epochs_run": 7, "selected_epoch": 4, "early_stop_fired": True,
                       "converged": True, "stage2_present": False}
    capped = r5_verdict.convergence(_manifest(tmp_path, 16, 15))
    assert capped["selected_epoch"] == 16 and not capped["early_stop_fired"] and not capped["converged"]
    assert r5_verdict.convergence(_manifest(tmp_path, 16, 9))["converged"]


def test_short_records_removal_is_paired_and_exact():
    import scoring as S
    from short_records import paired_scores

    rng = np.random.default_rng(0)
    n = 500
    y = (rng.random(n) < 0.1).astype(float)
    p = y * 0.7 + rng.normal(0, 0.5, n)
    keep = rng.random(n) > 0.1
    pch, pau, bch, bau = paired_scores(y, [(p, np.ones(n, bool)), (p, keep), (p, np.ones(n, bool))], None, 100, 1)
    assert np.array_equal(bch[0], bch[2]) and np.array_equal(bau[0], bau[2])
    from chagas.metrics import challenge_score, compute_auc

    assert pch[0] == pytest.approx(challenge_score(y, p)) and pau[0] == pytest.approx(compute_auc(y, p)[0])
    assert pch[1] == pytest.approx(challenge_score(y[keep], p[keep]))
    assert pau[1] == pytest.approx(compute_auc(y[keep], p[keep])[0])
    # Same resamples as scoring.bootstrap_metrics for the unrestricted variant.
    ch, au = S.bootstrap_metrics(y, [p], 100, 1)
    assert np.allclose(ch[0], bch[0]) and np.allclose(au[0], bau[0])
