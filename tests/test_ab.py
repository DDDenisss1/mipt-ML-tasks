import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from analyze_ab import (
    METRICS, build_user_level_data, compute_effects, detect_experiment, read_logs,
)
from experiment import Experiments, Treatment

HERE = Path(__file__).resolve().parents[1] / "RecSys" / "02"


def event(user, group, ts, time, message="next"):
    return {"user": user, "timestamp": ts, "time": time, "latency": .01,
            "message": message, "experiments": {"AA": "T1", "HOMEWORK": group}}


def test_hash_assignment():
    experiment = Experiments.HOMEWORK
    assignments = [experiment.assign(i) for i in range(10000)]
    assert assignments == [experiment.assign(i) for i in range(10000)]
    counts = Counter(assignments)
    assert set(counts) == {Treatment.C, Treatment.T1}
    assert .47 < counts[Treatment.C] / 10000 < .53
    # Modern mmh3 requires unsigned seeds, including experiments with negative signed hashes.
    assert Experiments.STICKY_ARTIST.assign(1) in list(Treatment)[:4]
    assert Experiments.CONTEXTUAL.assign(1) in list(Treatment)[:2]


def test_sessionization_and_experiment_selection():
    df = pd.DataFrame([
        event(1, "C", 2, 3, "last"), event(1, "C", 1, 1),
        event(1, "C", 3, 2, "last"), event(1, "C", 4, 100),
        event(2, "T1", 1, 9),
    ])
    user = build_user_level_data(df, detect_experiment(df)).iloc[0]
    assert user["user"] == 1
    assert user["sessions"] == 2
    assert user["time"] == 6
    assert user["mean_time_per_session"] == 3
    assert user["mean_tracks_per_session"] == 1.5
    assert user["mean_request_latency"] == 10


def test_inconsistent_group_rejected():
    df = pd.DataFrame([event(1, "C", 1, 1), event(1, "T1", 2, 2, "last")])
    with pytest.raises(ValueError, match="multiple treatments"):
        build_user_level_data(df, "HOMEWORK")


def test_missing_and_incomplete_sessions():
    with pytest.raises(ValueError, match="HOMEWORK"):
        detect_experiment(pd.DataFrame({"experiments": [{"AA": "C"}]}))
    with pytest.raises(ValueError, match="No completed sessions"):
        build_user_level_data(pd.DataFrame([event(1, "C", 1, 2)]), "HOMEWORK")


def metrics(control, treatment):
    return pd.DataFrame([dict(treatment=group, **{m: v for m in METRICS})
                         for group, values in [("C", control), ("T1", treatment)]
                         for v in values])


@pytest.mark.parametrize("control,treatment", [([1, 2, 3, 4], [10, 12, 11, 13]),
                                             ([1, 2, 3, 4], [2, 3, 4, 5])])
def test_welch_ci_matches_scipy(control, treatment):
    effect = compute_effects(metrics(control, treatment))[0]
    reference = ttest_ind(treatment, control, equal_var=False)
    ci = reference.confidence_interval()
    assert np.isclose(effect["lower_abs"], ci.low)
    assert np.isclose(effect["upper_abs"], ci.high)
    assert effect["significant"] == (reference.pvalue < .05)


def test_degenerate_intervals_and_zero_control():
    effect = compute_effects(metrics([0, 0], [3, 3]))[0]
    assert effect["effect_abs"] == 3
    assert effect["effect_pct"] is None
    assert effect["significant"] is None
    assert effect["lower_abs"] is None
    effect = compute_effects(metrics([0, 0, 0], [1, 2, 3]))[0]
    assert effect["effect_pct"] is None
    assert effect["lower_abs"] is not None
    assert compute_effects(metrics([1], [2, 3]))[0]["significant"] is None
    with pytest.raises(ValueError, match="Control"):
        compute_effects(metrics([], [2, 3]))


def test_read_all_nested_and_root_logs(tmp_path):
    for relative in ("data.json", "a/data.json", "b/c/data.json"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(event(1, "C", 1, 1, "last")) + "\n")
    assert len(read_logs(tmp_path)) == 3


def test_ab_cli(tmp_path):
    out = tmp_path / "result.json"
    subprocess.run([sys.executable, str(HERE / "analyze_ab.py"),
                    "--data", str(HERE / "examples" / "ab"), "--output", str(out)], check=True)
    result = json.loads(out.read_text(), parse_constant=lambda v: pytest.fail(f"Invalid JSON: {v}"))
    assert len(result["all_effects"]) == len(METRICS)
    primary = next(r for r in result["all_effects"] if r["metric"] == "mean_time_per_session")
    assert primary["control_users"] + primary["treatment_users"] == 40
    assert primary["significant"] is True
    assert primary["lower_pct"] > 0


def test_wrong_treatment_rejected():
    df = pd.DataFrame([event(1, "T2", 1, 2, "last")])
    with pytest.raises(ValueError, match="C and T1"):
        build_user_level_data(df, "HOMEWORK")
