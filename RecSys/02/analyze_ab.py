import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as ss

LABEL_CONTROL = "C"
METRICS = [
    "time",
    "sessions",
    "mean_request_latency",
    "mean_tracks_per_session",
    "mean_time_per_session",
]


def read_logs(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.rglob("data.json"))
    if not paths:
        raise FileNotFoundError(f"Не найдено data.json в {data_dir}")
    return pd.concat(
        [pd.read_json(p, lines=True, convert_dates=False) for p in paths],
        ignore_index=True,
    )


def detect_experiment(df: pd.DataFrame) -> str:
    if "experiments" not in df or not any(
        isinstance(e, dict) and "HOMEWORK" in e for e in df["experiments"]
    ):
        raise ValueError("Эксперимент HOMEWORK отсутствует в логах")
    return "HOMEWORK"


def sessionize(user_data):
    # Незавершённый хвост без события last не входит в сессионные метрики.
    sessions = []
    tracks = listening_time = latency = 0
    for row in user_data.sort_values("timestamp", kind="stable").itertuples():
        tracks += 1
        listening_time += row.time
        latency += row.latency * 1000
        if row.message == "last":
            sessions.append((tracks, listening_time, latency))
            tracks = listening_time = latency = 0
    return sessions


def build_user_level_data(df: pd.DataFrame, experiment: str) -> pd.DataFrame:
    columns = {"user", "timestamp", "time", "latency", "message", "experiments"}
    if not columns.issubset(df.columns):
        raise ValueError(f"Missing log columns: {sorted(columns - set(df.columns))}")
    df = df.copy()
    df["treatment"] = df["experiments"].map(
        lambda e: e.get(experiment) if isinstance(e, dict) else None
    )
    df = df.dropna(subset=["treatment"])
    df = df[df["message"].isin(["next", "last"])].copy()
    if experiment == "HOMEWORK" and not df["treatment"].isin(["C", "T1"]).all():
        raise ValueError("HOMEWORK expects only C and T1 treatments")
    if df["user"].isna().any():
        raise ValueError("Missing user id in experiment logs")
    if (df.groupby("user")["treatment"].nunique() > 1).any():
        raise ValueError("A user belongs to multiple treatments")
    for col in ("time", "latency", "timestamp"):
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f"Invalid value in {col}")

    rows = []
    for (user, treatment), events in df.groupby(["user", "treatment"]):
        sessions = sessionize(events)
        if not sessions:
            continue
        tracks, total_time, latency = np.asarray(sessions).sum(axis=0)
        count = len(sessions)
        rows.append({
            "user": user,
            "treatment": treatment,
            "time": total_time,
            "sessions": count,
            "mean_request_latency": latency / tracks,
            "mean_tracks_per_session": tracks / count,
            "mean_time_per_session": total_time / count,
        })
    if not rows:
        raise ValueError("No completed sessions in experiment logs")
    return pd.DataFrame(rows)


def _ci(n0, n1, s2_0, s2_1, alpha=0.05):
    # Welch-Satterthwaite: both groups need at least two users, and
    # a nonzero estimated standard error.
    if min(n0, n1) < 2:
        return None
    v0, v1 = s2_0 / n0, s2_1 / n1
    variance = v0 + v1
    if not np.isfinite(variance) or variance <= 0:
        return None
    dof = variance ** 2 / (v0 ** 2 / (n0 - 1) + v1 ** 2 / (n1 - 1))
    return float(ss.t.ppf(1 - alpha / 2, dof) * np.sqrt(variance))


def compute_effects(user_metrics: pd.DataFrame) -> list:
    agg = user_metrics.groupby("treatment")[METRICS].agg(["count", "mean", "var"])
    if LABEL_CONTROL not in agg.index or len(agg) < 2:
        raise ValueError("Control and at least one treatment are required")
    ctrl = agg.loc[LABEL_CONTROL]
    effects = []
    for treatment, row in agg.iterrows():
        if treatment == LABEL_CONTROL:
            continue
        for metric in METRICS:
            c_mean = float(ctrl[metric]["mean"])
            t_mean = float(row[metric]["mean"])
            n0, n1 = int(ctrl[metric]["count"]), int(row[metric]["count"])
            effect = t_mean - c_mean
            half_width = _ci(n0, n1, ctrl[metric]["var"], row[metric]["var"])
            lower = effect - half_width if half_width is not None else None
            upper = effect + half_width if half_width is not None else None

            def pct(value):
                # Relative change is undefined when the control mean is zero.
                return round(value / c_mean * 100, 2) if c_mean and value is not None else None

            effects.append({
                "treatment": treatment,
                "metric": metric,
                "control_users": n0,
                "treatment_users": n1,
                "control_mean": round(c_mean, 4),
                "treatment_mean": round(t_mean, 4),
                "effect_abs": effect,
                "lower_abs": lower,
                "upper_abs": upper,
                "effect_pct": pct(effect),
                "lower_pct": pct(lower),
                "upper_pct": pct(upper),
                "significant": (bool(lower > 0 or upper < 0)
                                if half_width is not None else None),
            })
    return effects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_logs(args.data)
    experiment = detect_experiment(df)
    user_metrics = build_user_level_data(df, experiment)
    effects = compute_effects(user_metrics)

    print(pd.DataFrame(effects)[[
        "treatment", "metric", "effect_pct", "lower_pct", "upper_pct",
        "control_mean", "treatment_mean", "significant",
    ]].sort_values(["metric", "treatment"]).to_string(index=False))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump({"all_effects": effects}, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
