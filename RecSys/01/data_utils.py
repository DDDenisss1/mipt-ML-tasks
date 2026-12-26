"""Shared preparation and output for the offline recommenders."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def load_interactions(train_path, test_path, threshold):
    train = pd.read_csv(train_path, dtype={"user": str, "track": str})
    test = pd.read_csv(test_path, dtype={"user": str, "track": str})
    for name, frame, columns in (
        ("train", train, ["user", "track", "time"]),
        ("test", test, ["user", "track"]),
    ):
        if not set(columns).issubset(frame.columns):
            raise ValueError(f"{name} must contain {', '.join(columns)}")
        if frame.empty or frame[columns].isna().any().any():
            raise ValueError(f"{name} is empty or contains missing values")

    time = pd.to_numeric(train["time"], errors="raise")
    if not np.isfinite(time).all() or (time < 0).any():
        raise ValueError("Listening time must be finite and nonnegative")

    users = {u: i for i, u in enumerate(sorted(train["user"].unique()))}
    items = {t: i for i, t in enumerate(sorted(train["track"].unique()))}
    pos = train[time > threshold]
    matrix = csr_matrix(
        (np.ones(len(pos), dtype=np.float32),
         (pos["user"].map(users).to_numpy(dtype=int),
          pos["track"].map(items).to_numpy(dtype=int))),
        shape=(len(users), len(items)),
    )
    matrix.data[:] = 1.0  # Repeated interactions are binary.
    matrix.eliminate_zeros()
    tu = test["user"].map(users).fillna(-1).to_numpy(dtype=int)
    ti = test["track"].map(items).fillna(-1).to_numpy(dtype=int)
    return matrix, test, tu, ti


def write_submission(test, scores, output):
    scores = np.asarray(scores)
    if len(scores) != len(test) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and match the test rows")
    result = test[["user", "track"]].copy()
    result["score"] = scores
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {output}: {len(result)} rows")
