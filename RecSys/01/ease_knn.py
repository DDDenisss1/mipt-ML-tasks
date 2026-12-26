import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_utils import load_interactions, write_submission

K = 200
HERE = Path(__file__).resolve().parent


def standardize(x):
    x = np.asarray(x, dtype=np.float64)
    std = x.std()
    if std > 0:
        return (x - x.mean()) / std
    return np.zeros_like(x)


def ease(X, lam):
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("LAM must be positive")
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def item_knn(X, k=K):
    C = (X.T @ X).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    item_freq = np.asarray(X.sum(axis=0)).ravel()
    D = sp.diags(1.0 / np.sqrt(np.maximum(item_freq, 1.0)))
    C = (D @ C @ D).tocsr()

    rows, cols, vals = [], [], []
    for i in range(C.shape[0]):
        start, end = C.indptr[i:i + 2]
        row_cols = C.indices[start:end]
        row_vals = C.data[start:end]
        if len(row_vals) > k:
            idx = np.lexsort((row_cols, -row_vals))[:k]
            row_cols, row_vals = row_cols[idx], row_vals[idx]
        rows.extend([i] * len(row_cols))
        cols.extend(row_cols)
        vals.extend(row_vals)
    return sp.csr_matrix((vals, (rows, cols)), shape=C.shape, dtype=np.float32)


def candidate_scores(X, weights, users, items):
    # Score only requested pairs, avoiding a dense user-by-item score matrix.
    scores = np.zeros(len(users), dtype=np.float64)
    known = np.flatnonzero((users >= 0) & (items >= 0))
    order = known[np.argsort(users[known], kind="stable")]
    boundaries = np.flatnonzero(np.diff(users[order])) + 1
    for idx in np.split(order, boundaries):
        if not len(idx):
            continue
        values = X[users[idx[0]]] @ weights[:, items[idx]]
        if sp.issparse(values):
            values = values.toarray()
        scores[idx] = np.asarray(values).ravel()
    return scores


def load_als_scores(path, test):
    als = pd.read_csv(path, dtype={"user": str, "track": str})
    if not {"user", "track", "score"}.issubset(als.columns):
        raise ValueError("ALS predictions must contain user, track, score")
    if als[["user", "track", "score"]].isna().any().any():
        raise ValueError("ALS predictions contain missing values")
    als["score"] = pd.to_numeric(als["score"], errors="raise")
    if not np.isfinite(als["score"]).all():
        raise ValueError("ALS predictions contain non-finite scores")
    series = als.groupby(["user", "track"], sort=False)["score"].mean()
    values = series.reindex(pd.MultiIndex.from_frame(test[["user", "track"]])).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Test rows have missing or invalid ALS scores")
    return values


def main():
    parser = argparse.ArgumentParser(description="EASE + Item-KNN + optional ALS")
    parser.add_argument("lam", type=float, nargs="?", default=2400.0)
    parser.add_argument("thr", type=float, nargs="?", default=0.87)
    parser.add_argument("alpha", type=float, nargs="?", default=0.15)
    parser.add_argument("beta", type=float, nargs="?", default=0.0)
    parser.add_argument("--train", type=Path, default=HERE / "train_sample.csv")
    parser.add_argument("--test", type=Path, default=HERE / "test_sample.csv")
    parser.add_argument("--als-file", type=Path, default=Path("submission_als.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission_ensemble.csv"))
    args = parser.parse_args()
    if not np.isfinite(args.thr):
        parser.error("THR must be finite")
    if not 0 <= args.alpha <= 1 or not 0 <= args.beta <= 1:
        parser.error("ALPHA and BETA must be between 0 and 1")

    X, test, tu, ti = load_interactions(args.train, args.test, args.thr)
    print(f"Training EASE: LAM={args.lam}, THR={args.thr}")
    ease_scores = standardize(candidate_scores(X, ease(X, args.lam), tu, ti))
    print(f"Building Item-Item KNN: K={K}")
    knn_scores = standardize(candidate_scores(X, item_knn(X), tu, ti))

    final_scores = (1 - args.alpha) * ease_scores + args.alpha * knn_scores
    if args.beta > 0:
        als = standardize(load_als_scores(args.als_file, test))
        final_scores = (1 - args.beta) * standardize(final_scores) + args.beta * als

    write_submission(test, final_scores, args.output)


if __name__ == "__main__":
    main()
