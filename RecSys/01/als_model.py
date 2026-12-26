import argparse
from pathlib import Path

import numpy as np
from implicit.als import AlternatingLeastSquares

from data_utils import load_interactions, write_submission

THR = 0.87
FACTORS = 32
REGULARIZATION = 0.25
ITERATIONS = 120
CONFIDENCE = 400.0

HERE = Path(__file__).resolve().parent


def als_scores(matrix, user_idx, item_idx):
    scores = np.zeros(len(user_idx), dtype=np.float64)
    if matrix.nnz == 0:
        return scores

    model = AlternatingLeastSquares(
        factors=FACTORS,
        regularization=REGULARIZATION,
        iterations=ITERATIONS,
        random_state=42,
        num_threads=2,
    )
    # implicit >= 0.5 expects a user-item matrix, not its transpose.
    model.fit((matrix * CONFIDENCE).tocsr(), show_progress=False)

    # Unknown users/tracks have no learned factors; use a neutral score.
    known = (user_idx >= 0) & (item_idx >= 0)
    scores[known] = np.sum(
        model.user_factors[user_idx[known]] * model.item_factors[item_idx[known]],
        axis=1,
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description="Implicit ALS candidate scoring")
    parser.add_argument("--train", type=Path, default=HERE / "train_sample.csv")
    parser.add_argument("--test", type=Path, default=HERE / "test_sample.csv")
    parser.add_argument("--output", type=Path, default=Path("submission_als.csv"))
    parser.add_argument("--threshold", type=float, default=THR)
    args = parser.parse_args()
    if not np.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    matrix, test, tu, ti = load_interactions(args.train, args.test, args.threshold)
    write_submission(test, als_scores(matrix, tu, ti), args.output)


if __name__ == "__main__":
    main()
