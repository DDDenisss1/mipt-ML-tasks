import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from als_model import als_scores
from data_utils import load_interactions
from ease_knn import candidate_scores, ease, item_knn, load_als_scores, standardize

HERE = Path(__file__).resolve().parents[1] / "RecSys" / "01"


def test_binary_matrix_and_unknown_pairs():
    X, test, tu, ti = load_interactions(
        HERE / "train_sample.csv", HERE / "test_sample.csv", 0.87
    )
    assert X.shape == (8, 12)
    assert set(X.data) == {1}
    assert X.nnz == 32
    assert tu[-3] == -1 and ti[-2] == -1
    assert len(test) == 35


def test_ease_and_knn_candidate_scoring():
    X = csr_matrix([[1., 1., 0., 0.], [0., 1., 1., 0.], [1., 0., 1., 0.]])
    users, items = np.array([2, 0, -1, 0, 1]), np.array([2, 3, 1, 2, -1])
    for weights in (ease(X, 2), item_knn(X, 1)):
        assert np.allclose(weights.diagonal(), 0)
        dense = X @ weights
        if hasattr(dense, "toarray"):
            dense = dense.toarray()
        expected = [dense[2, 2], dense[0, 3], 0, dense[0, 2], 0]
        assert np.allclose(candidate_scores(X, weights, users, items), expected)
    assert np.all(item_knn(X, 1).getnnz(axis=1) <= 1)
    with pytest.raises(ValueError, match="positive"):
        ease(X, 0)


def test_als_known_unknown_and_empty():
    X = csr_matrix(np.array([[1., 0., 1.], [0., 1., 1.]], dtype=np.float32))
    users, items = np.array([0, 1, -1, 0]), np.array([0, 1, 2, -1])
    scores = als_scores(X, users, items)
    assert np.isfinite(scores).all()
    assert (scores[:2] > 0).all()
    assert np.array_equal(scores[2:], [0, 0])
    assert np.array_equal(als_scores(X * 0, users, items), np.zeros(4))


def test_standardization_and_als_alignment(tmp_path):
    assert np.array_equal(standardize([3, 3]), [0, 0])
    assert np.isclose(standardize([1, 3]).mean(), 0)
    test = pd.DataFrame({"user": ["u", "v", "u"], "track": ["1", "2", "1"]})
    als = tmp_path / "als.csv"
    als.write_text("user,track,score\nv,2,7\nu,1,1\nu,1,3\n")
    assert np.array_equal(load_als_scores(als, test), [2, 7, 2])
    als.write_text("user,track,score\nv,2,7\n")
    with pytest.raises(ValueError, match="missing"):
        load_als_scores(als, test)


def test_reject_invalid_input(tmp_path):
    train = tmp_path / "train.csv"
    train.write_text("user,track,time\nu,1,-1\n")
    with pytest.raises(ValueError, match="nonnegative"):
        load_interactions(train, HERE / "test_sample.csv", .87)


@pytest.mark.parametrize("beta", [0, .1])
def test_offline_cli(tmp_path, beta):
    als, result = tmp_path / "als.csv", tmp_path / "result.csv"
    if beta:
        subprocess.run([sys.executable, str(HERE / "als_model.py"), "--output", str(als)], check=True)
    subprocess.run([sys.executable, str(HERE / "ease_knn.py"), "2400", ".87", ".15", str(beta),
                    "--als-file", str(als), "--output", str(result)], check=True)
    pred = pd.read_csv(result)
    test = pd.read_csv(HERE / "test_sample.csv")
    pd.testing.assert_frame_equal(pred[["user", "track"]], test)
    assert np.isfinite(pred.score).all()
    assert pred.score.nunique() > 1
    if beta:
        sample = pd.read_csv(HERE / "submission_sample.csv")
        pd.testing.assert_frame_equal(sample[["user", "track"]], test)
        assert np.isfinite(sample.score).all()
        # Floating-point scores may differ slightly across BLAS implementations.
        assert pred.iloc[0].score == pytest.approx(pred.iloc[-1].score)
