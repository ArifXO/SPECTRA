"""Stage 1: splits pairwise disjoint, cover all rows; injected overlap raises (R4)."""
import numpy as np
import pytest

from src.data_preprocess.split import assert_disjoint, make_splits


def _synthetic_multilabel(n=120, L=5, seed=0):
    rng = np.random.default_rng(seed)
    Y = (rng.random((n, L)) < 0.3).astype(np.float32)
    Y[: 2 * L] = np.tile(np.eye(L, dtype=np.float32), (2, 1))  # every label has positives
    return Y


def test_splits_disjoint_and_complete():
    Y = _synthetic_multilabel()
    splits = make_splits(Y, test_frac=0.2, val_frac=0.2, seed=42)
    assert set(splits) == {"train", "val", "test"}
    assert_disjoint(splits)  # would raise on overlap
    union = np.concatenate(list(splits.values()))
    assert np.unique(union).size == Y.shape[0]
    # held-out fractions roughly honored (iterative stratification is approximate)
    assert abs(splits["test"].size - 0.2 * Y.shape[0]) <= 0.05 * Y.shape[0]
    assert abs(splits["val"].size - 0.2 * Y.shape[0]) <= 0.05 * Y.shape[0]


def test_split_deterministic_for_seed():
    Y = _synthetic_multilabel()
    a = make_splits(Y, test_frac=0.2, val_frac=0.2, seed=42)
    b = make_splits(Y, test_frac=0.2, val_frac=0.2, seed=42)
    for k in a:
        np.testing.assert_array_equal(np.sort(a[k]), np.sort(b[k]))


def test_injected_overlap_raises():
    overlapping = {
        "train": np.array([0, 1, 2, 3]),
        "val": np.array([4, 5]),
        "test": np.array([3, 6]),  # row 3 leaks from train
    }
    with pytest.raises(ValueError, match="R4 violation"):
        assert_disjoint(overlapping)
