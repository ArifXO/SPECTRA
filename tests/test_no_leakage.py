"""Stage 1: the scaler is fit on TRAIN ONLY — val/test stats never influence it (R5)."""
import numpy as np

from src.data_preprocess.scale import fit_transform_splits


def test_scaler_stats_are_train_only():
    rng = np.random.default_rng(0)
    X_train = rng.normal(0.0, 1.0, (200, 7)).astype(np.float32)
    X_val = rng.normal(100.0, 5.0, (50, 7)).astype(np.float32)   # wildly shifted
    X_test = rng.normal(-50.0, 9.0, (50, 7)).astype(np.float32)  # wildly shifted

    Xtr, Xva, Xte, scaler = fit_transform_splits(X_train, X_val, X_test)

    # scaler parameters equal TRAIN statistics exactly — no val/test influence
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scaler.scale_, X_train.std(axis=0), rtol=1e-4, atol=1e-4)

    # train is standardized; the val/test shifts remain visible (not normalized away)
    np.testing.assert_allclose(Xtr.mean(axis=0), 0.0, atol=1e-4)
    assert Xva.mean() > 50.0
    assert Xte.mean() < -25.0

    # outputs stay float32
    assert Xtr.dtype == Xva.dtype == Xte.dtype == np.float32
