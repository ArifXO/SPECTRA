"""TRAIN-only StandardScaler (R5: the scaler must never see val/test rows)."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_transform_splits(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    """Fit on TRAIN ONLY; apply to val/test. Returns (Xtr, Xva, Xte, scaler)."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train).astype(np.float32)
    Xva = scaler.transform(X_val).astype(np.float32)
    Xte = scaler.transform(X_test).astype(np.float32)
    return Xtr, Xva, Xte, scaler
