"""Paired seed-bootstrap utilities for gate verdicts (H2/H3/H4/H5)."""
from __future__ import annotations

import numpy as np


def paired_seed_bootstrap_p(margins: np.ndarray, n_boot: int = 10000, seed: int = 0) -> float:
    """One-sided p for mean(margins) > 0 by resampling seeds with replacement.

    margins: per-seed paired differences (e.g. test@lambda* - test@0), shape (n_seeds,).
    Returns the fraction of bootstrap means <= 0 (small p => the gain is robust).
    """
    margins = np.asarray(margins, dtype=np.float64)
    if margins.ndim != 1 or margins.size < 2:
        raise ValueError(f"need >=2 paired margins, got shape {margins.shape} (R9)")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, margins.size, size=(n_boot, margins.size))
    boot_means = margins[idx].mean(axis=1)
    return float((boot_means <= 0.0).mean())


def pooled_paired_bootstrap_p(
    margins_by_dataset: dict[str, np.ndarray], n_boot: int = 10000, seed: int = 0
) -> float:
    """One-sided p for the POOLED mean of per-dataset paired margins > 0.

    Resamples seeds within each dataset independently, then averages across datasets
    (each dataset weighted equally), per the H3 pre-registration.
    """
    rng = np.random.default_rng(seed)
    names = sorted(margins_by_dataset)
    arrays = [np.asarray(margins_by_dataset[n], dtype=np.float64) for n in names]
    boot = np.zeros(n_boot)
    for arr in arrays:
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        boot += arr[idx].mean(axis=1)
    boot /= len(arrays)
    return float((boot <= 0.0).mean())
