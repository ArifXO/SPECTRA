"""Iterative stratified multi-label split + disjoint asserts.

DEVIATION (R4, logged in Deviations_claude_code.md D1.3): the five benchmark sets ship
no group IDs, so disjointness is enforced at ROW level via skmultilearn
IterativeStratification — the available granularity.

Two-pass protocol: test is held out first, then val is held out of the remainder with
val_frac RESCALED to the remainder (val_frac is a fraction of the FULL dataset).
val is the lambda-SELECTION split (R5), not decoration.

Determinism: IterativeStratification breaks ties via the global numpy RNG (it accepts no
usable random_state under modern sklearn), so we seed np.random before each pass.
"""
from __future__ import annotations

import numpy as np
from skmultilearn.model_selection import IterativeStratification


def assert_disjoint(splits: dict[str, np.ndarray]) -> None:
    """Raise ValueError if any two index sets overlap (R4/R5)."""
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = np.intersect1d(splits[names[i]], splits[names[j]])
            if inter.size:
                raise ValueError(
                    f"R4 violation: splits '{names[i]}' and '{names[j]}' share "
                    f"{inter.size} rows, e.g. {inter[:5].tolist()}"
                )


def _strat_holdout(Y: np.ndarray, frac: float, seed: int):
    """One stratified pass -> (rest_idx, held_idx) with held ~= frac of rows.

    skmultilearn's fold ordering under sample_distribution_per_fold is not contractual,
    so the held set is identified by SIZE (requires frac != 0.5, asserted).
    """
    if not 0.0 < frac < 0.5:
        raise ValueError(f"holdout frac must be in (0, 0.5), got {frac}")
    np.random.seed(seed)
    strat = IterativeStratification(
        n_splits=2, order=1, sample_distribution_per_fold=[frac, 1.0 - frac]
    )
    a, b = next(strat.split(np.zeros((Y.shape[0], 1)), Y))
    target = frac * Y.shape[0]
    rest, held = (a, b) if abs(b.size - target) <= abs(a.size - target) else (b, a)
    return rest, held


def make_splits(Y: np.ndarray, test_frac: float, val_frac: float, seed: int) -> dict[str, np.ndarray]:
    """Row-level stratified train/val/test index sets; raises on overlap or missing rows."""
    n = Y.shape[0]
    rest, test_idx = _strat_holdout(Y, test_frac, seed)
    rest2, val_rel = _strat_holdout(Y[rest], val_frac / (1.0 - test_frac), seed + 1)
    splits = {"train": rest[rest2], "val": rest[val_rel], "test": test_idx}
    assert_disjoint(splits)
    union = np.concatenate(list(splits.values()))
    if union.size != n or np.unique(union).size != n:
        raise ValueError(f"split union covers {np.unique(union).size}/{n} rows (R4)")
    return splits
