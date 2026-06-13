"""Val-based lambda* selection — the pre-registered §4.4 protocol.

Per dataset: lambda* = argmax over the committed grid of MEAN VAL macro-AUROC over
seeds; ties break toward the SMALLER lambda. Returns val AND test at lambda* so
selection optimism stays visible. Selecting on test is leakage into the verdict (R5).
"""
from __future__ import annotations

import pandas as pd


def select_lambda(rows: pd.DataFrame, lambda_col: str = "lam") -> dict[str, dict]:
    """rows columns: dataset, <lambda_col>, seed, val_macro_auroc, test_macro_auroc.

    Returns {dataset: {lambda_star, val_at_star, test_at_star, n_seeds}}.
    """
    required = {"dataset", lambda_col, "seed", "val_macro_auroc", "test_macro_auroc"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"select_lambda missing columns: {sorted(missing)} (R9)")

    out: dict[str, dict] = {}
    for dataset, group in rows.groupby("dataset"):
        means = (
            group.groupby(lambda_col)[["val_macro_auroc", "test_macro_auroc"]]
            .mean()
            .reset_index()
            .sort_values(lambda_col)  # ascending: first idxmax hit = smallest lambda
        )
        best = means.loc[means["val_macro_auroc"].idxmax()]
        out[str(dataset)] = {
            "lambda_star": float(best[lambda_col]),
            "val_at_star": float(best["val_macro_auroc"]),
            "test_at_star": float(best["test_macro_auroc"]),
            "n_seeds": int(group["seed"].nunique()),
        }
    return out
