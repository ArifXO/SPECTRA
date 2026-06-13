"""Stage 3: selection returns the VAL winner even when the TEST argmax differs (R5)."""
import pandas as pd
import pytest

from src.metrics.selection import select_lambda


def _rows():
    # lambda 0.01 wins on VAL; lambda 0.1 wins on TEST -> the function must pick 0.01
    rows = []
    for seed in (1, 2):
        rows += [
            {"dataset": "synth", "lam": 0.0,  "seed": seed, "val_macro_auroc": 0.70, "test_macro_auroc": 0.70},
            {"dataset": "synth", "lam": 0.01, "seed": seed, "val_macro_auroc": 0.80, "test_macro_auroc": 0.72},
            {"dataset": "synth", "lam": 0.1,  "seed": seed, "val_macro_auroc": 0.75, "test_macro_auroc": 0.90},
        ]
    return pd.DataFrame(rows)


def test_selection_picks_val_winner_not_test_winner():
    sel = select_lambda(_rows())
    assert sel["synth"]["lambda_star"] == 0.01
    assert sel["synth"]["val_at_star"] == pytest.approx(0.80)
    assert sel["synth"]["test_at_star"] == pytest.approx(0.72)  # test REPORTED at val winner


def test_tie_breaks_toward_smaller_lambda():
    df = _rows()
    df.loc[df["lam"] == 0.1, "val_macro_auroc"] = 0.80  # tie with 0.01 on VAL
    sel = select_lambda(df)
    assert sel["synth"]["lambda_star"] == 0.01


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        select_lambda(pd.DataFrame([{"dataset": "x", "lam": 0.0}]))
