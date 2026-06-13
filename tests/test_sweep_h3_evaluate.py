"""Stage 7: the H3 verdict path runs on synthetic rows and detects both branches."""
import numpy as np
import pandas as pd
import pytest

from src.experiments import sweep_h3

DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]
LAM_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
WD_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _kan_df(kan_gain: float):
    rng = np.random.default_rng(1)
    rows = []
    for d in DATASETS:
        base = {s: 0.78 + rng.normal(0, 0.002) for s in SEEDS}
        for lam in LAM_GRID:
            bump = kan_gain if lam == 1e-2 else 0.0
            for s in SEEDS:
                rows.append({
                    "dataset": d, "lambda_c": lam, "seed": s,
                    "val_macro_auroc": base[s] + bump + rng.normal(0, 0.0005),
                    "test_macro_auroc": base[s] + bump + rng.normal(0, 0.0005),
                    "effective_rank": 50.0, "uniformity": -2.0, "alignment": 0.2,
                    "run_name": f"k_{d}_{lam}_{s}",
                })
    return pd.DataFrame(rows)


def _mlp_df(mlp_gain: float):
    rng = np.random.default_rng(2)
    rows = []
    for d in DATASETS:
        base = {s: 0.76 + rng.normal(0, 0.002) for s in SEEDS}
        for wd in [0.0, *WD_GRID]:
            bump = mlp_gain if wd == 1e-2 else 0.0
            for s in SEEDS:
                rows.append({
                    "dataset": d, "delta_wd": wd, "seed": s,
                    "val_macro_auroc": base[s] + bump + rng.normal(0, 0.0005),
                    "test_macro_auroc": base[s] + bump + rng.normal(0, 0.0005),
                    "effective_rank": 50.0, "run_name": f"m_{d}_{wd}_{s}", "source": "fresh",
                })
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "kan_gain,mlp_gain,expect",
    [(0.02, 0.0, "VERDICT: PASS"), (0.01, 0.012, "VERDICT: FAIL")],
)
def test_evaluate_branches(tmp_path, monkeypatch, kan_gain, mlp_gain, expect):
    h2_csv = tmp_path / "h2.csv"
    _kan_df(kan_gain).to_csv(h2_csv, index=False)
    monkeypatch.setattr(sweep_h3, "OUT", tmp_path)
    monkeypatch.setattr(sweep_h3, "H2_CSV", h2_csv)
    sweep_h3.evaluate(_mlp_df(mlp_gain), DATASETS)
    text = (tmp_path / "h3_verdict.md").read_text(encoding="utf-8")
    assert expect in text
