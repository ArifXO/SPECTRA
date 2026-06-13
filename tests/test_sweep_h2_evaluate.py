"""Stage 6: the H2 verdict path runs on synthetic rows (so a long sweep can't crash at
analysis time) and applies the pre-registered criteria correctly."""
import numpy as np
import pandas as pd

from src.experiments import sweep_h2

DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
SEEDS = [42, 1337, 2024, 7, 9001]


def _df(gain: float):
    rng = np.random.default_rng(0)
    rows = []
    for d in DATASETS:
        seed_base = {s: 0.75 + rng.normal(0, 0.002) for s in SEEDS}  # paired across lambdas
        for lam in GRID:
            for seed in SEEDS:
                bump = gain if lam == 1e-2 else 0.0
                rows.append({
                    "dataset": d, "lambda_c": lam, "seed": seed,
                    # val and test get INDEPENDENT noise (they are different splits)
                    "val_macro_auroc": seed_base[seed] + bump + rng.normal(0, 0.0005),
                    "val_map": 0.5,
                    "test_macro_auroc": seed_base[seed] + bump + rng.normal(0, 0.0005),
                    "test_map": 0.5,
                    "effective_rank": 100.0, "uniformity": -1.5, "alignment": 0.2,
                    "run_name": f"x_{d}_{lam}_{seed}",
                })
    return pd.DataFrame(rows)


def test_evaluate_pass_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_h2, "OUT", tmp_path)
    sweep_h2.evaluate(_df(gain=0.02), DATASETS)
    text = (tmp_path / "h2_verdict.md").read_text(encoding="utf-8")
    assert "VERDICT: PASS" in text
    assert "| 0.01 |" in text  # lambda* found at the bump


def test_evaluate_fail_branch_when_zero_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_h2, "OUT", tmp_path)
    sweep_h2.evaluate(_df(gain=-0.02), DATASETS)  # every lambda>0 hurts -> lambda*=0
    text = (tmp_path / "h2_verdict.md").read_text(encoding="utf-8")
    assert "VERDICT: FAIL" in text
