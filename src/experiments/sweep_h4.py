"""FULL H4 — the per-feature term: 5 datasets x 5 seeds x lambda_f grid, 100 ep.

EVALUATE (pre-registered): test@lambda_f* >= test@0 on >=3/5 datasets, lambda_f* by VAL
selection (same rule). The moat statement for this term is STRUCTURAL: no MLP surrogate
arm exists — contributions() on an MLP raises NotImplementedError (recorded in the
verdict; the strongest Proposition-1 form). Resume-capable like sweep_h2.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.runner import run_one_seed
from src.experiments.stats import paired_seed_bootstrap_p
from src.metrics.selection import select_lambda
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "sweep_h4"
FIELDS = [
    "dataset", "lambda_f", "seed", "val_macro_auroc", "val_map", "test_macro_auroc",
    "test_map", "effective_rank", "uniformity", "alignment", "run_name",
]


def _cfg(cfg, lambda_f: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create(
        {"name": "scone", "temperature": 0.5, "lambda_c": 0.0,
         "lambda_f": float(lambda_f), "mu": 5e-3, "feat_subsample": 64}
    )
    return run_cfg


def _load_done(csv_path: Path) -> tuple[list[dict], set]:
    if not csv_path.exists():
        return [], set()
    rows = pd.read_csv(csv_path).to_dict("records")
    return rows, {(r["dataset"], float(r["lambda_f"]), int(r["seed"])) for r in rows}


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, done = _load_done(OUT / "h4.csv")
    grid = [float(l) for l in cfg.experiment.lambda_f_grid]
    for dataset in cfg.experiment.datasets:
        for lam in grid:
            for seed in cfg.run.seeds:
                if (dataset, lam, int(seed)) in done:
                    continue
                print(f"[sweep_h4] {dataset} lambda_f={lam} seed={seed} ...", flush=True)
                m = run_one_seed(_cfg(cfg, lam), dataset, seed, "kan")
                m["lambda_f"] = lam
                rows.append(m)
                with open(OUT / "h4.csv", "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
    evaluate(pd.DataFrame(rows), list(cfg.experiment.datasets))


def evaluate(df: pd.DataFrame, datasets: list[str]) -> None:
    sel = select_lambda(df.rename(columns={"lambda_f": "lam"}), lambda_col="lam")
    lines = [
        "# H4 verdict — the per-feature term K+F vs K0",
        "",
        "Moat statement (STRUCTURAL): no MLP surrogate arm exists — contributions() on an",
        "MLP raises NotImplementedError (tests/test_contributions.py, test_moat_raise.py).",
        "",
        "| dataset | lambda_f* | val@l* | test@l* | test@0 | margin | p (paired boot) |",
        "|---|---|---|---|---|---|---|",
    ]
    wins, margins_all = [], []
    for d in datasets:
        s = sel[d]
        lam_star = s["lambda_star"]
        sub = df[df["dataset"] == d]
        at_star = sub[sub["lambda_f"] == lam_star].set_index("seed").sort_index()
        at_zero = sub[sub["lambda_f"] == 0.0].set_index("seed").sort_index()
        margins = (at_star["test_macro_auroc"] - at_zero["test_macro_auroc"]).to_numpy()
        margin = float(margins.mean())
        p = paired_seed_bootstrap_p(margins) if lam_star != 0.0 else 1.0
        margins_all.append(margin)
        if margin >= 0.0:  # H4 criterion is >= (not strict >)
            wins.append(d)
        lines.append(
            f"| {d} | {lam_star:g} | {s['val_at_star']:.4f} | {s['test_at_star']:.4f} "
            f"| {at_zero['test_macro_auroc'].mean():.4f} | {margin:+.4f} | {p:.4f} |"
        )
    passed = len(wins) >= 3
    lines += [
        "",
        f"- K+F >= K0 on TEST at lambda_f* on {len(wins)}/5: {wins} (need >=3)",
        f"- mean margin: {float(np.mean(margins_all)):+.5f}",
        "",
        f"## VERDICT: {'PASS — the per-feature term holds the floor or better' if passed else 'FAIL'}",
    ]
    write_verdict(OUT / "h4_verdict.md", "\n".join(lines) + "\n")
