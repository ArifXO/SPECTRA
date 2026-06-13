"""SPEC H2 (de-risk, NOT decisive): 1 seed, yeast + mediamill, lambda_c scan vs K0.

STOP-and-debug ONLY if EVERY lambda_c>0 is below K0 on BOTH datasets' val probe (the
mechanism would be absent at spec budget — investigate eff_rank/uniformity first).
A flat curve is NOT a stop: spec budgets understate regularizer effects (the recorded
KURC magnitude lesson).
"""
from __future__ import annotations

import csv

from omegaconf import OmegaConf

from src.experiments.runner import run_one_seed
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "spec_h2"
FIELDS = [
    "dataset", "lambda_c", "seed", "val_macro_auroc", "test_macro_auroc",
    "effective_rank", "uniformity", "run_name",
]


def _loss_cfg(cfg, lambda_c: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create(
        {"name": "scone", "temperature": 0.5, "lambda_c": float(lambda_c), "lambda_f": 0.0}
    )
    return run_cfg


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seed = cfg.run.seeds[0]
    grid = [float(l) for l in cfg.experiment.lambda_c_grid]
    rows: list[dict] = []
    for dataset in cfg.experiment.datasets:
        for lam in grid:
            print(f"[spec_h2] {dataset} lambda_c={lam} seed={seed} ...", flush=True)
            m = run_one_seed(_loss_cfg(cfg, lam), dataset, seed, "kan")
            rows.append(m)
            with open(OUT / "spec.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

    lines = ["# SPEC H2 — val-probe curve over lambda_c (NOT decisive)", ""]
    all_below_everywhere = True
    for dataset in cfg.experiment.datasets:
        sub = {r["lambda_c"]: r["val_macro_auroc"] for r in rows if r["dataset"] == dataset}
        k0 = sub.get(0.0)
        lines.append(f"## {dataset} (K0 val = {k0:.4f})")
        for lam in grid:
            if lam == 0.0:
                continue
            delta = sub[lam] - k0
            lines.append(f"- lambda_c={lam:g}: val={sub[lam]:.4f} (delta {delta:+.4f})")
        if any(sub[lam] >= k0 for lam in grid if lam != 0.0):
            all_below_everywhere = False
        lines.append("")
    lines.append(
        "## STOP-AND-DEBUG TRIGGERED: every lambda_c>0 below K0 on BOTH datasets"
        if all_below_everywhere
        else "## No stop condition: proceed to FULL H2 (flat curves are expected at spec budget)"
    )
    write_verdict(OUT / "spec_verdict.md", "\n".join(lines) + "\n")
