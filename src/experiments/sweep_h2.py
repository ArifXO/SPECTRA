"""FULL H2 — THE PRIMARY GATE: 5 datasets x 5 seeds x committed lambda_c grid, 100 ep.

Pre-registered evaluation (CLAUDE.md): at lambda_c* (VAL-selected per dataset, ties ->
smaller), K+C beats K0 on TEST macro-AUROC on >=3/5 datasets, mean margin > 0, paired
seed-bootstrap p<0.05 on >=2 datasets; lambda_c*=0 on >=3 datasets = FAIL.
The verdict reports val AND test so selection optimism is visible, plus eff_rank/
uniformity at lambda* vs 0 (mechanism diagnostics, NOT gate inputs).

h2.csv is checkpointed after EVERY run and already-present (dataset, lambda_c, seed)
combos are SKIPPED on relaunch (resume support for long sweeps).
Do NOT tune anything else to pass; the lambda sweep IS the registered protocol.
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

OUT = RESULTS / "sweep_h2"
FIELDS = [
    "dataset", "lambda_c", "seed", "val_macro_auroc", "val_map", "test_macro_auroc",
    "test_map", "effective_rank", "uniformity", "alignment", "run_name",
]


def _scone_cfg(cfg, lambda_c: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create(
        {"name": "scone", "temperature": 0.5, "lambda_c": float(lambda_c), "lambda_f": 0.0}
    )
    return run_cfg


def _load_done(csv_path: Path) -> tuple[list[dict], set]:
    if not csv_path.exists():
        return [], set()
    rows = pd.read_csv(csv_path).to_dict("records")
    done = {(r["dataset"], float(r["lambda_c"]), int(r["seed"])) for r in rows}
    return rows, done


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, done = _load_done(OUT / "h2.csv")
    grid = [float(l) for l in cfg.experiment.lambda_c_grid]
    for dataset in cfg.experiment.datasets:
        for lam in grid:
            for seed in cfg.run.seeds:
                if (dataset, lam, int(seed)) in done:
                    continue
                print(f"[sweep_h2] {dataset} lambda_c={lam} seed={seed} ...", flush=True)
                rows.append(run_one_seed(_scone_cfg(cfg, lam), dataset, seed, "kan"))
                with open(OUT / "h2.csv", "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
    evaluate(pd.DataFrame(rows), list(cfg.experiment.datasets))


def evaluate(df: pd.DataFrame, datasets: list[str]) -> None:
    sel = select_lambda(df.rename(columns={"lambda_c": "lam"}), lambda_col="lam")
    lines = [
        "# H2 verdict — curvature at the same encoder (THE PRIMARY GATE)",
        "",
        "Context: the bar KPCL failed to clear (kan_kpcl - kan_infonce ~= 0, Explainer §0).",
        "Selection: lambda_c* = argmax mean VAL macro-AUROC over seeds (ties -> smaller).",
        "",
        "| dataset | lambda_c* | val@l* | test@l* | test@0 | margin | p (paired boot) | eff_rank l*/0 | uniformity l*/0 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    wins, sig, zero_stars, margins_all = [], [], [], []
    for d in datasets:
        s = sel[d]
        lam_star = s["lambda_star"]
        sub = df[df["dataset"] == d]
        at_star = sub[sub["lambda_c"] == lam_star].set_index("seed").sort_index()
        at_zero = sub[sub["lambda_c"] == 0.0].set_index("seed").sort_index()
        margins = (at_star["test_macro_auroc"] - at_zero["test_macro_auroc"]).to_numpy()
        margin = float(margins.mean())
        p = paired_seed_bootstrap_p(margins) if lam_star != 0.0 else 1.0
        margins_all.append(margin)
        if margin > 0 and lam_star != 0.0:
            wins.append(d)
        if p < 0.05:
            sig.append(d)
        if lam_star == 0.0:
            zero_stars.append(d)
        lines.append(
            f"| {d} | {lam_star:g} | {s['val_at_star']:.4f} | {s['test_at_star']:.4f} "
            f"| {at_zero['test_macro_auroc'].mean():.4f} | {margin:+.4f} | {p:.4f} "
            f"| {at_star['effective_rank'].mean():.1f}/{at_zero['effective_rank'].mean():.1f} "
            f"| {at_star['uniformity'].mean():.3f}/{at_zero['uniformity'].mean():.3f} |"
        )
    mean_margin = float(np.mean(margins_all))
    passed = len(wins) >= 3 and mean_margin > 0 and len(sig) >= 2 and len(zero_stars) < 3
    lines += [
        "",
        f"- K+C beats K0 on TEST at lambda* on {len(wins)}/5: {wins} (need >=3)",
        f"- mean margin over datasets: {mean_margin:+.5f} (need > 0)",
        f"- paired seed-bootstrap p<0.05 on {len(sig)}/5: {sig} (need >=2)",
        f"- lambda_c*=0 on {len(zero_stars)}/5: {zero_stars} (>=3 counts as FAIL)",
        "",
        f"## VERDICT: {'PASS — the curvature term clears the bar KPCL could not' if passed else 'FAIL — the curvature hypothesis is dead at this design point; proceed to Stage 8 / H4; Stage 7 is skipped'}",
    ]
    write_verdict(OUT / "h2_verdict.md", "\n".join(lines) + "\n")
