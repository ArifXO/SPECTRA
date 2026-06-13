"""SPEC H4 (de-risk): yeast + bibtex (THE memory stress case), seed 42, lambda_f scan.

STOP if bibtex OOMs (peak GPU memory asserted under budget with feat_subsample=64) or
every lambda_f is below K0 on BOTH datasets' val probes.
"""
from __future__ import annotations

import csv

import torch
from omegaconf import OmegaConf

from src.experiments.runner import run_one_seed
from src.utils.artifacts import RESULTS, write_verdict

OUT = RESULTS / "spec_h4"
GPU_BUDGET_BYTES = 11 * 1024**3  # RTX 3060 12GB minus headroom
FIELDS = ["dataset", "lambda_f", "seed", "val_macro_auroc", "test_macro_auroc",
          "peak_gpu_gb", "run_name"]


def _cfg(cfg, lambda_f: float):
    run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    run_cfg.loss = OmegaConf.create(
        {"name": "scone", "temperature": 0.5, "lambda_c": 0.0,
         "lambda_f": float(lambda_f), "mu": 5e-3, "feat_subsample": 64}
    )
    return run_cfg


def run(cfg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seed = cfg.run.seeds[0]
    grid = [0.0] + [float(l) for l in cfg.experiment.lambda_f_grid]
    rows: list[dict] = []
    for dataset in cfg.experiment.datasets:
        for lam in grid:
            print(f"[spec_h4] {dataset} lambda_f={lam} seed={seed} ...", flush=True)
            torch.cuda.reset_peak_memory_stats()
            m = run_one_seed(_cfg(cfg, lam), dataset, seed, "kan")
            peak = torch.cuda.max_memory_allocated()
            m["lambda_f"], m["peak_gpu_gb"] = lam, round(peak / 1024**3, 3)
            if peak > GPU_BUDGET_BYTES:
                raise RuntimeError(
                    f"SPEC H4 STOP: {dataset} lambda_f={lam} peak GPU "
                    f"{peak / 1024**3:.2f} GB > budget (pitfall 6)"
                )
            rows.append(m)
            with open(OUT / "spec.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

    lines = ["# SPEC H4 — lambda_f scan (NOT decisive)", ""]
    all_below = True
    for dataset in cfg.experiment.datasets:
        sub = {r["lambda_f"]: r for r in rows if r["dataset"] == dataset}
        k0 = sub[0.0]["val_macro_auroc"]
        lines.append(f"## {dataset} (K0 val = {k0:.4f}, peak GPU {max(r['peak_gpu_gb'] for r in sub.values()):.2f} GB)")
        for lam in grid:
            if lam == 0.0:
                continue
            lines.append(
                f"- lambda_f={lam:g}: val={sub[lam]['val_macro_auroc']:.4f} "
                f"(delta {sub[lam]['val_macro_auroc'] - k0:+.4f})"
            )
        if any(sub[lam]["val_macro_auroc"] >= k0 for lam in grid if lam != 0.0):
            all_below = False
        lines.append("")
    lines.append(
        "## STOP: every lambda_f below K0 on BOTH datasets" if all_below
        else "## No stop condition: memory OK, proceed to FULL H4"
    )
    write_verdict(OUT / "spec_verdict.md", "\n".join(lines) + "\n")
