"""F3 — curvature annealing spec (mediamill, 2 seeds, 25 ep; PLAYBOOK_followup).

Arms: const lambda=30 (G2 winner), warmup 0->30, cosine 30->0, const lambda=10
(average-strength control for cosine). Question: does any schedule beat const-30?

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/spec_f3_anneal.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from experiments.dissection.runner import checkpoint_csv, load_data  # noqa: E402
from experiments.followup.runner_sched import run_one_sched  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "f3_anneal"
SEEDS = [42, 1337]
ARMS = [("const", 30.0), ("warmup", 30.0), ("cosine", 30.0), ("const", 10.0)]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    data = load_data("mediamill", device)
    rows = []
    for schedule, lam in ARMS:
        for seed in SEEDS:
            row = run_one_sched("mediamill", seed, 25, device, lam, schedule, data)
            print(f"[f3] {schedule} lam={lam:g} s{seed} val={row['val_macro_auroc']:.4f} "
                  f"test={row['test_macro_auroc']:.4f} unif={row['uniformity']:.3f}", flush=True)
            rows.append(row)
            checkpoint_csv(OUT / "f3.csv", rows)
    print(f"wrote {OUT / 'f3.csv'}")


if __name__ == "__main__":
    main()
