"""G2 — range-extended curvature (full tier), with the symmetric extra-WD control.

Frozen protocol (PLAYBOOK.md, 2026-06-12):
  KAN arm: lambda_c in {3, 10, 30, 100} (uniform scope), {0, 1} re-cited from SCONE
           sweep_h2 per-seed (identical protocol/seeds/budget).
  MLP arm: extra weight decay delta in {3, 10, 30}, cells <= 1 re-cited from sweep_h3.
  5 datasets x 5 seeds x 100 ep. VAL-selection per dataset; TEST consulted once at the
  selected value (analysis script, not here). CSV checkpointed after every run.

Spec evidence: diagnostics/d_e_out (mediamill: monotone gain through lambda=30).
Estimated wall-clock on the RTX 3060: ~13-14 h (mediamill-dominated). Order is
mediamill-last so the cheap datasets land early.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p4/sweep_g2_range.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from experiments.dissection.runner import checkpoint_csv, load_data, run_one  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "g2_range"
DATASETS = ["yeast", "scene", "emotions", "bibtex", "mediamill"]  # mediamill last
SEEDS = [42, 1337, 2024, 7, 9001]
EPOCHS = 100
KAN_LAMBDAS = [3.0, 10.0, 30.0, 100.0]
MLP_DELTAS = [3.0, 10.0, 30.0]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    rows = []
    for dataset in DATASETS:
        data = load_data(dataset, device)
        for seed in SEEDS:
            for lam in KAN_LAMBDAS:
                rows.append(run_one(dataset, seed, "kan", EPOCHS, device,
                                    lambda_c=lam, curv_scope="all", data=data))
                print(f"[g2] {dataset} kan l={lam} s{seed} "
                      f"val={rows[-1]['val_macro_auroc']:.4f} test={rows[-1]['test_macro_auroc']:.4f}",
                      flush=True)
                checkpoint_csv(OUT / "g2.csv", rows)
            for delta in MLP_DELTAS:
                rows.append(run_one(dataset, seed, "mlp", EPOCHS, device,
                                    extra_wd=delta, data=data))
                print(f"[g2] {dataset} mlp d={delta} s{seed} "
                      f"val={rows[-1]['val_macro_auroc']:.4f} test={rows[-1]['test_macro_auroc']:.4f}",
                      flush=True)
                checkpoint_csv(OUT / "g2.csv", rows)
    print(f"wrote {OUT / 'g2.csv'} — join with sweep_h2/h2.csv and sweep_h3/h3.csv for selection")


if __name__ == "__main__":
    main()
