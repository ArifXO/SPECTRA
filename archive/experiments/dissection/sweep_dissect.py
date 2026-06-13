"""G1 — the dissection sweep (full tier): BE-MLP on all 5 datasets x 5 seeds x 100 ep.

KAN+LN (K0) and MLP+LN (M0) full-tier comparators already exist in SCONE
(sweep_h2 lambda=0 / sweep_h3 delta_wd=0, identical protocol) and are re-cited per-seed;
only the BE-MLP arm is trained here. Output: runs/g1_dissect/g1.csv (checkpointed after
every run) + g1_verdict.md.

Claim measured (pre-registered in PLAYBOOK.md): the share of the KAN-MLP gap closed by
the parameter-free spline interface, per dataset, with seed-paired bootstrap CIs.
Spec evidence: diagnostics/d_c_out (3 seeds, 25 ep): bibtex ~97%, mediamill ~14%.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p4/sweep_dissect.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from experiments.dissection.runner import checkpoint_csv, load_data, run_one  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "g1_dissect"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024, 7, 9001]
EPOCHS = 100


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    rows = []
    for dataset in DATASETS:
        data = load_data(dataset, device)
        for seed in SEEDS:
            row = run_one(dataset, seed, "bemlp", EPOCHS, device, data=data)
            print(f"[g1] {dataset} bemlp s{seed} test={row['test_macro_auroc']:.4f} "
                  f"align={row['alignment']:.4f}", flush=True)
            rows.append(row)
            checkpoint_csv(OUT / "g1.csv", rows)
    print(f"wrote {OUT / 'g1.csv'} — join with SCONE sweep_h2(lambda=0)/sweep_h3(delta=0) for the verdict")


if __name__ == "__main__":
    main()
