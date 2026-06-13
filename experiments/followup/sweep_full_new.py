"""Step-2 — FULL-TIER confirmation on the new datasets (enron, delicious).

Pre-registered (this file + PLAYBOOK_followup.md addendum) BEFORE launch:
  Arms per dataset, 5 seeds [42,1337,2024,7,9001], 100 epochs:
    mlp, bemlp, kan@lambda for lambda in {0, 1, 3, 10, 30, 100}   (8 runs/seed)
  Claims (analyze_full_new.py):
    N1 (classification): KAN@0 vs MLP and BE-MLP vs MLP with paired bootstrap —
        confirms/refutes the S3 spec classification at full tier.
    N2 (prospective 1-SE curvature): 1-SE-selected lambda vs lambda=0 — the
        confirmatory test of the selection protocol on data whose test numbers have
        never been consulted. Criteria: no harm > 0.0005 on any dataset; gain with
        p < 0.05 wherever the 1-SE rule selects lambda > 0.
    N3 (label-cardinality trend): the 9-dataset full-tier Spearman(KAN-MLP gap, L).
  Limitation accepted upfront: no extended-WD MLP arm here (absolute-system claim on
  new data deferred); the same-encoder lambda=0 baseline is the registered control.

Order: enron first (fast), delicious last. CSV checkpoint after every run.
Estimated wall-clock on the RTX 3060: ~7 h (delicious-dominated).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/sweep_full_new.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from experiments.dissection.runner import checkpoint_csv, run_one  # noqa: E402
from experiments.followup.spec_arms import load_data_new  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "full_new"
DATASETS = ["enron", "delicious"]
SEEDS = [42, 1337, 2024, 7, 9001]
LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
EPOCHS = 100


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    rows = []
    for dataset in DATASETS:
        data = load_data_new(dataset, device)
        for seed in SEEDS:
            for arm, lam in [("mlp", 0.0), ("bemlp", 0.0)] + [("kan", l) for l in LAMBDAS]:
                row = run_one(dataset, seed, arm, EPOCHS, device,
                              lambda_c=lam if arm == "kan" else 0.0,
                              curv_scope="all", data=data)
                print(f"[full_new] {dataset} {arm} lam={lam:g} s{seed} "
                      f"val={row['val_macro_auroc']:.4f} test={row['test_macro_auroc']:.4f}",
                      flush=True)
                rows.append(row)
                checkpoint_csv(OUT / "full_new.csv", rows)
    print(f"wrote {OUT / 'full_new.csv'} — run p5/analyze_full_new.py for the verdict")


if __name__ == "__main__":
    main()
