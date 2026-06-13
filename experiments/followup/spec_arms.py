"""S3 — spec-tier mechanism classification on the NEW datasets.

Arms mlp / bemlp / kan (param-matched, R1), 3 seeds [42,1337,2024], 25 epochs — the
exact D-C protocol. Per dataset the three means classify the mechanism:
  interface-driven      BE-MLP ~ KAN  > MLP
  deep-composition      KAN > BE-MLP ~ MLP   (mediamill pattern)
  no-signal             KAN ~ MLP

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/spec_arms.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from src.data_preprocess.scale import fit_transform_splits  # noqa: E402
from src.data_preprocess.split import make_splits  # noqa: E402

from experiments.dissection.runner import checkpoint_csv, run_one  # noqa: E402
from experiments.followup.datasets import load_new_dataset  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "s3_arms"
DATASETS = ["birds", "image", "enron", "delicious"]
SEEDS = [42, 1337, 2024]
ARMS = ["mlp", "bemlp", "kan"]
EPOCHS = 25


def load_data_new(name: str, device: torch.device):
    X, Y = load_new_dataset(name)
    splits = make_splits(Y, 0.2, 0.2, 42)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[splits[k]]).to(device) for k in ("train", "val", "test"))
    return Xtr, Xva, Xte, ytr, yva, yte


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    rows = []
    for dataset in DATASETS:
        data = load_data_new(dataset, device)
        print(f"[s3] {dataset}: train={data[0].shape}", flush=True)
        for arm in ARMS:
            for seed in SEEDS:
                row = run_one(dataset, seed, arm, EPOCHS, device, data=data)
                print(f"[s3] {dataset} {arm} s{seed} test={row['test_macro_auroc']:.4f} "
                      f"align={row['alignment']:.4f}", flush=True)
                rows.append(row)
                checkpoint_csv(OUT / "s3.csv", rows)
    print(f"wrote {OUT / 's3.csv'}")


if __name__ == "__main__":
    main()
