"""E6 generalization: repeat the E1/E2 three-arm comparison on new datasets.

New datasets span label count and feature type: enron (L=53, binary), delicious
(L=983, binary), birds (L=19, continuous), image (L=5, continuous). Same spec protocol.
Writes results/general.csv. Combined with the core five, this asks what property predicts
when the spline advantage appears.

Run: .venv/Scripts/python.exe study/E6_generalization/run.py
"""
from __future__ import annotations

from pathlib import Path

import torch

from study.lib.core import EPOCHS_SPEC, SEEDS_SPEC, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "general.csv"
DATASETS = ["enron", "delicious", "birds", "image"]
ARMS = ["plain", "basis", "spline"]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    rows = []
    for ds in DATASETS:
        data = load_split(ds, dev)
        for arm in ARMS:
            for seed in SEEDS_SPEC:
                r = train_eval(ds, seed, arm, EPOCHS_SPEC, dev, data=data)
                print(f"[E6] {ds} {arm} s{seed} test={r['test_macro_auroc']:.4f} "
                      f"align={r['alignment']:.3f}", flush=True)
                rows.append(r); write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
