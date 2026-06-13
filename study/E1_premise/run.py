"""Foundational sweep: plain / basis / spline x 5 core datasets x 3 seeds, spec tier.

One sweep feeds E1 (spline vs plain), E2 (+basis localization), E3 (geometry). Writes
study/E1_premise/results/base.csv, checkpointed after every run.

Run: .venv/Scripts/python.exe study/E1_premise/run.py
"""
from __future__ import annotations

from pathlib import Path

import torch

from study.lib.core import EPOCHS_SPEC, SEEDS_SPEC, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "base.csv"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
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
                print(f"[E1] {ds} {arm} s{seed} auroc={r['test_macro_auroc']:.4f} "
                      f"align={r['alignment']:.3f}", flush=True)
                rows.append(r)
                write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
