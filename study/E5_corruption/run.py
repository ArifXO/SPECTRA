"""E5 corruption operator: vary the masking channel + a standard corruption-only recipe.

Part A — masking channel on the spline arm {input, contribution, resample} and on the
plain arm {input, resample} (contribution is undefined for plain): does the encoder's
sensitivity to *how* masking is applied differ by architecture?
Part B — corruption-only (SCARF-style, rate 0.6) views for spline and plain: does the
advantage survive a different, standard augmentation recipe?

Datasets passed as argv (default mediamill). Writes results/corruption.csv.
Run: .venv/Scripts/python.exe study/E5_corruption/run.py [dataset ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from study.lib.core import EPOCHS_SPEC, SEEDS_SPEC, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "corruption.csv"
DATASETS = sys.argv[1:] or ["mediamill"]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    rows = []
    for ds in DATASETS:
        data = load_split(ds, dev)
        plan = ([("spline", ch, False) for ch in ("input", "contribution", "resample")]
                + [("plain", ch, False) for ch in ("input", "resample")]
                + [("spline", "input", True), ("plain", "input", True)])  # scarf
        for arm, ch, scarf in plan:
            for seed in SEEDS_SPEC:
                r = train_eval(ds, seed, arm, EPOCHS_SPEC, dev, mask_channel=ch, scarf=scarf, data=data)
                tag = "scarf" if scarf else ch
                print(f"[E5] {ds} {arm} {tag} s{seed} test={r['test_macro_auroc']:.4f}", flush=True)
                rows.append(r); write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
