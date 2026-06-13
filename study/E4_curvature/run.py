"""E4 exploitation: curvature penalty on the spline arm + symmetric weight-decay control.

Spline arm over a curvature-strength grid; plain arm over a matched extra-weight-decay
grid (the conventional smoothness control). Datasets are chosen after E2 (depth-driven
sets); pass them as argv or edit DATASETS. Writes results/curv.csv.

Run: .venv/Scripts/python.exe study/E4_curvature/run.py [dataset ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from study.lib.core import EPOCHS_SPEC, SEEDS_SPEC, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "curv.csv"
DATASETS = sys.argv[1:] or ["mediamill", "bibtex"]
LAMBDAS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]
WD_DELTAS = [0.0, 1.0, 3.0, 10.0]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    rows = []
    for ds in DATASETS:
        data = load_split(ds, dev)
        for lam in LAMBDAS:
            for seed in SEEDS_SPEC:
                r = train_eval(ds, seed, "spline", EPOCHS_SPEC, dev, lambda_c=lam, data=data)
                print(f"[E4] {ds} spline lam={lam:g} s{seed} val={r['val_macro_auroc']:.4f} "
                      f"test={r['test_macro_auroc']:.4f}", flush=True)
                rows.append(r); write_csv(OUT, rows)
        for d in WD_DELTAS:
            for seed in SEEDS_SPEC:
                r = train_eval(ds, seed, "plain", EPOCHS_SPEC, dev, extra_wd=d, data=data)
                print(f"[E4] {ds} plain wd={d:g} s{seed} val={r['val_macro_auroc']:.4f} "
                      f"test={r['test_macro_auroc']:.4f}", flush=True)
                rows.append(r); write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
