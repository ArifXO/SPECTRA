"""Extend the plain weight-decay sweep to delta in {30,100} so the E4 table matches the
spline curvature grid {0,1,3,10,30,100} row-for-row. Appends to results/curv.csv.

Run: .venv/Scripts/python.exe study/E4_curvature/extend_wd.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch

from study.lib.core import EPOCHS_SPEC, SEEDS_SPEC, load_split, train_eval

OUT = Path(__file__).resolve().parent / "results" / "curv.csv"
NEW_DELTAS = [30.0, 100.0]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    with open(OUT, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0].keys())
    data = load_split("mediamill", dev)
    for d in NEW_DELTAS:
        for seed in SEEDS_SPEC:
            r = train_eval("mediamill", seed, "plain", EPOCHS_SPEC, dev, extra_wd=d, data=data)
            print(f"[ext] mediamill plain wd={d:g} s{seed} val={r['val_macro_auroc']:.4f} "
                  f"test={r['test_macro_auroc']:.4f}", flush=True)
            rows.append({k: r.get(k, "") for k in fields})
            with open(OUT, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader(); w.writerows(rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
