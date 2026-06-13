"""CAL500 full-tier run: a second dense, continuous, high-label dataset.

CAL500 (502 songs, 68 continuous audio features, 174 labels) is the canonical dense
continuous high-label multi-label set. mediamill was previously our only dense high-label
case; this tests whether the depth mechanism generalises to a second one. All three arms
(plain/basis/spline), 5 seeds, 100 epochs. Output: study/E_cal500/results/cal500.csv.

Run: .venv/Scripts/python.exe study/E_cal500/run.py
"""
from __future__ import annotations

from pathlib import Path

import torch

from study.lib.core import EPOCHS_FULL, SEEDS_FULL, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "cal500.csv"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    data = load_split("cal500", dev)
    print(f"cal500 train/val/test feature dim: {data[0].shape}", flush=True)
    rows = []
    for arm in ["plain", "basis", "spline"]:
        for seed in SEEDS_FULL:
            r = train_eval("cal500", seed, arm, EPOCHS_FULL, dev, data=data)
            print(f"[cal500] {arm} s{seed} test={r['test_macro_auroc']:.4f} "
                  f"align={r['alignment']:.3f}", flush=True)
            rows.append(r)
            write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
