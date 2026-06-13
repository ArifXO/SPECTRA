"""Full-tier dissection (100 epochs, 5 seeds) for the cells not yet done at full tier.

Already done at full tier (study/E_promotion, block P1): plain + spline on the five core
datasets (yeast, scene, emotions, mediamill, bibtex). This script adds, at full tier:
  - the BASIS arm on all nine datasets;
  - the PLAIN and SPLINE arms on the four E6 datasets (enron, delicious, birds, image).
Together with P1 this gives a complete 9 datasets x {plain,basis,spline} x 5 seeds full-tier
grid for the Section 6 promotion (premise + interface-share + label-count, all at full tier).

Ordered cheapest-first so the slow datasets (mediamill, delicious) land last; CSV checkpointed
after every run. Output: study/E_fulltier/results/fulltier.csv.

Run: .venv/Scripts/python.exe study/E_fulltier/run.py
"""
from __future__ import annotations

from pathlib import Path

import torch

from study.lib.core import EPOCHS_FULL, SEEDS_FULL, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "fulltier.csv"
CORE = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
E6 = ["enron", "delicious", "birds", "image"]

# (dataset, [arms to run]) -- core needs only basis (plain/spline are in P1); E6 needs all three.
# cheapest-first ordering by approximate cost.
PLAN = [
    ("emotions", ["basis"]),
    ("birds", ["plain", "basis", "spline"]),
    ("yeast", ["basis"]),
    ("image", ["plain", "basis", "spline"]),
    ("scene", ["basis"]),
    ("enron", ["plain", "basis", "spline"]),
    ("bibtex", ["basis"]),
    ("mediamill", ["basis"]),
    ("delicious", ["plain", "basis", "spline"]),
]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    rows = []
    for ds, arms in PLAN:
        data = load_split(ds, dev)
        for arm in arms:
            for seed in SEEDS_FULL:
                r = train_eval(ds, seed, arm, EPOCHS_FULL, dev, data=data)
                print(f"[full] {ds} {arm} s{seed} test={r['test_macro_auroc']:.4f} "
                      f"align={r['alignment']:.3f}", flush=True)
                rows.append(r)
                write_csv(OUT, rows)
    print("done", OUT)


if __name__ == "__main__":
    main()
