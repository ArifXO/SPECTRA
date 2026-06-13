"""Full-tier promotion of the decisive steps (5 seeds, 100 epochs).

Block P1 (premise, E1): spline vs plain on all 5 core datasets.
Block P2 (curvature, E4): mediamill spline lambda in {0,10,30} + plain extra-wd in {0,3}.
Block P3 (corruption, E5 open question): mediamill spline {input,contribution,resample}+scarf,
          plain {input,resample}+scarf.
Reuse across blocks is avoided by reading the single CSV. Writes results/promotion.csv,
checkpointed after every run. Estimated ~14 h on an RTX 3060 (mediamill-dominated).

Run: .venv/Scripts/python.exe study/E_promotion/run.py
"""
from __future__ import annotations

from pathlib import Path

import torch

from study.lib.core import EPOCHS_FULL, SEEDS_FULL, load_split, train_eval
from study.lib.io import write_csv

OUT = Path(__file__).resolve().parent / "results" / "promotion.csv"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    dev = torch.device("cuda")
    rows = []

    def add(ds, seed, arm, data, **kw):
        block = kw.pop("_block", "")
        r = train_eval(ds, seed, arm, EPOCHS_FULL, dev, data=data, **kw)
        r["block"] = block
        tag = "+".join(f"{k}={v}" for k, v in kw.items())
        print(f"[promo] {ds} {arm} {tag} s{seed} test={r['test_macro_auroc']:.4f}", flush=True)
        rows.append(r); write_csv(OUT, rows)

    # P1 premise (5 datasets)
    for ds in ["yeast", "scene", "emotions", "mediamill", "bibtex"]:
        data = load_split(ds, dev)
        for arm in ["plain", "spline"]:
            for seed in SEEDS_FULL:
                add(ds, seed, arm, data, _block="P1")

    mm = load_split("mediamill", dev)
    # P2 curvature (mediamill); lambda=0 spline + plain wd=0 already in P1 but re-run for block clarity
    for lam in [0.0, 10.0, 30.0]:
        for seed in SEEDS_FULL:
            add("mediamill", seed, "spline", mm, lambda_c=lam, _block="P2")
    for d in [0.0, 3.0]:
        for seed in SEEDS_FULL:
            add("mediamill", seed, "plain", mm, extra_wd=d, _block="P2")

    # P3 corruption channels (mediamill)
    for ch in ["input", "contribution", "resample"]:
        for seed in SEEDS_FULL:
            add("mediamill", seed, "spline", mm, mask_channel=ch, _block="P3")
    for ch in ["input", "resample"]:
        for seed in SEEDS_FULL:
            add("mediamill", seed, "plain", mm, mask_channel=ch, _block="P3")
    for arm in ["spline", "plain"]:
        for seed in SEEDS_FULL:
            add("mediamill", seed, arm, mm, scarf=True, _block="P3")

    print("done", OUT)


if __name__ == "__main__":
    main()
