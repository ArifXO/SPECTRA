"""Grid-health diagnostic (pitfall 4): out-of-grid %, partition-of-unity coverage,
spline-vs-base share per KAN layer, per dataset -> runs/results/diag_grid/diag.csv.

ORDERING NOTE (stated per the Stage-2 prompt): this module is written in Stage 2 but RUN
after Stage 3 merges, so it uses the real NT-Xent + standard augmenter instead of a
duplicated dummy InfoNCE (Simplicity First). COVERAGE < 0.95 ON ANY DATASET IS A STOP
(the bibtex 99%-dead precedent) — this script raises after writing the CSV.

Run: python -m src.experiments.diag_grid
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from src.augmenters.standard import two_views
from src.data_preprocess.datasets import VALID_NAMES, load_dataset
from src.data_preprocess.scale import fit_transform_splits
from src.data_preprocess.split import make_splits
from src.losses.nt_xent import nt_xent_loss
from src.models.encoder import KANEncoder
from src.models.head import KANHead
from src.utils.seed import seed_everything

OUT = Path(__file__).resolve().parents[2] / "runs" / "results" / "diag_grid"
EPOCHS, BATCH, SEED = 10, 256, 42
AUG = {"mask_prob": 0.2, "noise_std": 0.1, "mixup_alpha": 0.2}
COVERAGE_STOP = 0.95


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("diag_grid requires cuda (R9 — no silent CPU fallback)")
    return torch.device("cuda")


def _train_short(Xtr: np.ndarray, device: torch.device) -> tuple[KANEncoder, KANHead]:
    seed_everything(SEED)
    enc, head = KANEncoder(Xtr.shape[1]).to(device), KANHead().to(device)
    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4
    )
    X = torch.from_numpy(Xtr).to(device)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X), generator=gen).to(device)
        for start in range(0, len(X), BATCH):
            xb = X[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            v1, v2 = two_views(xb, **AUG)
            out = nt_xent_loss(head(enc(v1)), head(enc(v2)), temperature=0.5)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
    return enc, head


@torch.no_grad()
def _layer_stats(enc: KANEncoder, head: KANHead, X: torch.Tensor) -> list[dict]:
    """Per KAN layer: out-of-grid fraction, PoU coverage, spline share."""
    named = [("enc.layer0", enc.layer0), ("enc.layer1", enc.layer1), ("head.layer0", head.layer0)]
    inputs = {}
    hooks = [
        layer.register_forward_hook(lambda m, args, out, key=key: inputs.__setitem__(key, args[0]))
        for key, layer in named
    ]
    head(enc(X))
    for h in hooks:
        h.remove()
    rows = []
    for key, layer in named:
        x = inputs[key]
        a, b = layer.grid_range
        out_of_grid = ((x < a) | (x > b)).float().mean().item()
        coverage = (layer.b_splines(x).sum(-1) >= 0.99).float().mean().item()
        spline, base = layer.spline_and_base(x)
        share = (spline.abs().mean() / (spline.abs().mean() + base.abs().mean() + 1e-12)).item()
        rows.append(
            {"layer": key, "out_of_grid_frac": out_of_grid, "pou_coverage": coverage, "spline_share": share}
        )
    return rows


def main() -> None:
    device = _device()
    OUT.mkdir(parents=True, exist_ok=True)  # pitfall 7: mkdir BEFORE the first CSV
    all_rows, failures = [], []
    for name in VALID_NAMES:
        X, Y = load_dataset(name)
        splits = make_splits(Y, test_frac=0.2, val_frac=0.2, seed=SEED)
        Xtr, _, _, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
        enc, head = _train_short(Xtr, device)
        stats = _layer_stats(enc, head, torch.from_numpy(Xtr).to(device))
        for row in stats:
            row = {"dataset": name, **row}
            all_rows.append(row)
            print(
                f"{name:<10} {row['layer']:<12} out_of_grid={row['out_of_grid_frac']:.4f} "
                f"coverage={row['pou_coverage']:.4f} spline_share={row['spline_share']:.4f}"
            )
            if row["pou_coverage"] < COVERAGE_STOP:
                failures.append(f"{name}/{row['layer']} coverage {row['pou_coverage']:.4f}")
    with open(OUT / "diag.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    if failures:
        raise RuntimeError(
            f"GRID-HEALTH STOP (pitfall 4): coverage < {COVERAGE_STOP} on: {failures}. "
            "Fix the implementation before H0 (the bibtex 99%-dead precedent)."
        )
    print(f"grid health OK everywhere (>= {COVERAGE_STOP}); CSV at {OUT / 'diag.csv'}")


if __name__ == "__main__":
    main()
