"""D-C: localize the contrastive KAN advantage — is it the spline feature interface?

Key identity: a fixed-grid KANLayer is a LINEAR map over the fixed per-feature basis
expansion e(x) = concat_p [silu(x_p), B_1(x_p), ..., B_{G+k}(x_p)]. So the minimal
"feature interface" hypothesis is testable with BE-MLP: the param-matched MLP twin fed
e(x) instead of x (augment raw x first, expand inside the encoder — same order as KAN).

Arms at the exact spec_h0 protocol (25 ep, batch 256, lr 1e-3, wd 1e-4, probe 100 ep,
seeds [42,1337,2024], split 0.2/0.2 seed 42, aug mask 0.2 noise 0.1 mixup 0.2):
  - bemlp (trained here)
  - kan / mlp (reused from SCONE runs/results/spec_h0/h0.csv — identical protocol)

Reading: BE-MLP ~ KAN  -> the advantage lives at the input interface (layer-0 basis
expansion); mechanism work should target the feature interface / decomposition.
         BE-MLP ~ MLP  -> deep spline composition matters; "KAN is special" survives
the basis-expansion reduction at the interface level.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/diagnostics/d_c_bemlp.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch
from torch import nn

SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"

from src.augmenters.standard import two_views  # noqa: E402
from src.data_preprocess.datasets import load_dataset  # noqa: E402
from src.data_preprocess.scale import fit_transform_splits  # noqa: E402
from src.data_preprocess.split import make_splits  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.models.encoder import KANEncoder  # noqa: E402
from src.models.head import KANHead, MLPHead  # noqa: E402
from src.utils.param_count import count_params  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "diagnostics" / "d_c_out"
DATASETS = ["yeast", "mediamill", "bibtex"]
SEEDS = [42, 1337, 2024]
EPOCHS, BATCH, LR, WD, TAU = 25, 256, 1e-3, 1e-4, 0.5
AUG = dict(mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)
G, K, GRID_RANGE = 5, 3, (-2.0, 2.0)


class SplineBasis(nn.Module):
    """Parameter-free e(x): (B, D) -> (B, D*(G+k+1)); same grid/bases as KANLayer."""

    def __init__(self, grid_size: int = G, spline_order: int = K):
        super().__init__()
        self.spline_order = spline_order
        h = (GRID_RANGE[1] - GRID_RANGE[0]) / grid_size
        knots = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + GRID_RANGE[0]
        )
        self.register_buffer("grid", knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        xu = x.unsqueeze(-1)
        bases = ((xu >= grid[:-1]) & (xu < grid[1:])).to(x.dtype)
        for p in range(1, self.spline_order + 1):
            left = (xu - grid[: -(p + 1)]) / (grid[p:-1] - grid[: -(p + 1)]) * bases[..., :-1]
            right = (grid[p + 1 :] - xu) / (grid[p + 1 :] - grid[1:-p]) * bases[..., 1:]
            bases = left + right
        e = torch.cat([torch.nn.functional.silu(xu), bases], dim=-1)  # (B, D, C+1)
        return e.flatten(1)


class BEMLPEncoder(nn.Module):
    """MLP twin fed the fixed spline expansion: e(x) -> w -> LN -> ReLU -> 128."""

    def __init__(self, in_dim: int, width: int, hidden_dim: int = 128):
        super().__init__()
        self.out_dim = hidden_dim
        self.basis = SplineBasis()
        self.fc0 = nn.Linear(in_dim * (G + K + 1), width)
        self.ln = nn.LayerNorm(width, elementwise_affine=False)
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(width, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.act(self.ln(self.fc0(self.basis(x)))))


def solve_width(in9: int, target: int, hidden: int = 128, out: int = 64) -> int:
    fixed = hidden + out * (hidden + 1)
    return max(1, round((target - fixed) / (in9 + hidden + 1)))


def run_one(dataset: str, seed: int, device: torch.device) -> dict:
    seed_everything(seed)
    X, Y = load_dataset(dataset)
    splits = make_splits(Y, 0.2, 0.2, 42)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[splits[k]]).to(device) for k in ("train", "val", "test"))
    D = Xtr.shape[1]

    kan_total = count_params(KANEncoder(D), KANHead(128, 64))
    width = solve_width(D * (G + K + 1), kan_total)
    enc = BEMLPEncoder(D, width).to(device)
    head = MLPHead(128, 64).to(device)
    total = count_params(enc, head)
    rel = abs(total - kan_total) / kan_total
    assert rel <= 0.15, f"R1 violation: {total} vs {kan_total} ({rel:.1%})"

    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(EPOCHS):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            v1, v2 = two_views(xb, **AUG)
            comps = nt_xent_loss(head(enc(v1)), head(enc(v2)), TAU)
            opt.zero_grad()
            comps["loss"].backward()
            opt.step()

    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    row = {
        "dataset": dataset, "encoder": "bemlp", "seed": seed, "width": width,
        "params": total, "kan_params": kan_total, **probe,
    }
    print(f"[d_c] {dataset} bemlp s{seed} width={width} params={total} "
          f"test_auroc={probe['test_macro_auroc']:.4f}", flush=True)
    return row


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            rows.append(run_one(dataset, seed, device))
            with open(OUT / "d_c.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    print(f"wrote {OUT / 'd_c.csv'}")


if __name__ == "__main__":
    main()
