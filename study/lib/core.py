"""The single implementation the whole study uses.

One training function (`train_eval`) covers every arm and intervention in the study:
  arm in {plain, basis, spline}
    plain  = a standard fully-connected network (the conventional encoder)
    basis  = the same network fed a fixed per-feature spline-basis expansion of the input
    spline = a Kolmogorov-Arnold network with learnable spline edge-functions
  optional interventions (all default off, so the baseline is always recoverable):
    curvature  lambda_c * mean edge curvature energy added to the loss
    mask_channel in {input, contribution, resample} for the masking augmentation
    extra_wd   additional weight decay (the conventional smoothness control)
    scarf      use corruption-only views at rate 0.6 (the standard tabular-SSL recipe)

All arms are parameter-matched (<=15%). Implementation pieces (spline layer, NT-Xent,
linear probe, geometry) come from the repo's `src` library.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.data_preprocess.scale import fit_transform_splits
from src.data_preprocess.split import make_splits
from src.losses.nt_xent import nt_xent_loss
from src.losses.scone import curvature_term
from src.metrics.linear_probe import linear_probe
from src.metrics.representation import alignment, effective_rank, uniformity
from src.models.encoder import KANEncoder, MLPEncoder
from src.models.head import KANHead, MLPHead
from src.utils.param_count import count_params, solve_mlp_width
from src.utils.seed import seed_everything

from study.lib.datasets import load

# ---- fixed protocol constants (the house standard) -----------------------------------
SEEDS_SPEC = [42, 1337, 2024]
SEEDS_FULL = [42, 1337, 2024, 7, 9001]
EPOCHS_SPEC, EPOCHS_FULL = 25, 100
BATCH, LR, WD, TAU = 256, 1e-3, 1e-4, 0.5
AUG = dict(mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)
GRID_SIZE, SPLINE_ORDER, GRID_RANGE = 5, 3, (-2.0, 2.0)
N_BASIS = GRID_SIZE + SPLINE_ORDER + 1  # 8 spline bases + 1 SiLU channel
R1_TOL = 0.15


# ---- the basis-expansion control encoder ---------------------------------------------
class _SplineBasis(nn.Module):
    """Parameter-free e(x): (B,D) -> (B, D*N_BASIS); identical grid/bases to the spline layer."""

    def __init__(self):
        super().__init__()
        h = (GRID_RANGE[1] - GRID_RANGE[0]) / GRID_SIZE
        knots = torch.arange(-SPLINE_ORDER, GRID_SIZE + SPLINE_ORDER + 1, dtype=torch.float32) * h + GRID_RANGE[0]
        self.register_buffer("grid", knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, xu = self.grid, x.unsqueeze(-1)
        b = ((xu >= g[:-1]) & (xu < g[1:])).to(x.dtype)
        for p in range(1, SPLINE_ORDER + 1):
            b = ((xu - g[: -(p + 1)]) / (g[p:-1] - g[: -(p + 1)]) * b[..., :-1]
                 + (g[p + 1:] - xu) / (g[p + 1:] - g[1:-p]) * b[..., 1:])
        return torch.cat([torch.nn.functional.silu(xu), b], dim=-1).flatten(1)


class _BasisEncoder(nn.Module):
    def __init__(self, in_dim: int, width: int, hidden: int = 128):
        super().__init__()
        self.out_dim = hidden
        self.basis = _SplineBasis()
        self.fc0, self.ln, self.act, self.fc1 = (
            nn.Linear(in_dim * N_BASIS, width), nn.LayerNorm(width, elementwise_affine=False),
            nn.ReLU(), nn.Linear(width, hidden))

    def forward(self, x):
        return self.fc1(self.act(self.ln(self.fc0(self.basis(x)))))


def _kan_budget(in_dim: int) -> int:
    return count_params(KANEncoder(in_dim), KANHead(128, 64))


def build_arm(arm: str, in_dim: int):
    target = _kan_budget(in_dim)
    if arm == "spline":
        enc, head = KANEncoder(in_dim), KANHead(128, 64)
    elif arm == "plain":
        enc, head = MLPEncoder(in_dim, width=solve_mlp_width(in_dim, target)), MLPHead(128, 64)
    elif arm == "basis":
        fixed = 128 + 64 * (128 + 1)
        w = max(1, round((target - fixed) / (in_dim * N_BASIS + 128 + 1)))
        enc, head = _BasisEncoder(in_dim, w), MLPHead(128, 64)
    else:
        raise ValueError(arm)
    total = count_params(enc, head)
    assert abs(total - target) / target <= R1_TOL, f"parity {arm} {total} vs {target}"
    return enc, head, total


# ---- data ----------------------------------------------------------------------------
def load_split(name: str, device):
    X, Y = load(name)
    s = make_splits(Y, 0.2, 0.2, 42)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[s["train"]], X[s["val"]], X[s["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[s[k]]).to(device) for k in ("train", "val", "test"))
    return Xtr, Xva, Xte, ytr, yva, yte


# ---- augmentation channels -----------------------------------------------------------
def _full_contrib(layer0, x):
    basis = layer0.b_splines(x)
    spline = torch.einsum("bpc,qpc->bqp", basis, layer0.coefficients)
    base = torch.einsum("bp,qp->bqp", torch.nn.functional.silu(x), layer0.base_weight)
    return spline + base


def _noise_mixup(x):
    if AUG["noise_std"] > 0:
        x = x + AUG["noise_std"] * torch.randn_like(x)
    if AUG["mixup_alpha"] > 0:
        perm = torch.randperm(x.shape[0], device=x.device)
        lam = 1.0 - AUG["mixup_alpha"] * torch.rand(x.shape[0], 1, device=x.device)
        x = lam * x + (1.0 - lam) * x[perm]
    return x


def _resample(x, rate):
    idx = torch.randint(0, x.shape[0], x.shape, device=x.device)
    return torch.where(torch.rand_like(x) < rate, torch.gather(x, 0, idx), x)


def _view(enc, x, arm, mask_channel, scarf):
    if scarf:
        return enc(_resample(x, 0.6))
    if mask_channel == "input":
        return enc(_noise_mixup(x * (torch.rand_like(x) >= AUG["mask_prob"])))
    if mask_channel == "resample":
        return enc(_noise_mixup(_resample(x, AUG["mask_prob"])))
    # contribution-space marginalization (only defined for the spline arm)
    v = _noise_mixup(x)
    Z = _full_contrib(enc.layer0, v)
    M = torch.rand(v.shape[0], v.shape[1], device=v.device) < AUG["mask_prob"]
    Zm = torch.where(M.unsqueeze(1), Z.mean(0, keepdim=True).expand_as(Z), Z)
    return enc.layer1(enc.ln(Zm.sum(-1)))


# ---- the single training+eval function -----------------------------------------------
def train_eval(dataset, seed, arm, epochs, device, *, lambda_c=0.0, curv_scope="all",
               mask_channel="input", extra_wd=0.0, scarf=False, data=None):
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data if data is not None else load_split(dataset, device)
    enc, head, total = build_arm(arm, Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    if (lambda_c > 0 or mask_channel == "contribution") and arm != "spline":
        raise ValueError(f"curvature/contribution channel needs the spline arm, got '{arm}'")
    layers = ([enc.layer0, enc.layer1, head.layer0] if curv_scope == "all" else
              [enc.layer0] if curv_scope == "l0" else [enc.layer1, head.layer0]) if lambda_c > 0 else []
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD + extra_wd)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(epochs):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), BATCH):
            xb = Xt[perm[i:i + BATCH]]
            if len(xb) < 4:
                continue
            loss = nt_xent_loss(head(_view(enc, xb, arm, mask_channel, scarf)),
                                head(_view(enc, xb, arm, mask_channel, scarf)), TAU)["loss"]
            if layers:
                loss = loss + lambda_c * curvature_term(layers).to(device=device, dtype=loss.dtype)
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
        a1 = enc(_noise_mixup(torch.from_numpy(Xva).to(device) * (torch.rand(*Xva.shape, device=device) >= AUG["mask_prob"])))
        a2 = enc(_noise_mixup(torch.from_numpy(Xva).to(device) * (torch.rand(*Xva.shape, device=device) >= AUG["mask_prob"])))
        geo = {"alignment": alignment(a1, a2), "uniformity": uniformity(h_va), "effective_rank": effective_rank(h_va)}
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    return {"dataset": dataset, "arm": arm, "seed": seed, "epochs": epochs, "lambda_c": lambda_c,
            "mask_channel": mask_channel, "extra_wd": extra_wd, "scarf": int(scarf),
            "params": total, **probe, **geo}
