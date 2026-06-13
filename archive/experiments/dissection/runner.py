"""Project-4 runner: one (dataset, seed, arm) -> SimCLR pretrain -> probe + geometry.

Arms:
  kan          KAN+LN encoder + KAN head (the validated recipe), optional scoped curvature
  mlp          param-matched MLP+LN twin (optional extra weight decay = the honest control)
  bemlp        param-matched MLP twin on the fixed spline expansion (the interface arm)
Curvature scope (kan only): "all" | "l0" | "deep" (encoder layer1 + head — where
augmentation invariance actually forms, per diagnostic D-D).

Protocol constants are the SCONE house protocol (batch 256, lr 1e-3, wd 1e-4, tau 0.5,
aug mask 0.2 / noise 0.1 / mixup 0.2, split 0.2/0.2 seed 42, probe 100 ep lr 1e-2).
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch

from src.augmenters.standard import two_views  # noqa: E402
from src.data_preprocess.datasets import load_dataset  # noqa: E402
from src.data_preprocess.scale import fit_transform_splits  # noqa: E402
from src.data_preprocess.split import make_splits  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.losses.scone import curvature_term  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.models.encoder import KANEncoder, MLPEncoder  # noqa: E402
from src.models.head import KANHead, MLPHead  # noqa: E402
from src.utils.param_count import count_params, solve_mlp_width  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.bemlp import BEMLPEncoder, kan_system_params, solve_bemlp_width

BATCH, LR, WD, TAU = 256, 1e-3, 1e-4, 0.5
AUG = dict(mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)
R1_TOL = 0.15


def load_data(dataset: str, device: torch.device):
    X, Y = load_dataset(dataset)
    splits = make_splits(Y, 0.2, 0.2, 42)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[splits[k]]).to(device) for k in ("train", "val", "test"))
    return Xtr, Xva, Xte, ytr, yva, yte


def build_arm(arm: str, in_dim: int):
    target = kan_system_params(in_dim)
    if arm == "kan":
        enc, head = KANEncoder(in_dim), KANHead(128, 64)
    elif arm == "mlp":
        enc = MLPEncoder(in_dim, width=solve_mlp_width(in_dim, target), hidden_dim=128)
        head = MLPHead(128, 64)
    elif arm == "bemlp":
        enc = BEMLPEncoder(in_dim, width=solve_bemlp_width(in_dim, target))
        head = MLPHead(128, 64)
    else:
        raise ValueError(f"unknown arm '{arm}' (R9)")
    total = count_params(enc, head)
    rel = abs(total - target) / target
    if rel > R1_TOL:
        raise ValueError(f"R1 violation: {arm} {total} vs KAN {target} ({rel:.1%})")
    return enc, head, total


def curvature_layers(enc, head, scope: str) -> list:
    if scope == "all":
        return [enc.layer0, enc.layer1, head.layer0]
    if scope == "l0":
        return [enc.layer0]
    if scope == "deep":
        return [enc.layer1, head.layer0]
    raise ValueError(f"unknown curvature scope '{scope}' (R9)")


def run_one(
    dataset: str,
    seed: int,
    arm: str,
    epochs: int,
    device: torch.device,
    lambda_c: float = 0.0,
    curv_scope: str = "all",
    extra_wd: float = 0.0,
    data=None,
) -> dict:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data if data is not None else load_data(dataset, device)
    enc, head, total = build_arm(arm, Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    if lambda_c > 0 and arm != "kan":
        raise NotImplementedError(f"curvature requested on arm '{arm}' (R9 moat raise)")
    layers = curvature_layers(enc, head, curv_scope) if (arm == "kan" and lambda_c > 0) else []
    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD + extra_wd
    )
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(epochs):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            v1, v2 = two_views(xb, **AUG)
            loss = nt_xent_loss(head(enc(v1)), head(enc(v2)), TAU)["loss"]
            if layers:
                loss = loss + lambda_c * curvature_term(layers).to(device=device, dtype=loss.dtype)
            opt.zero_grad()
            loss.backward()
            opt.step()

    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
        a1, a2 = two_views(torch.from_numpy(Xva).to(device), **AUG)
        geo = {
            "alignment": alignment(enc(a1), enc(a2)),
            "uniformity": uniformity(h_va),
            "effective_rank": effective_rank(h_va),
        }
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    return {
        "dataset": dataset, "arm": arm, "seed": seed, "epochs": epochs,
        "lambda_c": lambda_c, "curv_scope": curv_scope if layers else "",
        "extra_wd": extra_wd, "params": total, **probe, **geo,
    }


def checkpoint_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # pitfall 7
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
