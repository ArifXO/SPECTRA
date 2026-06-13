"""run_one_sched: p4.runner.run_one with a lambda_C schedule (F3 annealing arms).

Schedules (fraction t = step/total_steps in [0,1]):
  const   lambda(t) = lam
  warmup  lambda(t) = lam * min(1, 2t)            (linear 0 -> lam over first half)
  cosine  lambda(t) = lam * 0.5*(1 + cos(pi*t))   (lam -> 0)
Everything else (data, arms, probe, geometry) identical to p4.runner.
"""
from __future__ import annotations

import math

import torch

from src.augmenters.standard import two_views  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.losses.scone import curvature_term  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, curvature_layers


def lam_at(schedule: str, lam: float, t: float) -> float:
    if schedule == "const":
        return lam
    if schedule == "warmup":
        return lam * min(1.0, 2.0 * t)
    if schedule == "cosine":
        return lam * 0.5 * (1.0 + math.cos(math.pi * t))
    raise ValueError(f"unknown schedule '{schedule}' (R9)")


def run_one_sched(dataset: str, seed: int, epochs: int, device: torch.device,
                  lam: float, schedule: str, data) -> dict:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data
    enc, head, total = build_arm("kan", Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    layers = curvature_layers(enc, head, "all")
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    n_batches = max(1, (len(Xt) + BATCH - 1) // BATCH)
    total_steps, step = epochs * n_batches, 0
    for _ in range(epochs):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            v1, v2 = two_views(xb, **AUG)
            loss = nt_xent_loss(head(enc(v1)), head(enc(v2)), TAU)["loss"]
            lam_t = lam_at(schedule, lam, step / total_steps)
            if lam_t > 0:
                loss = loss + lam_t * curvature_term(layers).to(device=device, dtype=loss.dtype)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
        a1, a2 = two_views(torch.from_numpy(Xva).to(device), **AUG)
        geo = {"alignment": alignment(enc(a1), enc(a2)), "uniformity": uniformity(h_va),
               "effective_rank": effective_rank(h_va)}
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    return {"dataset": dataset, "seed": seed, "epochs": epochs, "lambda_c": lam,
            "schedule": schedule, "params": total, **probe, **geo}
