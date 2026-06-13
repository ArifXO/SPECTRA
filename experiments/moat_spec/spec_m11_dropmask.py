"""M11 spec — decomposition masking: marginalize masked features at layer 0.

Arms (KAN encoder, identical otherwise):
  zero      the unchanged validated pipeline: input mask x_p -> 0, then noise, mixup
  dropmean  noise+mixup in input space; masked features' layer-0 contribution vectors
            replaced by the batch-mean contribution z_bar^(p)  (exact marginalization)
  dropzero  same but replaced by 0 (removes the feature's mean effect too)

MLP control: analytic identity — for a linear layer-0 on standardized inputs,
zero-masking already equals drop-to-mean up to the batch mean of x_p (~0). Verified
numerically below (printed once per dataset), not trained.

Pre-registered predictions: MOAT_HUNT.md (P1-P3), committed before this run.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p6/spec_m11_dropmask.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, load_data  # noqa: E402
from experiments.followup.spec_arms import load_data_new  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "m11_dropmask"
DATASETS = ["mediamill", "yeast", "enron"]
SEEDS = [42, 1337]
ARMS = ["zero", "dropmean", "dropzero"]
EPOCHS = 25


def full_contributions(layer0, x: torch.Tensor) -> torch.Tensor:
    """(B, m, D) — all features. OK for D <= ~1000 at B=256 (enron 131 MB)."""
    basis = layer0.b_splines(x)  # (B, D, C)
    spline = torch.einsum("bpc,qpc->bqp", basis, layer0.coefficients)
    base = torch.einsum("bp,qp->bqp", torch.nn.functional.silu(x), layer0.base_weight)
    return spline + base


def encode_dropmask(enc, x: torch.Tensor, mask_prob: float, mode: str) -> torch.Tensor:
    """Encoder forward with the mask channel moved to contribution space."""
    Z = full_contributions(enc.layer0, x)  # (B, m, D)
    M = torch.rand(x.shape[0], x.shape[1], device=x.device) < mask_prob  # (B, D)
    repl = torch.zeros_like(Z) if mode == "dropzero" else Z.mean(0, keepdim=True).expand_as(Z)
    Zm = torch.where(M.unsqueeze(1), repl, Z)
    h0 = Zm.sum(-1)
    return enc.layer1(enc.ln(h0))


def input_noise_mixup(x: torch.Tensor, noise_std: float, mixup_alpha: float) -> torch.Tensor:
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)
    if mixup_alpha > 0:
        perm = torch.randperm(x.shape[0], device=x.device)
        lam = 1.0 - mixup_alpha * torch.rand(x.shape[0], 1, device=x.device)
        x = lam * x + (1.0 - lam) * x[perm]
    return x


def view_pair(enc, x: torch.Tensor, arm: str):
    if arm == "zero":  # canonical pipeline: mask -> noise -> mixup, plain encode
        from src.augmenters.standard import two_views

        v1, v2 = two_views(x, **AUG)
        return enc(v1), enc(v2)
    h = []
    for _ in range(2):
        v = input_noise_mixup(x, AUG["noise_std"], AUG["mixup_alpha"])
        h.append(encode_dropmask(enc, v, AUG["mask_prob"], arm))
    return h[0], h[1]


def mlp_identity_check(Xtr, device) -> float:
    """|mean masked-contribution shift| for the MLP twin under zero-masking (~0)."""
    enc, _, _ = build_arm("mlp", Xtr.shape[1])
    enc = enc.to(device)
    with torch.no_grad():
        xb = torch.from_numpy(Xtr[:512]).to(device)
        # contribution of feature p in a linear layer: x_p * W[:, p]; masking -> 0;
        # marginalization -> mean(x_p) * W[:, p]. Identity gap = |mean(x_p)| * ||W_p||.
        gap = (xb.mean(0).abs() * enc.fc0.weight.norm(dim=0)).mean()
    return float(gap)


def run_one_m11(dataset, seed, arm, data, device) -> dict:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data
    enc, head, _ = build_arm("kan", Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(EPOCHS):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            h1, h2 = view_pair(enc, xb, arm)
            comps = nt_xent_loss(head(h1), head(h2), TAU)
            opt.zero_grad()
            comps["loss"].backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
        from src.augmenters.standard import two_views

        a1, a2 = two_views(torch.from_numpy(Xva).to(device), **AUG)
        geo = {"alignment": alignment(enc(a1), enc(a2)), "uniformity": uniformity(h_va),
               "effective_rank": effective_rank(h_va)}
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    return {"dataset": dataset, "seed": seed, "arm": arm, **probe, **geo}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        data = load_data(dataset, device) if dataset != "enron" else load_data_new(dataset, device)
        print(f"[m11] {dataset}: MLP zero-mask vs marginalization identity gap = "
              f"{mlp_identity_check(data[0], device):.5f} (should be ~0)", flush=True)
        for arm in ARMS:
            for seed in SEEDS:
                row = run_one_m11(dataset, seed, arm, data, device)
                print(f"[m11] {dataset} {arm} s{seed} val={row['val_macro_auroc']:.4f} "
                      f"test={row['test_macro_auroc']:.4f} align={row['alignment']:.4f}", flush=True)
                rows.append(row)
                with open(OUT / "m11.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
    print(f"wrote {OUT / 'm11.csv'}")


if __name__ == "__main__":
    main()
