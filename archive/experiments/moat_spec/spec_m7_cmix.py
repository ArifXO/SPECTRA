"""M7 spec — contribution mixup: per-feature mixing in edge-output space.

Arms (KAN encoder; mask + noise channels unchanged, input-space, canonical order):
  baseline  canonical pipeline (scalar input mixup, the validated channel)
  inmix_pf  per-feature input mixup: x_p' = lam_bp x_bp + (1-lam_bp) x_perm(b),p
            — the strongest operation an MLP layer-0 can express (for an MLP this IS
            contribution mixup, by linearity). The honest surrogate control.
  cmix      contribution mixup: z^(p) mixed per-feature at layer 0 — generally lies OFF
            the curve phi_p(R), not expressible by any input (the moat operation).

lam_bp ~ U(1 - alpha, 1) with alpha = 0.2 (the validated mixup strength), drawn
per-sample-per-feature for inmix_pf/cmix, per-sample for baseline (canonical).

Moat logic: if cmix > inmix_pf on the KAN, the gain comes from the off-curve property
itself — an MLP cannot follow even in principle. If cmix ~ inmix_pf > baseline, the gain
is per-feature granularity (MLP-expressible; no moat, still a finding).

Pre-registered predictions in MOAT_HUNT.md (committed before running).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p6/spec_m7_cmix.py"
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
from experiments.moat_spec.spec_m11_dropmask import full_contributions  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "m7_cmix"
DATASETS = ["mediamill", "yeast", "enron"]
SEEDS = [42, 1337]
ARMS = ["baseline", "inmix_pf", "cmix"]
EPOCHS = 25


def mask_noise(x: torch.Tensor) -> torch.Tensor:
    x = x * (torch.rand_like(x) >= AUG["mask_prob"])
    return x + AUG["noise_std"] * torch.randn_like(x)


def encode_view(enc, x: torch.Tensor, arm: str) -> torch.Tensor:
    v = mask_noise(x)
    B, D = v.shape
    perm = torch.randperm(B, device=v.device)
    if arm == "baseline":
        lam = 1.0 - AUG["mixup_alpha"] * torch.rand(B, 1, device=v.device)
        return enc(lam * v + (1.0 - lam) * v[perm])
    lam = 1.0 - AUG["mixup_alpha"] * torch.rand(B, D, device=v.device)
    if arm == "inmix_pf":
        return enc(lam * v + (1.0 - lam) * v[perm])
    Z = full_contributions(enc.layer0, v)  # (B, m, D)
    Zmix = lam.unsqueeze(1) * Z + (1.0 - lam).unsqueeze(1) * Z[perm]
    return enc.layer1(enc.ln(Zmix.sum(-1)))


def run_one_m7(dataset, seed, arm, data, device) -> dict:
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
            comps = nt_xent_loss(head(encode_view(enc, xb, arm)),
                                 head(encode_view(enc, xb, arm)), TAU)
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
        for arm in ARMS:
            for seed in SEEDS:
                row = run_one_m7(dataset, seed, arm, data, device)
                print(f"[m7] {dataset} {arm} s{seed} val={row['val_macro_auroc']:.4f} "
                      f"test={row['test_macro_auroc']:.4f}", flush=True)
                rows.append(row)
                with open(OUT / "m7.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
    print(f"wrote {OUT / 'm7.csv'}")


if __name__ == "__main__":
    main()
