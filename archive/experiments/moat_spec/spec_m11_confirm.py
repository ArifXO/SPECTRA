"""M11 confirmation — 2x2 factorial {mask channel} x {curvature}, mediamill, 3 seeds.

Arms: zero+l0, dropmean+l0, zero+l30, dropmean+l30 (lambda_C=30 uniform scope = the G2
winner). Questions: (a) does the dropmean gain replicate with a 3rd seed; (b) do the two
mechanisms stack (different channels: corruption-bias fix vs capacity control)?

Pre-registered prediction (P4, committed before run): dropmean+l30 >= zero+l30 + 0.3pp
test, i.e. the masking fix is NOT subsumed by curvature.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p6/spec_m11_confirm.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.losses.scone import curvature_term  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, curvature_layers, load_data  # noqa: E402
from experiments.moat_spec.spec_m11_dropmask import view_pair  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "m11_confirm"
SEEDS = [42, 1337, 2024]
ARMS = [("zero", 0.0), ("dropmean", 0.0), ("zero", 30.0), ("dropmean", 30.0)]
EPOCHS = 25


def run_one(mask_arm: str, lam: float, seed: int, data, device) -> dict:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data
    enc, head, _ = build_arm("kan", Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    layers = curvature_layers(enc, head, "all")
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(EPOCHS):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            h1, h2 = view_pair(enc, xb, mask_arm)
            loss = nt_xent_loss(head(h1), head(h2), TAU)["loss"]
            if lam > 0:
                loss = loss + lam * curvature_term(layers).to(device=device, dtype=loss.dtype)
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
        from src.augmenters.standard import two_views

        a1, a2 = two_views(torch.from_numpy(Xva).to(device), **AUG)
        geo = {"alignment": alignment(enc(a1), enc(a2)), "uniformity": uniformity(h_va),
               "effective_rank": effective_rank(h_va)}
    probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
    return {"dataset": "mediamill", "seed": seed, "mask_arm": mask_arm, "lambda_c": lam,
            **probe, **geo}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data("mediamill", device)
    rows = []
    for mask_arm, lam in ARMS:
        for seed in SEEDS:
            row = run_one(mask_arm, lam, seed, data, device)
            print(f"[m11c] {mask_arm}+l{lam:g} s{seed} val={row['val_macro_auroc']:.4f} "
                  f"test={row['test_macro_auroc']:.4f}", flush=True)
            rows.append(row)
            with open(OUT / "m11c.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f"wrote {OUT / 'm11c.csv'}")


if __name__ == "__main__":
    main()
