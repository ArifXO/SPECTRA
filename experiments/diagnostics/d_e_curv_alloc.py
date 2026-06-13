"""D-E: premise spec for project 4 — extended + depth-allocated curvature.

Two questions SCONE could not answer inside its registration:
  (1) RANGE: lambda_c*=1 sat at the TOP of the registered grid on 4/5 datasets.
      Does the curvature gain keep growing past 1 (lambda in {0,1,3,10,30})?
  (2) ALLOCATION: D-D showed augmentation invariance is NOT formed at layer-0;
      does concentrating the smoothness pressure on the DEEP layers (layer1 + head)
      beat uniform allocation at matched strength? (Arms: l0only@3 vs deep@3 vs uniform@3.)

Also records alignment/uniformity/effective_rank to test the mediation hypothesis
(smoother -> more aligned -> better probe) from D-B.

Spec tier: mediamill (largest H2 curvature gain), seeds [42,1337], 25 ep, GPU.
De-risking only — NOT gate evidence; a real project registration follows if promising.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/diagnostics/d_e_curv_alloc.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"

from src.augmenters.standard import two_views  # noqa: E402
from src.data_preprocess.datasets import load_dataset  # noqa: E402
from src.data_preprocess.scale import fit_transform_splits  # noqa: E402
from src.data_preprocess.split import make_splits  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.losses.scone import curvature_term  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.models.encoder import KANEncoder  # noqa: E402
from src.models.head import KANHead  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "diagnostics" / "d_e_out"
DATASET = "mediamill"
SEEDS = [42, 1337]
EPOCHS, BATCH, LR, WD, TAU = 25, 256, 1e-3, 1e-4, 0.5
AUG = dict(mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)
ARMS = [  # (name, lambda_c, scope)
    ("uniform_0", 0.0, "all"),
    ("uniform_1", 1.0, "all"),
    ("uniform_3", 3.0, "all"),
    ("uniform_10", 10.0, "all"),
    ("uniform_30", 30.0, "all"),
    ("l0only_3", 3.0, "l0"),
    ("deep_3", 3.0, "deep"),
]


def select_layers(enc: KANEncoder, head: KANHead, scope: str) -> list:
    if scope == "all":
        return [enc.layer0, enc.layer1, head.layer0]
    if scope == "l0":
        return [enc.layer0]
    if scope == "deep":
        return [enc.layer1, head.layer0]
    raise ValueError(scope)


def run_one(arm: str, lam: float, scope: str, seed: int, data, device) -> dict:
    Xtr, Xva, Xte, ytr, yva, yte = data
    seed_everything(seed)
    enc = KANEncoder(Xtr.shape[1]).to(device)
    head = KANHead(128, 64).to(device)
    layers = select_layers(enc, head, scope)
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
            loss = comps["loss"]
            if lam > 0:
                loss = loss + lam * curvature_term(layers).to(device=device, dtype=loss.dtype)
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
    row = {"arm": arm, "lambda_c": lam, "scope": scope, "seed": seed, **probe, **geo}
    print(f"[d_e] {arm} s{seed} val={probe['val_macro_auroc']:.4f} "
          f"test={probe['test_macro_auroc']:.4f} align={geo['alignment']:.4f}", flush=True)
    return row


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y = load_dataset(DATASET)
    splits = make_splits(Y, 0.2, 0.2, 42)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[splits[k]]).to(device) for k in ("train", "val", "test"))
    data = (Xtr, Xva, Xte, ytr, yva, yte)
    rows = []
    for arm, lam, scope in ARMS:
        for seed in SEEDS:
            rows.append(run_one(arm, lam, scope, seed, data, device))
            with open(OUT / "d_e.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    print(f"wrote {OUT / 'd_e.csv'}")


if __name__ == "__main__":
    main()
