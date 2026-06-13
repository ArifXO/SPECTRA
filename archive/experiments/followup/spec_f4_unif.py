"""F4 probe — does DIRECT uniformity optimization reproduce the curvature gain?

Mechanism test on mediamill (the curvature-responsive dataset). If the curvature gain is
mediated by uniformity (D-E/G2 reading), then adding the differentiable Wang-Isola
uniformity estimator
    L_unif = log mean_{i<j} exp(-2 ||z_i - z_j||^2)
directly to NT-Xent should match lambda_C=30's gain. If it does NOT, the mediation story
is incomplete and curvature does something a z-space uniformity push cannot do (e.g.
function-space capacity control) — which also explains why DCL (a uniformity-increasing
loss) HURT the KAN in the KPCL project.

Arms: lambda_u in {0.1, 0.3, 1.0} (KAN encoder, NT-Xent + lambda_u * L_unif), 2 seeds,
25 ep. References at the same protocol: K0 (lambda=0) val 0.8013 / test 0.7843 (D-E),
const lambda_C=30 val 0.8118 / test 0.7984 (F3).

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/spec_f4_unif.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from src.augmenters.standard import two_views  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank, uniformity  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, load_data  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "f4_unif"
SEEDS = [42, 1337]
LAMBDA_U = [0.1, 0.3, 1.0]
EPOCHS = 25


def unif_term(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Differentiable uniformity (t=2) on the L2-normalized embeddings of both views."""
    z = torch.cat([z1, z2], 0)
    z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sq = torch.cdist(z, z).pow(2)
    n = z.shape[0]
    iu = torch.triu_indices(n, n, offset=1, device=z.device)
    return torch.log(torch.exp(-2.0 * sq[iu[0], iu[1]]).mean())


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data("mediamill", device)
    Xtr, Xva, Xte, ytr, yva, yte = data
    rows = []
    for lam_u in LAMBDA_U:
        for seed in SEEDS:
            seed_everything(seed)
            enc, head, _ = build_arm("kan", Xtr.shape[1])
            enc, head = enc.to(device), head.to(device)
            opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                                    lr=LR, weight_decay=WD)
            Xt = torch.from_numpy(Xtr).to(device)
            for _ in range(EPOCHS):
                enc.train()
                perm = torch.randperm(len(Xt), device=device)
                for start in range(0, len(Xt), BATCH):
                    xb = Xt[perm[start : start + BATCH]]
                    if len(xb) < 4:
                        continue
                    v1, v2 = two_views(xb, **AUG)
                    z1, z2 = head(enc(v1)), head(enc(v2))
                    loss = nt_xent_loss(z1, z2, TAU)["loss"] + lam_u * unif_term(z1, z2)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            enc.eval()
            with torch.no_grad():
                h_tr, h_va, h_te = (enc(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
                a1, a2 = two_views(torch.from_numpy(Xva).to(device), **AUG)
                geo = {"alignment": alignment(enc(a1), enc(a2)), "uniformity": uniformity(h_va),
                       "effective_rank": effective_rank(h_va)}
            probe = linear_probe(h_tr, ytr, h_va, yva, h_te, yte, epochs=100, lr=0.01, weight_decay=0.0)
            row = {"dataset": "mediamill", "seed": seed, "lambda_u": lam_u, **probe, **geo}
            print(f"[f4] lam_u={lam_u} s{seed} val={row['val_macro_auroc']:.4f} "
                  f"test={row['test_macro_auroc']:.4f} unif={row['uniformity']:.3f}", flush=True)
            rows.append(row)
            with open(OUT / "f4.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f"wrote {OUT / 'f4.csv'}")


if __name__ == "__main__":
    main()
