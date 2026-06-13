"""Step-3 — dissect the enron anomaly: deep-type advantage WITHOUT curvature headroom.

Contrast pair: enron (deep advantage, no curvature gain in F2) vs mediamill (deep
advantage, +1.9pp curvature gain in G2). Train the three arms (2 seeds, 25 ep), then
measure stage-wise where the advantage and the invariance form:
  stages  KAN:   s0 = layer0(x), s1 = h = layer1(LN(s0))
          MLP:   s0 = fc0(x),    s1 = h = fc1(ReLU(LN(s0)))
          BEMLP: s0 = fc0(e(x)), s1 = h likewise
  per stage: linear-probe test AUROC, alignment (val views), effective rank.
Reading: if enron's KAN advantage is already present at s0 while mediamill's appears
only at s1, the two "deep" advantages are different animals — and the curvature knob
(which acts on spline coefficients across layers) plausibly only controls the s1-borne
kind.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p5/dissect_deep.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

from src.augmenters.standard import two_views  # noqa: E402
from src.losses.nt_xent import nt_xent_loss  # noqa: E402
from src.metrics.linear_probe import linear_probe  # noqa: E402
from src.metrics.representation import alignment, effective_rank  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, load_data  # noqa: E402
from experiments.followup.spec_arms import load_data_new  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "s4_dissect"
SEEDS = [42, 1337]
ARMS = ["mlp", "bemlp", "kan"]
EPOCHS = 25


def stages(arm: str, enc, x: torch.Tensor) -> dict[str, torch.Tensor]:
    if arm == "kan":
        s0 = enc.layer0(x)
        return {"s0": s0, "s1": enc.layer1(enc.ln(s0))}
    if arm == "mlp":
        s0 = enc.fc0(x)
        return {"s0": s0, "s1": enc.fc1(enc.act(enc.ln(s0)))}
    s0 = enc.fc0(enc.basis(x))
    return {"s0": s0, "s1": enc.fc1(enc.act(enc.ln(s0)))}


def run_one_dissect(dataset, seed, arm, data, device, epochs: int = EPOCHS) -> list[dict]:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data
    enc, head, _ = build_arm(arm, Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(epochs):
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
    rows = []
    cache = {}
    with torch.no_grad():
        xtr, xva, xte = (torch.from_numpy(a).to(device) for a in (Xtr, Xva, Xte))
        a1, a2 = two_views(xva, **AUG)
        for stage in ("s0", "s1"):
            str_, sva, ste = (stages(arm, enc, t)[stage] for t in (xtr, xva, xte))
            g1, g2 = stages(arm, enc, a1)[stage], stages(arm, enc, a2)[stage]
            cache[stage] = (str_, sva, ste,
                            alignment(g1, g2), effective_rank(sva))
    for stage, (str_, sva, ste, align_v, rank_v) in cache.items():
        probe = linear_probe(str_, ytr, sva, yva, ste, yte, epochs=100, lr=0.01, weight_decay=0.0)
        rows.append({
            "dataset": dataset, "arm": arm, "seed": seed, "stage": stage,
            "test_macro_auroc": probe["test_macro_auroc"],
            "alignment": align_v, "effective_rank": rank_v,
        })
    return rows


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, loader in (("enron", load_data_new), ("mediamill", lambda d, dev: load_data(d, dev))):
        data = loader(dataset, device)
        for arm in ARMS:
            for seed in SEEDS:
                rs = run_one_dissect(dataset, seed, arm, data, device)
                for r in rs:
                    print(f"[s4] {dataset} {arm} s{seed} {r['stage']} "
                          f"auroc={r['test_macro_auroc']:.4f} align={r['alignment']:.4f} "
                          f"rank={r['effective_rank']:.1f}", flush=True)
                rows.extend(rs)
                with open(OUT / "s4.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
    print(f"wrote {OUT / 's4.csv'}")


if __name__ == "__main__":
    main()
