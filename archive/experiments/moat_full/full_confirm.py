"""Full-tier confirmation chain (detached, ~20 h): blocks A-D, CSV per block.

A  m11_full   mediamill: KAN x {zero, dropmean, marg} x lambda {0, 30} (30 runs)
              + MLP x {zero, marg} (10 runs)  -> P8a/P8b/P9
B  scarf      mediamill: faithful SCARF baseline (corruption-only, rate 0.6),
              {kan, mlp} x 5 seeds (10 runs)  -> P10
C  bewd_full  mediamill: BE-MLP + extra WD {0, 1, 3} x 5 seeds (15 runs) -> P12
D  dissect    mediamill + enron x {mlp, bemlp, kan} x 5 seeds, stage probes (30 runs) -> P11

All 100 ep, seeds [42,1337,2024,7,9001]. Predictions P8-P12 in MOAT_HUNT.md, committed
before launch. Output: runs/full_confirm/{a_m11.csv,b_scarf.csv,c_bewd.csv,d_dissect.csv}.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/p7/full_confirm.py"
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

from experiments.dissection.runner import AUG, BATCH, LR, TAU, WD, build_arm, curvature_layers, load_data, run_one  # noqa: E402
from experiments.followup.dissect_deep import run_one_dissect  # noqa: E402
from experiments.followup.spec_arms import load_data_new  # noqa: E402
from experiments.moat_spec.spec_m11_dropmask import encode_dropmask, input_noise_mixup  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "full_confirm"
SEEDS = [42, 1337, 2024, 7, 9001]
EPOCHS = 100


def save(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def marg_resample(x: torch.Tensor, rate: float) -> torch.Tensor:
    """SCARF corruption: each cell replaced w.p. rate by the value of a random row."""
    idx = torch.randint(0, x.shape[0], x.shape, device=x.device)
    donor = torch.gather(x, 0, idx)
    return torch.where(torch.rand_like(x) < rate, donor, x)


def kan_view(enc, x: torch.Tensor, channel: str) -> torch.Tensor:
    if channel == "zero":
        from src.augmenters.standard import two_views  # one view per call below

        v = x * (torch.rand_like(x) >= AUG["mask_prob"])
        return enc(input_noise_mixup(v, AUG["noise_std"], AUG["mixup_alpha"]))
    if channel == "marg":
        v = marg_resample(x, AUG["mask_prob"])
        return enc(input_noise_mixup(v, AUG["noise_std"], AUG["mixup_alpha"]))
    v = input_noise_mixup(x, AUG["noise_std"], AUG["mixup_alpha"])
    return encode_dropmask(enc, v, AUG["mask_prob"], channel)  # dropmean


def train_eval(arm: str, channel: str, lam: float, seed: int, data, device,
               scarf_only: bool = False) -> dict:
    seed_everything(seed)
    Xtr, Xva, Xte, ytr, yva, yte = data
    enc, head, _ = build_arm(arm, Xtr.shape[1])
    enc, head = enc.to(device), head.to(device)
    layers = curvature_layers(enc, head, "all") if (arm == "kan" and lam > 0) else []
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(Xtr).to(device)
    for _ in range(EPOCHS):
        enc.train()
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), BATCH):
            xb = Xt[perm[start : start + BATCH]]
            if len(xb) < 4:
                continue
            if scarf_only:
                h1, h2 = enc(marg_resample(xb, 0.6)), enc(marg_resample(xb, 0.6))
            else:
                h1, h2 = kan_view(enc, xb, channel), kan_view(enc, xb, channel)
            loss = nt_xent_loss(head(h1), head(h2), TAU)["loss"]
            if layers:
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
    return {"dataset": "mediamill", "arm": arm, "channel": "scarf60" if scarf_only else channel,
            "lambda_c": lam, "seed": seed, **probe, **geo}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    mm = load_data("mediamill", device)

    rows = []  # ---- block A
    for channel, lam in [("zero", 0.0), ("dropmean", 0.0), ("marg", 0.0),
                         ("zero", 30.0), ("dropmean", 30.0), ("marg", 30.0)]:
        for seed in SEEDS:
            rows.append(train_eval("kan", channel, lam, seed, mm, device))
            print(f"[A] kan {channel} l={lam:g} s{seed} test={rows[-1]['test_macro_auroc']:.4f}", flush=True)
            save("a_m11.csv", rows)
    for channel in ("zero", "marg"):
        for seed in SEEDS:
            rows.append(train_eval("mlp", channel, 0.0, seed, mm, device))
            print(f"[A] mlp {channel} s{seed} test={rows[-1]['test_macro_auroc']:.4f}", flush=True)
            save("a_m11.csv", rows)
    print("[A] done", flush=True)

    rows_b = []  # ---- block B
    for arm in ("kan", "mlp"):
        for seed in SEEDS:
            rows_b.append(train_eval(arm, "scarf60", 0.0, seed, mm, device, scarf_only=True))
            print(f"[B] {arm} scarf60 s{seed} test={rows_b[-1]['test_macro_auroc']:.4f}", flush=True)
            save("b_scarf.csv", rows_b)
    print("[B] done", flush=True)

    rows_c = []  # ---- block C
    for delta in (0.0, 1.0, 3.0):
        for seed in SEEDS:
            rows_c.append(run_one("mediamill", seed, "bemlp", EPOCHS, device, extra_wd=delta, data=mm))
            print(f"[C] bemlp d={delta:g} s{seed} test={rows_c[-1]['test_macro_auroc']:.4f}", flush=True)
            save("c_bewd.csv", rows_c)
    print("[C] done", flush=True)

    rows_d = []  # ---- block D
    for dataset, data in (("mediamill", mm), ("enron", load_data_new("enron", device))):
        for arm in ("mlp", "bemlp", "kan"):
            for seed in SEEDS:
                rs = run_one_dissect(dataset, seed, arm, data, device, epochs=EPOCHS)
                rows_d.extend(rs)
                print(f"[D] {dataset} {arm} s{seed} "
                      + " ".join(f"{r['stage']}={r['test_macro_auroc']:.4f}" for r in rs), flush=True)
                save("d_dissect.csv", rows_d)
    print("[D] done", flush=True)
    print("ALL BLOCKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
