"""D-D: the corruption-decoupling proposition, measured on trained K0 checkpoints.

Proposition (linear coupling): for ANY linear feature interface (MLP layer 0), the
per-feature ratio of corruption displacement to signal spread is a data constant:
    mask:  ||x_p W_p - 0 W_p|| / std(x_p W_p)  = |x_p| / std(x_p)   (no learnable term)
    noise: sigma ||W_p|| / std(x_p)||W_p||      = sigma / std(x_p)
A spline interface phi_p makes both ratios learnable: phi can flatten the segment
[0, typical x_p] (cheap masking) while keeping spread elsewhere (signal).

Measurement on trained SCONE K0 checkpoints (sweep_h2, lambda=0):
  kan_mask_ratio_p  = median_b ||z^p(x_b) - z^p(0)|| / rms_b ||z^p(x_b) - mean z^p||
  lin_mask_ratio_p  = median_b |x_bp| / std_b(x_bp)        (the unlearnable constant)
and the noise analogues with local sensitivity s_p(x) (from D-A) vs constant slope.
If kan_ratio < lin_ratio precisely on the datasets where the KAN wins, the mechanism
"KANs learn corruption-decoupled interfaces" is confirmed and quantified.

Run: cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/diagnostics/d_d_decoupling.py"
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

SCONE = Path(__file__).resolve().parents[2] / "results" / "scone_repo"

from src.data_preprocess.datasets import load_dataset  # noqa: E402
from src.data_preprocess.scale import fit_transform_splits  # noqa: E402
from src.data_preprocess.split import make_splits  # noqa: E402
from src.experiments.runner import build_model  # noqa: E402
from d_a_sensitivity import FD_H, find_k0_checkpoint, silu_prime  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "diagnostics" / "d_d_out"
DATASETS = ["yeast", "scene", "emotions", "mediamill", "bibtex"]
SEEDS = [42, 1337]
N_SAMPLES = 2048


@torch.no_grad()
def decoupling_stats(layer, x: torch.Tensor) -> dict:
    W, wb = layer.coefficients, layer.base_weight  # (O,D,C), (O,D)
    wn2 = (wb**2).sum(0)
    v = torch.einsum("op,opc->pc", wb, W)
    M = torch.einsum("opc,opd->pcd", W, W)

    def quad(ds, dB):
        return (ds**2 * wn2 + 2 * ds * torch.einsum("bpc,pc->bp", dB, v)
                + torch.einsum("bpc,pcd,bpd->bp", dB, M, dB)).clamp_min(0)

    silu = torch.nn.functional.silu
    Bx = layer.b_splines(x)
    B0 = layer.b_splines(torch.zeros_like(x))
    # mask displacement ||z^p(x) - z^p(0)|| per sample,feature
    d_mask = quad(silu(x) - silu(torch.zeros_like(x)), Bx - B0).sqrt()  # (B, D)
    # signal spread: rms_b || z^p(x_b) - mean_b z^p ||; via centered quad form
    ds_c = silu(x) - silu(x).mean(0, keepdim=True)
    dB_c = Bx - Bx.mean(0, keepdim=True)
    spread = quad(ds_c, dB_c).mean(0).sqrt()  # (D,)
    # local sensitivity (noise channel)
    dB_dt = (layer.b_splines(x + FD_H) - layer.b_splines(x - FD_H)) / (2 * FD_H)
    s = quad(silu_prime(x), dB_dt).sqrt()  # (B, D)

    eps = 1e-12
    kan_mask = (d_mask.median(0).values / (spread + eps))
    lin_mask = (x.abs().median(0).values / (x.std(0) + eps))
    kan_noise = (s.median(0).values / (spread + eps))
    lin_noise = (1.0 / (x.std(0) + eps))
    fmed = lambda t: float(t.median())
    return {
        "kan_mask_ratio": fmed(kan_mask), "lin_mask_ratio": fmed(lin_mask),
        "mask_gain": fmed(lin_mask / (kan_mask + eps)),
        "kan_noise_ratio": fmed(kan_noise), "lin_noise_ratio": fmed(lin_noise),
        "noise_gain": fmed(lin_noise / (kan_noise + eps)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        X, Y = load_dataset(dataset)
        splits = make_splits(Y, 0.2, 0.2, 42)
        Xtr, _, _, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
        xt = torch.from_numpy(Xtr[:N_SAMPLES]).to(device)
        for seed in SEEDS:
            ckpt = find_k0_checkpoint(dataset, seed)
            cfg = OmegaConf.load(ckpt / "config.yaml")
            model, _ = build_model(Xtr.shape[1], "kan", cfg)
            model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device, weights_only=True))
            model = model.to(device).eval()
            stats = decoupling_stats(model.encoder.layer0, xt)
            # untrained control: same stats at init (does TRAINING create the decoupling?)
            torch.manual_seed(seed)
            init_model, _ = build_model(Xtr.shape[1], "kan", cfg)
            init_stats = decoupling_stats(init_model.to(device).encoder.layer0, xt)
            rows.append({"dataset": dataset, "seed": seed, **stats,
                         "init_mask_gain": init_stats["mask_gain"],
                         "init_noise_gain": init_stats["noise_gain"]})
            print(f"[{dataset} s{seed}] " + " ".join(f"{k}={v:.3f}" for k, v in rows[-1].items()
                                                     if k not in ("dataset", "seed")), flush=True)
    with open(OUT / "d_d.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT / 'd_d.csv'}")


if __name__ == "__main__":
    main()
