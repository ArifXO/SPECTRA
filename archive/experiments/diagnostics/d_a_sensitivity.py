"""D-A: is isotropic input noise wildly non-uniform in the KAN's contribution space?

Training-free diagnostic on trained SCONE K0 checkpoints (sweep_h2, lambda_c=lambda_f=0).
For each input feature p and train value t = x[b,p], the layer-0 contribution of p is
    z^(p)(t)[q] = base_weight[q,p] * silu(t) + sum_c coeff[q,p,c] * B_c(t)
and its local sensitivity is s_p(t) = || dz^(p)/dt ||_2 (closed form; B_c' via central FD).

Premise of candidate C-A (sensitivity-calibrated corruption):
  (i)  WITHIN-feature spread of s_p(t) over the train distribution is large
       (value-dependence — undefinable for an MLP first layer, whose s_p is constant);
  (ii) ACROSS-feature spread of median s_p is large (per-feature non-uniformity — an MLP
       column-norm surrogate CAN replicate this part; it is the honest control).
Also measured: the augmentation budget split — contribution displacement caused by
masking (x_p -> 0) vs by Gaussian noise (sigma * s_p), under the validated strengths
(mask_prob=0.2, noise_std=0.1).

Run from SCONE repo root with its venv:
  cd A:/UNI/CSE400/SCONE && .venv/Scripts/python.exe "../New folder/diagnostics/d_a_sensitivity.py"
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

OUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "diagnostics" / "d_a_out"
DATASETS = ["yeast", "mediamill", "bibtex"]
SEEDS = [42, 1337]
N_SAMPLES = 2048
FD_H = 1e-3


def find_k0_checkpoint(dataset: str, seed: int) -> Path:
    pattern = f"full_sweep_h2_{dataset}_kan_s{seed}_*"
    for d in sorted((SCONE / "runs" / "checkpoints").glob(pattern)):
        cfg_text = (d / "config.yaml").read_text(encoding="utf-8")
        if "lambda_c: 0.0" in cfg_text and "lambda_f: 0.0" in cfg_text:
            return d
    raise FileNotFoundError(f"no K0 checkpoint for {dataset} s{seed}")


def silu_prime(t: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(t)
    return s * (1 + t * (1 - s))


@torch.no_grad()
def feature_stats(layer, x: torch.Tensor) -> dict:
    """x (B, D) train batch -> within/across-feature sensitivity + budget stats."""
    W = layer.coefficients  # (O, D, C)
    wb = layer.base_weight  # (O, D)
    wn2 = (wb**2).sum(0)  # (D,)
    v = torch.einsum("op,opc->pc", wb, W)  # (D, C)
    M = torch.einsum("opc,opd->pcd", W, W)  # (D, C, C)

    def quad(ds: torch.Tensor, dB: torch.Tensor) -> torch.Tensor:
        # || ds * w_p + A_p dB ||^2 for ds (B,D), dB (B,D,C) -> (B,D)
        t1 = ds**2 * wn2
        t2 = 2 * ds * torch.einsum("bpc,pc->bp", dB, v)
        t3 = torch.einsum("bpc,pcd,bpd->bp", dB, M, dB)
        return (t1 + t2 + t3).clamp_min(0)

    # local sensitivity s_p(t) via FD derivative of the bases
    dB_dt = (layer.b_splines(x + FD_H) - layer.b_splines(x - FD_H)) / (2 * FD_H)
    s = quad(silu_prime(x), dB_dt).sqrt()  # (B, D)

    # mask displacement || z^(p)(t) - z^(p)(0) ||
    B0 = layer.b_splines(torch.zeros_like(x))
    d_mask = quad(torch.nn.functional.silu(x) - torch.nn.functional.silu(torch.zeros_like(x)),
                  layer.b_splines(x) - B0).sqrt()  # (B, D)

    q = lambda t, p: torch.quantile(t, p)
    eps = 1e-12
    # within-feature value-dependence: q90/q10 of s over samples, per feature
    q90 = torch.quantile(s, 0.9, dim=0)
    q10 = torch.quantile(s, 0.1, dim=0)
    within = q90 / (q10 + eps)
    med_p = s.median(dim=0).values  # (D,)
    across = q(med_p, 0.9) / (q(med_p, 0.1) + eps)
    return {
        "within_med": float(within.median()),
        "within_q90": float(q(within, 0.9)),
        "within_max": float(within.max()),
        "across_q90_q10": float(across),
        "across_max_min": float(med_p.max() / (med_p.min() + eps)),
        "noise_disp_mean": float(0.1 * s.mean()),  # sigma * s, validated sigma=0.1
        "mask_disp_mean": float(0.2 * d_mask.mean()),  # mask_prob * displacement
        "sens_mean": float(s.mean()),
    }


def main() -> None:
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required (R9)")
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
            stats = feature_stats(model.encoder.layer0, xt)
            rows.append({"dataset": dataset, "seed": seed, "ckpt": ckpt.name, **stats})
            print(f"[{dataset} s{seed}] " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()))

    with open(OUT / "d_a.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {OUT / 'd_a.csv'}")


if __name__ == "__main__":
    main()
