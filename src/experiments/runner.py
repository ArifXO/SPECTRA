"""run_one_seed: seed -> data -> model -> GPU train -> probe (val+test) -> R8 artifacts."""
from __future__ import annotations

import csv

import numpy as np
import torch
from omegaconf import OmegaConf

from src.data_preprocess.datasets import load_dataset
from src.data_preprocess.prevalence import compute_prevalence
from src.data_preprocess.scale import fit_transform_splits
from src.data_preprocess.split import make_splits
from src.losses import get_loss
from src.metrics.linear_probe import linear_probe
from src.metrics.representation import alignment, effective_rank, uniformity
from src.models.simclr import SimCLRModel
from src.utils.artifacts import new_run_name, results_dir, save_run_artifacts
from src.utils.param_count import build_twins, count_params
from src.utils.seed import seed_everything

R7_KEYS = [
    "loss", "info_nce_component", "curv_component", "feat_component",
    "lambda_c", "lambda_f", "temperature", "pos_sim_mean", "neg_sim_mean",
]


def get_device(cfg) -> torch.device:
    if cfg.run.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("run.device=cuda but no GPU is available (R9 — no CPU fallback)")
    return torch.device(cfg.run.device)


def build_model(in_dim: int, encoder_type: str, cfg) -> tuple[SimCLRModel, str]:
    """Param-matched twin pair (R1) -> the requested arm + the parity text for R8."""
    enc_cfg = {
        "grid_size": cfg.encoder.grid_size if cfg.encoder.type == "kan" else 5,
        "spline_order": cfg.encoder.spline_order if cfg.encoder.type == "kan" else 3,
        "grid_range": tuple(cfg.encoder.grid_range) if cfg.encoder.type == "kan" else (-2.0, 2.0),
        "use_layer_norm": cfg.encoder.use_layer_norm,
    }
    kan_enc, kan_head, mlp_enc, mlp_head = build_twins(in_dim, enc_cfg)
    kan_n, mlp_n = count_params(kan_enc, kan_head), count_params(mlp_enc, mlp_head)
    parity = (
        f"in_dim={in_dim}\nkan_params={kan_n}\nmlp_params={mlp_n}\n"
        f"rel_diff={abs(mlp_n - kan_n) / kan_n:.6f}\narm={encoder_type}\n"
    )
    if encoder_type == "kan":
        return SimCLRModel(kan_enc, kan_head, cfg.aug), parity
    if encoder_type == "mlp":
        return SimCLRModel(mlp_enc, mlp_head, cfg.aug), parity
    raise ValueError(f"Unknown encoder_type '{encoder_type}' (R9)")


def run_one_seed(cfg, dataset: str, seed: int, encoder_type: str) -> dict:
    device = get_device(cfg)
    seed_everything(seed)

    X, Y = load_dataset(dataset)
    splits = make_splits(Y, cfg.data.test_frac, cfg.data.val_frac, cfg.data.split_seed)
    Xtr, Xva, Xte, _ = fit_transform_splits(X[splits["train"]], X[splits["val"]], X[splits["test"]])
    ytr, yva, yte = (torch.from_numpy(Y[splits[k]]).to(device) for k in ("train", "val", "test"))

    model, parity_text = build_model(Xtr.shape[1], encoder_type, cfg)
    model = model.to(device)
    loss_fn = get_loss(cfg.loss, model=model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.run.lr, weight_decay=cfg.run.weight_decay)

    run_name = new_run_name(f"{cfg.experiment.tag}_{cfg.experiment.name}_{dataset}_{encoder_type}_s{seed}")
    out_results = results_dir(run_name)  # mkdir BEFORE the first CSV (pitfall 7)

    Xt = torch.from_numpy(Xtr).to(device)
    batch, max_steps, step = cfg.run.batch_size, cfg.run.max_steps, 0
    epoch_rows = []
    for epoch in range(cfg.run.epochs):
        model.train()
        sums, n_batches = {k: 0.0 for k in R7_KEYS}, 0
        perm = torch.randperm(len(Xt), device=device)
        for start in range(0, len(Xt), batch):
            if max_steps is not None and step >= max_steps:
                break
            xb = Xt[perm[start : start + batch]]
            if len(xb) < 4:
                continue
            z1, z2 = model(xb)
            comps = loss_fn(z1, z2)
            opt.zero_grad()
            comps["loss"].backward()
            opt.step()
            for k in R7_KEYS:
                sums[k] += float(comps[k])
            n_batches += 1
            step += 1
        if n_batches:
            epoch_rows.append({"epoch": epoch, **{k: sums[k] / n_batches for k in R7_KEYS}})
        with open(out_results / "loss_components.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch", *R7_KEYS])
            writer.writeheader()
            writer.writerows(epoch_rows)
        if max_steps is not None and step >= max_steps:
            break

    model.eval()
    h_tr, h_va, h_te = (model.embed(torch.from_numpy(a).to(device)) for a in (Xtr, Xva, Xte))
    probe = linear_probe(
        h_tr, ytr, h_va, yva, h_te, yte,
        epochs=cfg.run.probe.epochs, lr=cfg.run.probe.lr, weight_decay=cfg.run.probe.weight_decay,
    )
    with torch.no_grad():
        from src.augmenters.standard import two_views

        a1, a2 = two_views(torch.from_numpy(Xva).to(device), **model.aug)
        geometry = {
            "alignment": alignment(model.encoder(a1), model.encoder(a2)),
            "uniformity": uniformity(h_va),
            "effective_rank": effective_rank(h_va),
        }

    metrics = {
        "dataset": dataset, "encoder": encoder_type, "seed": seed,
        "loss_name": cfg.loss.name,
        "lambda_c": float(getattr(cfg.loss, "lambda_c", 0.0)),
        "lambda_f": float(getattr(cfg.loss, "lambda_f", 0.0)),
        **probe, **geometry,
        "split_sizes": {k: int(v.size) for k, v in splits.items()},
        "run_name": run_name,
    }
    save_run_artifacts(
        run_name, OmegaConf.to_yaml(cfg, resolve=True), model, metrics, parity_text,
        compute_prevalence(X, Y),
    )
    return metrics
