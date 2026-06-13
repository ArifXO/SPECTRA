"""SCONE: L = nt_xent + lambda_c * L_curv + lambda_f * L_feat (full R7 dict).

- L_curv = (1/n_edges) * sum over KAN layers of einsum("oic,cd,oid->", W, Omega, W),
  SPLINE COEFFICIENTS ONLY — the SiLU base path is excluded: it is a fixed-shape
  residual whose curvature is not learnable structure (documented; ablatable).
- GRADIENT HYGIENE (CLAUDE.md worked example): nothing is detached by design; L_curv is
  on the gradient path. At lambda_c = lambda_f = 0 NO extra graph ops are added, so the
  loss and its gradients equal NT-Xent EXACTLY and no extra RNG is consumed (the H1
  contract).
- lambda_f stays config-present but L_feat raises NotImplementedError until Stage 8
  wires contributions.py (R9 — no silent zero).
- The moat raise: with lambda_c > 0, an encoder/head without KAN layers triggers its own
  curvature_gram() NotImplementedError — never a silent 0.
"""
from __future__ import annotations

import torch

from src.losses.nt_xent import nt_xent_loss


def _kan_layers_or_raise(model) -> list:
    """KAN layers of encoder + head; an MLP module raises its own NotImplementedError."""
    layers = []
    for module in (model.encoder, model.head):
        if hasattr(module, "kan_layers"):
            layers.extend(module.kan_layers)
        else:
            module.curvature_gram()  # the moat raise (R9)
    return layers


def curvature_term(kan_layers: list) -> torch.Tensor:
    """Mean per-edge spline curvature energy, computed in float64 (Omega's dtype)."""
    total, n_edges = None, 0
    for layer in kan_layers:
        omega = layer.curvature_gram()  # (C, C) float64 buffer
        w = layer.coefficients.to(torch.float64)
        energy = torch.einsum("oic,cd,oid->", w, omega, w)
        total = energy if total is None else total + energy
        n_edges += w.shape[0] * w.shape[1]
    if total is None:
        raise NotImplementedError("curvature term requested but the model has no KAN layers (R9)")
    return total / n_edges


def feat_term(model, cfg) -> torch.Tensor:
    """Per-feature redundancy reduction on the layer-0 contributions (Explainer §4.2).

    For a FRESH random feature subset P of size min(D, feat_subsample) per step
    (pitfall 6 — never materialize (B, m, D) on bibtex): column-standardize each view's
    Z^(p), form the cross-correlation C^(p) = (1/B) Z_A^T Z_B, and
        L_feat = mean_p [ sum_q (1 - C_qq)^2 + mu * sum_{q != r} C_qr^2 ].

    HONESTY NOTE: this term reads AUGMENTED activations — the recorded KPCL failure
    channel. Its cross-view diagonal turns that noise into the invariance signal, but
    the exposure is real (Explainer §4.2/§9).
    """
    if not hasattr(model, "last_views"):
        raise RuntimeError("feat_term needs model.last_views from SimCLRModel.forward (R9)")
    v1 = model.last_views[0]
    D = v1.shape[1]
    idx = torch.randperm(D, device=v1.device)[: min(D, int(cfg.feat_subsample))]
    return feat_value(model, cfg, idx)


def feat_value(model, cfg, idx: torch.Tensor) -> torch.Tensor:
    """L_feat for an EXPLICIT feature subset (feat_term draws the random subset)."""
    from src.models.contributions import contributions

    v1, v2 = model.last_views
    z_a = contributions(model.encoder, v1, idx)  # (B, m, |P|)
    z_b = contributions(model.encoder, v2, idx)
    z_a = (z_a - z_a.mean(0)) / z_a.std(0).clamp_min(1e-6)
    z_b = (z_b - z_b.mean(0)) / z_b.std(0).clamp_min(1e-6)
    corr = torch.einsum("bqp,brp->qrp", z_a, z_b) / v1.shape[0]  # (m, m, |P|)
    diag = corr.diagonal(dim1=0, dim2=1)  # (|P|, m)
    on_diag = (1.0 - diag).pow(2).sum(dim=1)  # (|P|,)
    off_diag = corr.pow(2).sum(dim=(0, 1)) - diag.pow(2).sum(dim=1)
    return (on_diag + float(cfg.mu) * off_diag).mean()


def scone_loss(z1: torch.Tensor, z2: torch.Tensor, model, cfg) -> dict[str, torch.Tensor]:
    out = nt_xent_loss(z1, z2, temperature=cfg.temperature)
    lambda_c, lambda_f = float(cfg.lambda_c), float(cfg.lambda_f)
    device = z1.device
    zero = torch.zeros((), device=device)

    loss = out["loss"]
    curv = zero
    if lambda_c > 0.0:
        curv = curvature_term(_kan_layers_or_raise(model)).to(device=device, dtype=z1.dtype)
        if torch.isnan(curv):
            raise RuntimeError(
                f"NaN in curv_component: lambda_c={lambda_c}, lambda_f={lambda_f}, "
                f"tau={cfg.temperature} (R9)"
            )
        loss = loss + lambda_c * curv

    feat = zero
    if lambda_f > 0.0:
        feat = feat_term(model, cfg)
        if torch.isnan(feat):
            raise RuntimeError(
                f"NaN in feat_component: lambda_c={lambda_c}, lambda_f={lambda_f}, "
                f"tau={cfg.temperature} (R9)"
            )
        loss = loss + lambda_f * feat

    if torch.isnan(loss):
        raise RuntimeError(
            f"NaN in scone loss: lambda_c={lambda_c}, lambda_f={lambda_f}, "
            f"tau={cfg.temperature} (R9)"
        )
    return {
        "loss": loss,
        "info_nce_component": out["info_nce_component"],
        "curv_component": curv.detach(),
        "feat_component": feat.detach(),
        "lambda_c": torch.as_tensor(lambda_c, device=device),
        "lambda_f": torch.as_tensor(lambda_f, device=device),
        "temperature": out["temperature"],
        "pos_sim_mean": out["pos_sim_mean"],
        "neg_sim_mean": out["neg_sim_mean"],
    }
