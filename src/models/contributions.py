"""Layer-0 per-feature contributions Z^(p) — the only layer where the additive
decomposition is exact on input features (Explainer §4.2).

Z^(p)[n, q] = w_b[q, p] * SiLU(x[n, p]) + sum_c W[q, p, c] * B_c(x[n, p])

computed in one einsum from the already-evaluated basis tensor, base path INCLUDED so
additivity is exact: sum_p Z^(p) == the layer-0 pre-activation (tested to 1e-5).
MLP encoders raise NotImplementedError (R9 — the structural moat of L_feat).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.kan_layer import KANLayer


def contributions(encoder, x: torch.Tensor, feature_idx: torch.Tensor) -> torch.Tensor:
    """(B, m, |P|) per-feature contributions of encoder.layer0 for features P.

    Never materializes (B, m, D): only the requested subset's basis columns are used
    (pitfall 6 — the bibtex memory rule).
    """
    layer0 = getattr(encoder, "layer0", None)
    if not isinstance(layer0, KANLayer):
        raise NotImplementedError(
            "contributions() needs a KAN layer-0; MLP encoders have no per-feature "
            "spline decomposition (R9 — the structural moat)"
        )
    xp = x[:, feature_idx]  # (B, |P|)
    basis = layer0.b_splines(xp)  # (B, |P|, G+k) — subset only
    spline = torch.einsum("bpc,qpc->bqp", basis, layer0.coefficients[:, feature_idx, :])
    base = torch.einsum("bp,qp->bqp", F.silu(xp), layer0.base_weight[:, feature_idx])
    return spline + base
