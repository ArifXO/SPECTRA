"""Contrastive losses returning R7 dicts; factory keyed by cfg.loss.name."""
from __future__ import annotations

from typing import Callable

import torch


def get_loss(loss_cfg, model=None) -> Callable[[torch.Tensor, torch.Tensor], dict]:
    """Loss callable (z1, z2) -> R7 dict. Unknown name raises (R9).

    `model` is required for scone (its curvature term reads the model's KAN layers).
    """
    name = loss_cfg.name
    if name == "nt_xent":
        from src.losses.nt_xent import nt_xent_loss

        return lambda z1, z2: nt_xent_loss(z1, z2, temperature=loss_cfg.temperature)
    if name == "scone":
        from src.losses.scone import scone_loss  # Stage 5; gated behind H0 (R2)

        if model is None:
            raise ValueError("scone loss needs the model for its curvature term (R9)")
        return lambda z1, z2: scone_loss(z1, z2, model=model, cfg=loss_cfg)
    raise ValueError(f"Unknown loss '{name}'. Valid: ['nt_xent', 'scone'] (R9)")
