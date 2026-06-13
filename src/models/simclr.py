"""SimCLR assembly: aug -> encoder -> head -> loss; embed(x) = pre-head h.

All evaluation (probe, geometry) runs on embed(x); the head exists only for the loss.
"""
from __future__ import annotations

import torch
from torch import nn

from src.augmenters.standard import two_views


class SimCLRModel(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Module, aug_cfg):
        super().__init__()
        self.encoder, self.head = encoder, head
        self.aug = dict(
            mask_prob=aug_cfg.mask_prob,
            noise_std=aug_cfg.noise_std,
            mixup_alpha=aug_cfg.mixup_alpha,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two augmented views -> two projections (z1, z2) for the contrastive loss.

        The raw augmented views are kept on self.last_views (graph intact) because
        L_feat reads the layer-0 contributions of BOTH views (Stage 8).
        """
        v1, v2 = two_views(x, **self.aug)
        self.last_views = (v1, v2)
        return self.head(self.encoder(v1)), self.head(self.encoder(v2))

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-head representation h — the evaluation interface."""
        return self.encoder(x)

    @property
    def kan_layers(self) -> list:
        """KAN layers across encoder + head (empty for MLP twins) — for L_curv."""
        layers = []
        for module in (self.encoder, self.head):
            layers.extend(getattr(module, "kan_layers", []))
        return layers
