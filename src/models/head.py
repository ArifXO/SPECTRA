"""KAN(L=1, out 64) + pre-LN projection head, and the MLP twin.

The pre-head parameter-free LayerNorm is part of the validated recipe (pitfall 3).
The MLP head is a single Linear(128 -> 64); the R1 parameter match is solved at the
SYSTEM level (encoder + head) by the MLP encoder's width — see utils/param_count.py.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.kan_layer import KANLayer


class KANHead(nn.Module):
    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 64,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-2.0, 2.0),
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim, elementwise_affine=False) if use_layer_norm else nn.Identity()
        self.layer0 = KANLayer(
            in_dim, out_dim, grid_size=grid_size, spline_order=spline_order, grid_range=grid_range
        )

    @property
    def kan_layers(self) -> list[KANLayer]:
        return [self.layer0]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.layer0(self.ln(h))


class MLPHead(nn.Module):
    def __init__(self, in_dim: int = 128, out_dim: int = 64, use_layer_norm: bool = True):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim, elementwise_affine=False) if use_layer_norm else nn.Identity()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(self.ln(h))

    def curvature_gram(self) -> torch.Tensor:
        raise NotImplementedError("MLP has no spline curvature Gram — the moat raise (R9).")

    def knot_grid(self) -> torch.Tensor:
        raise NotImplementedError("MLP has no knot grid (R9).")
