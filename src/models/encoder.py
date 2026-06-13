"""KAN(L=2)+LN and MLP(+LN) encoder twins; fit-free, grid (-2,2).

Pitfall 3: PARAMETER-FREE nn.LayerNorm(elementwise_affine=False) BETWEEN KAN layers is
the validated grid-range fix (KPCL H0: 2/5 FAIL -> 4/5 PASS). It is 0-param so R1 parity
holds, and the MLP twin gets the matched LN — the harder, honest control.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.kan_layer import KANLayer


class KANEncoder(nn.Module):
    """KAN L=2, hidden 128: in -> 128 -> LN -> 128. Output h is the probe representation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-2.0, 2.0),
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.out_dim = hidden_dim
        kw = dict(grid_size=grid_size, spline_order=spline_order, grid_range=grid_range)
        self.layer0 = KANLayer(in_dim, hidden_dim, **kw)
        self.ln = nn.LayerNorm(hidden_dim, elementwise_affine=False) if use_layer_norm else nn.Identity()
        self.layer1 = KANLayer(hidden_dim, hidden_dim, **kw)

    @property
    def kan_layers(self) -> list[KANLayer]:
        return [self.layer0, self.layer1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer1(self.ln(self.layer0(x)))


class MLPEncoder(nn.Module):
    """Param-matched twin: in -> width -> [LN] -> ReLU -> 128 (width solved per dataset)."""

    def __init__(self, in_dim: int, width: int, hidden_dim: int = 128, use_layer_norm: bool = True):
        super().__init__()
        self.out_dim = hidden_dim
        self.fc0 = nn.Linear(in_dim, width)
        self.ln = nn.LayerNorm(width, elementwise_affine=False) if use_layer_norm else nn.Identity()
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(width, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.act(self.ln(self.fc0(x))))

    def curvature_gram(self) -> torch.Tensor:
        raise NotImplementedError("MLP has no spline curvature Gram — the moat raise (R9).")

    def knot_grid(self) -> torch.Tensor:
        raise NotImplementedError("MLP has no knot grid (R9).")

    def contributions(self, x: torch.Tensor, feature_idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "MLP has no per-feature spline decomposition — the structural moat (R9)."
        )
