"""BE-MLP: the param-matched MLP twin fed the fixed spline basis expansion e(x).

Identity (the dissection's lever): a fixed-grid KANLayer is a linear map over
e(x) = concat_p [silu(x_p), B_1(x_p), ..., B_{G+k}(x_p)], so BE-MLP isolates the KAN's
INPUT INTERFACE from its deep spline composition. Grid/bases identical to KANLayer
(G=5, k=3, range (-2,2)); the expansion is parameter-free (R1 parity solved on width).
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.encoder import KANEncoder  # noqa: E402
from src.models.head import KANHead  # noqa: E402
from src.utils.param_count import count_params  # noqa: E402

G, K = 5, 3
GRID_RANGE = (-2.0, 2.0)
N_BASIS = G + K + 1  # 8 B-spline bases + the SiLU channel


class SplineBasis(nn.Module):
    """Parameter-free e(x): (B, D) -> (B, D * N_BASIS); bases match KANLayer exactly."""

    def __init__(self, grid_size: int = G, spline_order: int = K):
        super().__init__()
        self.spline_order = spline_order
        h = (GRID_RANGE[1] - GRID_RANGE[0]) / grid_size
        knots = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + GRID_RANGE[0]
        )
        self.register_buffer("grid", knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        xu = x.unsqueeze(-1)
        bases = ((xu >= grid[:-1]) & (xu < grid[1:])).to(x.dtype)
        for p in range(1, self.spline_order + 1):
            left = (xu - grid[: -(p + 1)]) / (grid[p:-1] - grid[: -(p + 1)]) * bases[..., :-1]
            right = (grid[p + 1 :] - xu) / (grid[p + 1 :] - grid[1:-p]) * bases[..., 1:]
            bases = left + right
        e = torch.cat([torch.nn.functional.silu(xu), bases], dim=-1)  # (B, D, N_BASIS)
        return e.flatten(1)


class BEMLPEncoder(nn.Module):
    """e(x) -> Linear(w) -> LN -> ReLU -> Linear(128); mirrors MLPEncoder otherwise."""

    def __init__(self, in_dim: int, width: int, hidden_dim: int = 128):
        super().__init__()
        self.out_dim = hidden_dim
        self.basis = SplineBasis()
        self.fc0 = nn.Linear(in_dim * N_BASIS, width)
        self.ln = nn.LayerNorm(width, elementwise_affine=False)
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(width, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.act(self.ln(self.fc0(self.basis(x)))))

    def curvature_gram(self) -> torch.Tensor:
        raise NotImplementedError("BE-MLP has no learnable spline curvature (R9).")


def solve_bemlp_width(in_dim: int, target_total: int, hidden: int = 128, out: int = 64) -> int:
    """Width such that BEMLPEncoder + MLPHead(128->64) totals ~= target_total (R1)."""
    fixed = hidden + out * (hidden + 1)
    w = round((target_total - fixed) / (in_dim * N_BASIS + hidden + 1))
    if w < 1:
        raise ValueError(f"non-positive BE-MLP width {w} for in_dim={in_dim} (R1)")
    return w


def kan_system_params(in_dim: int) -> int:
    """The KAN system budget every arm is matched to (KANEncoder + KANHead, house cfg)."""
    return count_params(KANEncoder(in_dim), KANHead(128, 64))
