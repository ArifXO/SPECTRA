"""Cubic B-spline KANLayer (the exact KPCL H0-PASS recipe) + knot/grid readouts.

- Uniform knot grid over grid_range, extended spline_order knots per side, shared across
  all edges (fit-free): G intervals -> G + 2k + 1 knots -> G + k B-spline bases.
- Cox-de Boor recursion for the bases; SiLU residual base path; spline coefficients of
  shape (out_dim, in_dim, G + k).
- curvature_gram() is a STUB raising NotImplementedError until Stage 5 wires omega.py —
  the method exists now so the MLP twin's raise is testable symmetrically.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class KANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-2.0, 2.0),
    ):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.grid_size, self.spline_order = grid_size, spline_order
        self.grid_range = tuple(float(g) for g in grid_range)

        h = (self.grid_range[1] - self.grid_range[0]) / grid_size
        knots = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + self.grid_range[0]
        )
        self.register_buffer("grid", knots)  # (G + 2k + 1,)

        self.coefficients = nn.Parameter(
            torch.randn(out_dim, in_dim, grid_size + spline_order) * (0.1 / (grid_size + spline_order) ** 0.5)
        )
        self.base_weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Cox-de Boor: x (B, in_dim) -> bases (B, in_dim, G + k).

        Out-of-grid inputs get all-zero bases (only the SiLU base path fires) — the
        grid-health diagnostic measures exactly this.
        """
        grid = self.grid
        x = x.unsqueeze(-1)  # (B, I, 1)
        bases = ((x >= grid[:-1]) & (x < grid[1:])).to(x.dtype)  # degree 0, (B, I, G+2k)
        for p in range(1, self.spline_order + 1):
            left = (x - grid[: -(p + 1)]) / (grid[p:-1] - grid[: -(p + 1)]) * bases[..., :-1]
            right = (grid[p + 1 :] - x) / (grid[p + 1 :] - grid[1:-p]) * bases[..., 1:]
            bases = left + right
        return bases  # (B, I, G+k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.silu(x) @ self.base_weight.T  # (B, O)
        spline = torch.einsum("bic,oic->bo", self.b_splines(x), self.coefficients)
        out = base + spline
        if torch.isnan(out).any():
            raise RuntimeError(
                f"NaN in KANLayer({self.in_dim}->{self.out_dim}) output; "
                f"x range [{x.min().item():.4g}, {x.max().item():.4g}], "
                f"grid_range {self.grid_range} (R9)"
            )
        return out

    def knot_grid(self) -> torch.Tensor:
        """The full extended knot vector (G + 2k + 1,)."""
        return self.grid.clone()

    def curvature_gram(self) -> torch.Tensor:
        """(G+k, G+k) float64 Omega buffer (built lazily once; grid is fixed/fit-free).

        Stage 5 wiring, authorized by GATE H0 PASS (commit d4af739). One matrix per
        layer: the uniform grid is shared across all edges.
        """
        if not hasattr(self, "omega"):
            from src.models.omega import build_omega

            self.register_buffer("omega", build_omega(self.grid, self.spline_order))
        return self.omega

    def spline_and_base(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(spline_out, base_out) separately — for the grid-health spline-share readout."""
        base = F.silu(x) @ self.base_weight.T
        spline = torch.einsum("bic,oic->bo", self.b_splines(x), self.coefficients)
        return spline, base
