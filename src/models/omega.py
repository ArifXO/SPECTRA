"""Curvature Gram: Omega_cd = integral_a^b B_c''(t) B_d''(t) dt over grid_range.

Construction (Explainer §4.1):
- B'' via the de Boor derivative formula applied twice. On the UNIFORM extended knot
  grid (spacing h) this collapses to B''_{c,k}(x) = (B_{c,k-2}(x) - 2 B_{c+1,k-2}(x)
  + B_{c+2,k-2}(x)) / h^2 — for k=3 the integrand B''_c B''_d is piecewise degree 2.
- 2-point Gauss-Legendre per knot interval, EXACT for polynomials of degree <= 3, hence
  exact for the piecewise-degree-2 integrand (no quadrature error, only float rounding).
- Integration domain is [a, b] = grid_range ONLY (pitfall 5): the extension margins host
  boundary basis tails and are excluded, documented here.
- Computed in float64: the affine-nullspace identity (c^T Omega c == 0 for Greville
  coefficients) must hold to 1e-8, which float32 cancellation cannot guarantee.

Omega is symmetric PSD (a Gram of basis evaluations with positive weights) and band-k:
entries with |c-d| > k are exactly 0 because the products vanish at every quadrature node.
"""
from __future__ import annotations

import torch


def bspline_basis(x: torch.Tensor, grid: torch.Tensor, degree: int) -> torch.Tensor:
    """Cox-de Boor bases of `degree` on knot vector `grid`: x (N,) -> (N, len(grid)-1-degree)."""
    x = x.unsqueeze(-1)
    bases = ((x >= grid[:-1]) & (x < grid[1:])).to(x.dtype)
    for p in range(1, degree + 1):
        left = (x - grid[: -(p + 1)]) / (grid[p:-1] - grid[: -(p + 1)]) * bases[..., :-1]
        right = (grid[p + 1 :] - x) / (grid[p + 1 :] - grid[1:-p]) * bases[..., 1:]
        bases = left + right
    return bases


def bspline_second_derivative(x: torch.Tensor, grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """B''_{c,k}(x) for all G+k bases, via de Boor applied twice (uniform grid): (N, G+k)."""
    if spline_order < 2:
        raise ValueError(f"second derivative needs spline_order >= 2, got {spline_order}")
    h = grid[1] - grid[0]
    low = bspline_basis(x, grid, spline_order - 2)  # (N, n_low) with n_low = n_bases + 2
    return (low[:, :-2] - 2.0 * low[:, 1:-1] + low[:, 2:]) / h**2


def build_omega(grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """(G+k, G+k) float64 curvature Gram for the layer's shared uniform knot grid.

    `grid` is the KANLayer extended knot vector (G + 2k + 1 knots); grid_range is
    [grid[k], grid[G+k]] and only its G interior intervals are integrated.
    """
    grid = grid.detach().to(torch.float64)
    k = spline_order
    n_knots = grid.numel()
    interior = grid[k : n_knots - k]  # the G+1 knots spanning grid_range
    lo, hi = interior[:-1], interior[1:]
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    # 2-point Gauss-Legendre nodes/weights per interval (weight = h/2 each)
    offset = half / torch.sqrt(torch.tensor(3.0, dtype=torch.float64))
    nodes = torch.cat([mid - offset, mid + offset])
    weights = torch.cat([half, half])

    bpp = bspline_second_derivative(nodes, grid, k)  # (2G, G+k)
    omega = torch.einsum("n,nc,nd->cd", weights, bpp, bpp)
    omega = (omega + omega.T) / 2.0  # enforce exact symmetry against float rounding

    band_violation = omega.clone()
    idx = torch.arange(omega.shape[0])
    band_violation[(idx[:, None] - idx[None, :]).abs() <= k] = 0.0
    if band_violation.abs().max() != 0.0:
        raise AssertionError("Omega band-k structure violated: |c-d|>k entries not exactly 0")
    return omega


def greville_abscissae(grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """gamma_c = mean(t_{c+1}, ..., t_{c+k}) — coefficients reproducing s(x) = x exactly."""
    grid = grid.detach().to(torch.float64)
    k = spline_order
    n_bases = grid.numel() - 1 - k
    return torch.stack([grid[c + 1 : c + k + 1].mean() for c in range(n_bases)])
