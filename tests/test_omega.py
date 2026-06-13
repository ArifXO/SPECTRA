"""Stage 5 R3 (binding): Omega correctness — quadrature, symmetry, PSD, band-k, and the
AFFINE NULLSPACE (the weight-decay distinction; if this is wrong the thesis is wrong)."""
import torch

from src.models.kan_layer import KANLayer
from src.models.omega import (
    bspline_basis,
    bspline_second_derivative,
    build_omega,
    greville_abscissae,
)

LAYER = KANLayer(1, 1, grid_size=5, spline_order=3, grid_range=(-2.0, 2.0))
GRID = LAYER.grid.to(torch.float64)
K = 3
OMEGA = build_omega(GRID, K)


def test_second_derivative_matches_finite_differences_inside_intervals():
    # central FD at interval midpoints (polynomial there, so FD is valid); eps inside
    interior = GRID[K:-K]
    mids = ((interior[:-1] + interior[1:]) / 2.0).to(torch.float64)
    eps = 1e-4
    fd = (
        bspline_basis(mids + eps, GRID, K)
        - 2.0 * bspline_basis(mids, GRID, K)
        + bspline_basis(mids - eps, GRID, K)
    ) / eps**2
    analytic = bspline_second_derivative(mids, GRID, K)
    assert torch.allclose(analytic, fd, atol=1e-3)


def test_omega_matches_bruteforce_integration():
    # 4096-point midpoint rule over grid_range with the analytic B'' — validates the
    # Gauss-Legendre integration path independently
    a, b = GRID[K].item(), GRID[-K - 1].item()
    n = 4096
    dx = (b - a) / n
    x = torch.linspace(a + dx / 2, b - dx / 2, n, dtype=torch.float64)
    bpp = bspline_second_derivative(x, GRID, K)
    brute = dx * bpp.T @ bpp
    assert torch.allclose(OMEGA, brute, atol=1e-4)


def test_omega_symmetric_psd_band():
    assert torch.equal(OMEGA, OMEGA.T)
    eigvals = torch.linalg.eigvalsh(OMEGA)
    assert eigvals.min() >= -1e-10
    idx = torch.arange(OMEGA.shape[0])
    off_band = (idx[:, None] - idx[None, :]).abs() > K
    assert OMEGA[off_band].abs().max() == 0.0  # exactly zero, not just small


def test_affine_nullspace_greville():
    # coefficients at the Greville abscissae reproduce s(x) = x exactly -> zero curvature.
    # THIS is what distinguishes the term from weight decay (which would be > 0).
    gamma = greville_abscissae(GRID, K)
    energy_linear = gamma @ OMEGA @ gamma
    assert abs(energy_linear.item()) <= 1e-8
    ones = torch.ones_like(gamma)  # constant spline: also affine, also zero
    assert abs((ones @ OMEGA @ ones).item()) <= 1e-8
    # and a non-affine (wiggly) coefficient vector has strictly positive energy
    wiggle = torch.cos(torch.arange(len(gamma), dtype=torch.float64) * 2.5)
    assert (wiggle @ OMEGA @ wiggle).item() > 1e-3


def test_kan_layer_buffer_is_this_omega():
    assert torch.equal(LAYER.curvature_gram(), OMEGA)
