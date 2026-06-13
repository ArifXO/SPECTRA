"""Stage 5 R3 (binding): d(L_curv)/dW nonzero for a wiggly spline, ~0 for a linear one."""
import torch

from src.losses.scone import curvature_term
from src.models.kan_layer import KANLayer
from src.models.omega import greville_abscissae


def test_wiggly_spline_gets_gradient():
    layer = KANLayer(4, 4)
    with torch.no_grad():
        layer.coefficients.copy_(torch.randn_like(layer.coefficients))  # wiggly
    curv = curvature_term([layer])
    assert curv.item() > 0.0
    (grad,) = torch.autograd.grad(curv, layer.coefficients)
    assert grad.abs().max().item() > 1e-6  # L_curv MUST receive gradient (hygiene rule)


def test_linear_spline_gets_zero_gradient():
    layer = KANLayer(4, 4)
    gamma = greville_abscissae(layer.grid, layer.spline_order).to(torch.float32)
    with torch.no_grad():
        layer.coefficients.copy_(gamma.expand_as(layer.coefficients))  # exact linear edges
    curv = curvature_term([layer])
    assert abs(curv.item()) <= 1e-8  # affine nullspace
    (grad,) = torch.autograd.grad(curv, layer.coefficients)
    assert grad.abs().max().item() <= 1e-6  # gradient ~0 at the nullspace
