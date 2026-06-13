"""Stage 2: KANLayer forward/grad/partition-of-unity, R1 parity, MLP moat raises."""
import numpy as np
import pytest
import torch

from src.models.encoder import MLPEncoder
from src.models.head import MLPHead
from src.models.kan_layer import KANLayer
from src.utils.param_count import build_twins, count_params

# in_dims from the Stage-1 loaders (data/prevalence/*.json); fixed here for offline tests
DATASET_DIMS = {"yeast": 103, "scene": 294, "emotions": 72, "mediamill": 120, "bibtex": 1836}


def test_forward_shape():
    layer = KANLayer(8, 16)
    out = layer(torch.randn(4, 8))
    assert out.shape == (4, 16)


def test_grad_reaches_coefficients_and_base():
    layer = KANLayer(8, 16)
    x = torch.empty(4, 8).uniform_(-1.5, 1.5)  # inside grid_range so splines fire
    layer(x).pow(2).sum().backward()
    assert layer.coefficients.grad is not None and layer.coefficients.grad.abs().sum() > 0
    assert layer.base_weight.grad is not None and layer.base_weight.grad.abs().sum() > 0


def test_partition_of_unity_in_range():
    layer = KANLayer(1, 1)
    # strictly inside grid_range; cubic B-splines on the extended uniform grid sum to 1
    x = torch.linspace(-1.99, 1.99, 500).unsqueeze(1)
    sums = layer.b_splines(x).sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_out_of_grid_bases_are_zero():
    layer = KANLayer(1, 1)
    x = torch.tensor([[-5.0], [5.0]])
    assert layer.b_splines(x).abs().sum() == 0.0


def test_nan_input_raises_with_context():
    layer = KANLayer(4, 4)
    x = torch.full((2, 4), float("nan"))
    with pytest.raises(RuntimeError, match="NaN"):
        layer(x)


@pytest.mark.parametrize("name,in_dim", sorted(DATASET_DIMS.items()))
def test_r1_parity_per_dataset(name, in_dim):
    kan_enc, kan_head, mlp_enc, mlp_head = build_twins(in_dim)
    kan_total = count_params(kan_enc, kan_head)
    mlp_total = count_params(mlp_enc, mlp_head)
    rel = abs(mlp_total - kan_total) / kan_total
    assert rel <= 0.15, f"{name}: {rel:.2%} > 15%"
    assert rel <= 0.002, f"{name}: expected <=0.2% like the prior repo, got {rel:.4%}"


def test_mlp_moat_raises():
    enc, head = MLPEncoder(10, width=32), MLPHead()
    for module in (enc, head):
        with pytest.raises(NotImplementedError):
            module.curvature_gram()
        with pytest.raises(NotImplementedError):
            module.knot_grid()


def test_kan_curvature_gram_returns_omega_buffer():
    # Stage 5 wiring (was a Stage-2 NotImplementedError stub before the H0 PASS)
    layer = KANLayer(4, 4)
    omega = layer.curvature_gram()
    n_bases = layer.grid_size + layer.spline_order
    assert omega.shape == (n_bases, n_bases) and omega.dtype == torch.float64
    assert omega is layer.curvature_gram()  # registered once, returned as buffer


def test_encoder_head_pipeline_shapes():
    kan_enc, kan_head, mlp_enc, mlp_head = build_twins(DATASET_DIMS["yeast"])
    x = torch.randn(4, DATASET_DIMS["yeast"])
    h_kan, h_mlp = kan_enc(x), mlp_enc(x)
    assert h_kan.shape == h_mlp.shape == (4, 128)
    assert kan_head(h_kan).shape == mlp_head(h_mlp).shape == (4, 64)
