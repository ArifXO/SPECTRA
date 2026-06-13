"""Stage 8 R3 (binding): additivity to 1e-5 (base path included), MLP raises,
subsampled L_feat matches full-D L_feat in expectation on D=8."""
import pytest
import torch
from omegaconf import OmegaConf

from src.losses.scone import feat_term
from src.models.contributions import contributions
from src.models.encoder import KANEncoder, MLPEncoder
from src.models.head import KANHead
from src.models.simclr import SimCLRModel
from src.utils.seed import seed_everything

AUG = OmegaConf.create({"mask_prob": 0.1, "noise_std": 0.05, "mixup_alpha": 0.1})


def test_additivity_sum_p_equals_layer0_preactivation():
    seed_everything(3)
    enc = KANEncoder(8, hidden_dim=16)
    x = torch.empty(4, 8).uniform_(-1.5, 1.5)  # synthetic [B=4, D=8]
    z = contributions(enc, x, torch.arange(8))  # full P, base path included
    assert z.shape == (4, 16, 8)
    direct = enc.layer0(x)  # the layer-0 pre-activation (base + spline)
    assert torch.allclose(z.sum(dim=2), direct, atol=1e-5)


def test_mlp_contributions_raise():
    enc = MLPEncoder(8, width=12, hidden_dim=16)
    with pytest.raises(NotImplementedError):
        contributions(enc, torch.randn(4, 8), torch.arange(8))
    with pytest.raises(NotImplementedError):
        enc.contributions(torch.randn(4, 8), torch.arange(8))


def test_subsampled_feat_term_unbiased_on_d8():
    # "agrees with full-D in expectation" is tested EXACTLY: the average over ALL
    # C(8,4)=70 subsets must equal the full-D value (a 200-draw statistical check at 2%
    # is flaky by construction — deviation D8.1)
    from itertools import combinations

    from src.losses.scone import feat_value

    seed_everything(5)
    model = SimCLRModel(KANEncoder(8, hidden_dim=16), KANHead(16, 8), AUG)
    model(torch.randn(64, 8))  # populate last_views

    cfg = OmegaConf.create({"temperature": 0.5, "mu": 5e-3, "feat_subsample": 8})
    with torch.no_grad():
        full = feat_value(model, cfg, torch.arange(8)).item()
        subset_vals = [
            feat_value(model, cfg, torch.tensor(p)).item() for p in combinations(range(8), 4)
        ]
    exact_expectation = sum(subset_vals) / len(subset_vals)
    assert abs(exact_expectation - full) / full < 1e-5


def test_feat_term_receives_gradient():
    seed_everything(6)
    model = SimCLRModel(KANEncoder(8, hidden_dim=16), KANHead(16, 8), AUG)
    model(torch.randn(16, 8))
    cfg = OmegaConf.create({"temperature": 0.5, "mu": 5e-3, "feat_subsample": 8})
    val = feat_term(model, cfg)
    (grad,) = torch.autograd.grad(val, model.encoder.layer0.coefficients)
    assert grad.abs().max().item() > 0  # nothing detached (gradient hygiene)