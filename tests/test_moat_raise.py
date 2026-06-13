"""Stage 5 R3 (binding): lambda_c>0 with an MLP encoder or head -> NotImplementedError
propagates (the moat raise) — never a silent zero."""
import pytest
import torch
from omegaconf import OmegaConf

from src.losses.scone import scone_loss
from src.models.encoder import KANEncoder, MLPEncoder
from src.models.head import KANHead, MLPHead
from src.models.simclr import SimCLRModel

AUG = OmegaConf.create({"mask_prob": 0.0, "noise_std": 0.0, "mixup_alpha": 0.0})
CFG_C = OmegaConf.create({"name": "scone", "temperature": 0.5, "lambda_c": 1e-2, "lambda_f": 0.0})
Z = torch.randn(4, 8)


def test_mlp_encoder_raises():
    model = SimCLRModel(MLPEncoder(8, width=12, hidden_dim=16), KANHead(16, 8), AUG)
    with pytest.raises(NotImplementedError):
        scone_loss(Z, Z, model=model, cfg=CFG_C)


def test_mlp_head_raises():
    model = SimCLRModel(KANEncoder(8, hidden_dim=16), MLPHead(16, 8), AUG)
    with pytest.raises(NotImplementedError):
        scone_loss(Z, Z, model=model, cfg=CFG_C)


def test_full_mlp_raises():
    model = SimCLRModel(MLPEncoder(8, width=12, hidden_dim=16), MLPHead(16, 8), AUG)
    with pytest.raises(NotImplementedError):
        scone_loss(Z, Z, model=model, cfg=CFG_C)


CFG_F = OmegaConf.create(
    {"name": "scone", "temperature": 0.5, "lambda_c": 0.0, "lambda_f": 1e-2,
     "mu": 5e-3, "feat_subsample": 64}
)


def test_lambda_f_with_mlp_encoder_raises_structural_moat():
    model = SimCLRModel(MLPEncoder(8, width=12, hidden_dim=16), KANHead(16, 8), AUG)
    model(torch.randn(4, 8))  # populate last_views
    with pytest.raises(NotImplementedError):
        scone_loss(Z, Z, model=model, cfg=CFG_F)


def test_lambda_f_without_views_raises():
    model = SimCLRModel(KANEncoder(8, hidden_dim=16), KANHead(16, 8), AUG)
    if hasattr(model, "last_views"):
        del model.last_views
    with pytest.raises(RuntimeError, match="last_views"):
        scone_loss(Z, Z, model=model, cfg=CFG_F)
