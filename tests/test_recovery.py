"""Stage 5 R3 (binding): lambda_c=lambda_f=0 -> scone == nt_xent to 1e-7 AND encoder
gradients allclose — the gradient-hygiene worked example (KPCL detach failure and its
inverse leak are both caught here)."""
import torch
from omegaconf import OmegaConf

from src.losses.nt_xent import nt_xent_loss
from src.losses.scone import scone_loss
from src.models.encoder import KANEncoder
from src.models.head import KANHead
from src.models.simclr import SimCLRModel
from src.utils.seed import seed_everything

AUG = OmegaConf.create({"mask_prob": 0.0, "noise_std": 0.0, "mixup_alpha": 0.0})
SCONE_ZERO = OmegaConf.create({"name": "scone", "temperature": 0.5, "lambda_c": 0.0, "lambda_f": 0.0})


def _model_and_views():
    seed_everything(7)
    model = SimCLRModel(KANEncoder(8, hidden_dim=16), KANHead(16, 8), AUG)
    x = torch.randn(4, 8)  # B=4, D=8
    z1, z2 = model.head(model.encoder(x)), model.head(model.encoder(x + 0.05))
    return model, z1, z2


def test_lambda_zero_loss_identity():
    model, z1, z2 = _model_and_views()
    nt = nt_xent_loss(z1, z2, temperature=0.5)["loss"]
    sc = scone_loss(z1, z2, model=model, cfg=SCONE_ZERO)["loss"]
    assert abs((sc - nt).item()) < 1e-7


def test_lambda_zero_gradients_identical():
    model, z1, z2 = _model_and_views()
    params = [p for p in model.encoder.parameters() if p.requires_grad]

    nt = nt_xent_loss(z1, z2, temperature=0.5)["loss"]
    g_nt = torch.autograd.grad(nt, params, retain_graph=True, allow_unused=True)
    sc = scone_loss(z1, z2, model=model, cfg=SCONE_ZERO)["loss"]
    g_sc = torch.autograd.grad(sc, params, allow_unused=True)

    for a, b in zip(g_nt, g_sc):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.allclose(a, b, rtol=0.0, atol=0.0)  # EXACTLY equal: no extra ops


def test_lambda_zero_r7_keys_and_zero_components():
    model, z1, z2 = _model_and_views()
    out = scone_loss(z1, z2, model=model, cfg=SCONE_ZERO)
    assert out["curv_component"].item() == 0.0
    assert out["feat_component"].item() == 0.0
    assert set(out.keys()) == {
        "loss", "info_nce_component", "curv_component", "feat_component",
        "lambda_c", "lambda_f", "temperature", "pos_sim_mean", "neg_sim_mean",
    }


def test_lambda_c_positive_changes_loss_and_reports_component():
    model, z1, z2 = _model_and_views()
    cfg = OmegaConf.create({"name": "scone", "temperature": 0.5, "lambda_c": 1.0, "lambda_f": 0.0})
    out = scone_loss(z1, z2, model=model, cfg=cfg)
    nt = nt_xent_loss(z1, z2, temperature=0.5)["loss"]
    assert out["curv_component"].item() > 0.0  # random init coefficients are wiggly
    assert out["loss"].item() > nt.item()
