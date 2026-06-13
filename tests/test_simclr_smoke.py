"""Stage 4: two_views seed-determinism + end-to-end smoke (<=10 steps, B=4, synthetic)."""
import torch
from omegaconf import OmegaConf

from src.augmenters.standard import two_views
from src.losses import get_loss
from src.metrics.linear_probe import linear_probe
from src.models.encoder import KANEncoder
from src.models.head import KANHead
from src.models.simclr import SimCLRModel
from src.utils.seed import seed_everything

AUG = dict(mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)


def test_two_views_shape_and_seed_determinism():
    x = torch.randn(8, 5)
    seed_everything(123)
    a1, a2 = two_views(x, **AUG)
    seed_everything(123)
    b1, b2 = two_views(x, **AUG)
    assert a1.shape == a2.shape == x.shape
    assert torch.equal(a1, b1) and torch.equal(a2, b2)  # same seed -> same views
    seed_everything(124)
    c1, _ = two_views(x, **AUG)
    assert not torch.equal(a1, c1)  # different seed -> different views


def test_end_to_end_smoke_10_steps():
    seed_everything(0)
    X = torch.randn(32, 8)
    Y = (torch.rand(32, 3) < 0.4).float()
    Y[:6] = torch.eye(3).repeat(2, 1)  # every label has both classes in every slice

    model = SimCLRModel(KANEncoder(8, hidden_dim=16), KANHead(16, 8), OmegaConf.create(AUG))
    loss_fn = get_loss(OmegaConf.create({"name": "nt_xent", "temperature": 0.5}), model=model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for step in range(10):  # <=10 steps, B=4
        xb = X[(step * 4) % 32 : (step * 4) % 32 + 4]
        z1, z2 = model(xb)
        comps = loss_fn(z1, z2)
        assert torch.isfinite(comps["loss"])
        opt.zero_grad()
        comps["loss"].backward()
        opt.step()

    h = model.embed(X)
    assert h.shape == (32, 16)
    scores = linear_probe(h, Y, h[:16], Y[:16], h[16:], Y[16:], epochs=5)
    assert 0.0 <= scores["val_macro_auroc"] <= 1.0
    assert 0.0 <= scores["test_macro_auroc"] <= 1.0
