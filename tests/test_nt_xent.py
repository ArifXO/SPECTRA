"""Stage 3 R3: NT-Xent positive-only ~0, negative-only finite >0, injected FN; R7 keys."""
import torch

from src.losses.nt_xent import nt_xent_loss

R7_KEYS = {
    "loss", "info_nce_component", "curv_component", "feat_component",
    "lambda_c", "lambda_f", "temperature", "pos_sim_mean", "neg_sim_mean",
}

# B=4, D=8: rows of eye(8) give 8 mutually orthogonal unit vectors
EYE = torch.eye(8)


def test_positive_only_near_zero():
    # identical positives (sim 1), orthogonal negatives (sim 0), sharp temperature:
    # the positive logit dominates -> loss ~ 0
    z1 = EYE[:4].clone()
    z2 = z1.clone()
    out = nt_xent_loss(z1, z2, temperature=0.05)
    assert out["loss"].item() < 1e-6
    assert abs(out["pos_sim_mean"].item() - 1.0) < 1e-6


def test_negative_only_finite_positive():
    # orthogonal positives: no signal -> loss = log(2B - 1), finite and > 0
    z1, z2 = EYE[:4].clone(), EYE[4:].clone()
    out = nt_xent_loss(z1, z2, temperature=0.5)
    expected = torch.log(torch.tensor(7.0))  # 2B - 1 = 7 equal logits
    assert torch.isfinite(out["loss"])
    assert abs(out["loss"].item() - expected.item()) < 1e-5


def test_injected_false_negative_increases_loss():
    z1 = EYE[:4].clone()
    z2 = z1.clone()
    base = nt_xent_loss(z1, z2, temperature=0.5)["loss"].item()
    z1_fn = z1.clone()
    z1_fn[1] = z1[0]  # sample 1 now collides with anchor 0: a false negative
    fn = nt_xent_loss(z1_fn, z2.clone().index_put_((torch.tensor(1),), z2[0]), temperature=0.5)["loss"].item()
    assert fn > base  # the FN competes with the true positive -> loss rises


def test_r7_keys_present_and_zero_components():
    out = nt_xent_loss(torch.randn(4, 8), torch.randn(4, 8), temperature=0.5)
    assert set(out.keys()) == R7_KEYS
    assert all(isinstance(v, torch.Tensor) for v in out.values())
    assert out["curv_component"].item() == 0.0
    assert out["feat_component"].item() == 0.0
    assert out["lambda_c"].item() == 0.0 and out["lambda_f"].item() == 0.0


def test_loss_carries_gradient():
    z1 = torch.randn(4, 8, requires_grad=True)
    out = nt_xent_loss(z1, torch.randn(4, 8), temperature=0.5)
    out["loss"].backward()
    assert z1.grad is not None and z1.grad.abs().sum() > 0
