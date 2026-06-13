"""Stage 3 R3: zero-strength augmentation is the exact identity; views differ otherwise."""
import torch

from src.augmenters.standard import two_views


def test_zero_strength_identity_exact():
    x = torch.randn(16, 10)
    v1, v2 = two_views(x, mask_prob=0.0, noise_std=0.0, mixup_alpha=0.0)
    assert torch.equal(v1, x) and torch.equal(v2, x)


def test_nonzero_strength_produces_distinct_views():
    torch.manual_seed(0)
    x = torch.randn(16, 10)
    v1, v2 = two_views(x, mask_prob=0.2, noise_std=0.1, mixup_alpha=0.2)
    assert v1.shape == v2.shape == x.shape
    assert not torch.equal(v1, x)
    assert not torch.equal(v1, v2)
