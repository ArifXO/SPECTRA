"""two_views: feature-mask + Gaussian noise + mixup (the validated KPCL view generator).

Strengths come from Hydra (cfg.aug); see Deviations D0.1 for the numeric defaults.
R3 identity contract: ALL strengths 0 -> both views equal the input exactly (each
augmentation step is skipped entirely, consuming no RNG, when its strength is 0).
Mixup uses lam ~ U(1 - alpha, 1) toward a shuffled partner, so the identity is dominant
and alpha=0 degenerates to the exact identity.
"""
from __future__ import annotations

import torch


def _augment(x: torch.Tensor, mask_prob: float, noise_std: float, mixup_alpha: float) -> torch.Tensor:
    if mask_prob > 0:
        x = x * (torch.rand_like(x) >= mask_prob)
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)
    if mixup_alpha > 0:
        perm = torch.randperm(x.shape[0], device=x.device)
        lam = 1.0 - mixup_alpha * torch.rand(x.shape[0], 1, device=x.device)
        x = lam * x + (1.0 - lam) * x[perm]
    return x


def two_views(
    x: torch.Tensor, mask_prob: float, noise_std: float, mixup_alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two independently augmented views of x (B, D)."""
    return (
        _augment(x, mask_prob, noise_std, mixup_alpha),
        _augment(x, mask_prob, noise_std, mixup_alpha),
    )
