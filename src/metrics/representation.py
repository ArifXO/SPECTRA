"""Alignment, uniformity, effective_rank — mechanism diagnostics, NEVER gate inputs."""
from __future__ import annotations

import torch


def _normalize(z: torch.Tensor) -> torch.Tensor:
    return z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)


def alignment(z1: torch.Tensor, z2: torch.Tensor, alpha: float = 2.0) -> float:
    """Wang & Isola: E ||z1 - z2||^alpha over positive pairs (normalized)."""
    return (_normalize(z1) - _normalize(z2)).norm(dim=1).pow(alpha).mean().item()


def uniformity(z: torch.Tensor, t: float = 2.0) -> float:
    """Wang & Isola: log E exp(-t ||zi - zj||^2) over all pairs (normalized)."""
    sq = torch.pdist(_normalize(z)).pow(2)
    return torch.logsumexp(-t * sq, dim=0).item() - float(torch.log(torch.tensor(float(sq.numel()))))


def effective_rank(h: torch.Tensor) -> float:
    """exp(entropy of normalized singular values) of the centered embedding matrix."""
    s = torch.linalg.svdvals(h - h.mean(dim=0, keepdim=True))
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    return torch.exp(-(p * p.log()).sum()).item()
