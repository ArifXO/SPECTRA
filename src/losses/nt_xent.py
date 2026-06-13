"""NT-Xent over the 2B batch; identical math to the prior repos; R7 dict.

Pitfall 1: inputs are L2-normalized with the norm clamped at 1e-12.
R7: curv/feat components are present as 0.0 tensors even though this loss has no such
terms, so CSV schemas are identical across arms.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> dict[str, torch.Tensor]:
    """SimCLR NT-Xent: positives are (i, i+B); all other 2B-2 rows are negatives."""
    B = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    sim = z @ z.T  # cosine similarities, (2B, 2B)
    logits = sim / temperature
    eye = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))

    targets = torch.arange(2 * B, device=z.device).roll(B)  # i <-> i+B
    loss = F.cross_entropy(logits, targets)

    if torch.isnan(loss):
        raise RuntimeError(
            f"NaN in NT-Xent: temperature={temperature}, "
            f"max_sim={sim.masked_fill(eye, float('-inf')).max().item():.6g} (R9)"
        )

    pos_sim = sim[torch.arange(2 * B, device=z.device), targets]
    neg_mask = ~(eye | torch.zeros_like(eye).index_put_(
        (torch.arange(2 * B, device=z.device), targets), torch.tensor(True, device=z.device)
    ))
    zero = torch.zeros((), device=z.device)
    return {
        "loss": loss,
        "info_nce_component": loss.detach(),
        "curv_component": zero,
        "feat_component": zero,
        "lambda_c": zero,
        "lambda_f": zero,
        "temperature": torch.as_tensor(float(temperature), device=z.device),
        "pos_sim_mean": pos_sim.mean().detach(),
        "neg_sim_mean": sim[neg_mask].mean().detach(),
    }
