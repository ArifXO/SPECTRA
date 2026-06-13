"""BCE linear probe on frozen embeddings; macro-AUROC + mAP on BOTH val and test.

R5: VAL is the lambda-selection signal; TEST is consulted exactly once per gate.
Labels degenerate in an eval split (all-positive or all-negative there) are SKIPPED —
their AUROC/AP is undefined, not zero — and the skip counts are reported.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn


def _scores(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, int]:
    """(macro_auroc, mAP, n_skipped) over non-degenerate labels of one eval split."""
    aurocs, aps, skipped = [], [], 0
    for j in range(y_true.shape[1]):
        col = y_true[:, j]
        if col.min() == col.max():  # degenerate in this split: undefined, not zero
            skipped += 1
            continue
        aurocs.append(roc_auc_score(col, y_score[:, j]))
        aps.append(average_precision_score(col, y_score[:, j]))
    if not aurocs:
        raise ValueError("All labels degenerate in eval split — probe scores undefined (R9)")
    return float(np.mean(aurocs)), float(np.mean(aps)), skipped


def linear_probe(
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 100,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Train Linear(dim -> L) with BCEWithLogits on frozen h_train; score val + test."""
    device = h_train.device
    probe = nn.Linear(h_train.shape[1], y_train.shape[1]).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    n = h_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            bce(probe(h_train[idx]), y_train[idx]).backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        val_logits = probe(h_val).cpu().numpy()
        test_logits = probe(h_test).cpu().numpy()
    val_auroc, val_map, val_skip = _scores(y_val.cpu().numpy(), val_logits)
    test_auroc, test_map, test_skip = _scores(y_test.cpu().numpy(), test_logits)
    return {
        "val_macro_auroc": val_auroc,
        "val_map": val_map,
        "test_macro_auroc": test_auroc,
        "test_map": test_map,
        "val_skipped_labels": val_skip,
        "test_skipped_labels": test_skip,
    }
