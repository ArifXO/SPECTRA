"""Global seeding for python/numpy/torch (CPU and CUDA RNG streams)."""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed python, numpy, and torch (incl. all CUDA devices).

    Note (Playbook hardware section): GPU RNG streams differ from CPU streams, so all
    arms of any comparison must run on the same device — seeding alone does not make
    CPU and GPU runs comparable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
