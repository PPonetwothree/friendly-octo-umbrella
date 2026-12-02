"""Seed every random number generator the project uses."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch arrives in Phase 4
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
