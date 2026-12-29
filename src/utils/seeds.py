"""Seed management."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seeds(seed: int) -> None:
    """Seed every source of randomness the pipeline touches."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def rng(seed: int) -> np.random.Generator:
    """Return an explicit, independent generator."""
    return np.random.default_rng(seed)
