"""Pure NumPy detector-response primitives shared by training and inference."""

from __future__ import annotations

import numpy as np


def gamma_kernel(
    length: int,
    kappa: float = 3.2,
    beta: float = 0.12,
    *,
    normalization: str = "l2",
) -> np.ndarray:
    """Return a normalized causal discrete Gamma-family pulse."""

    if length < 2:
        raise ValueError("length must be at least 2")
    if kappa <= 0 or beta <= 0:
        raise ValueError("kappa and beta must be positive")
    t = np.arange(length, dtype=np.float64)
    h = np.zeros_like(t)
    h[1:] = np.exp(kappa * np.log(t[1:]) - beta * t[1:])
    if normalization == "l2":
        denom = np.linalg.norm(h)
    elif normalization == "l1":
        denom = h.sum()
    elif normalization == "peak":
        denom = h.max()
    else:
        raise ValueError(f"unknown normalization: {normalization}")
    if not np.isfinite(denom) or denom <= 0:
        raise FloatingPointError("invalid Gamma kernel normalization")
    return (h / denom).astype(np.float32)
