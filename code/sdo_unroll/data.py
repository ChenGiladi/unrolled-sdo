"""Deterministic synthetic and local-file data utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .physics import gamma_kernel


@dataclass(frozen=True)
class SyntheticConfig:
    length: int = 512
    kernel_length: int = 128
    mean_events: float = 0.6
    empty_probability: float = 0.12
    noise_sigma_scaled: float = 0.06
    signal_scale_adc: float = 200.0
    energy_keV_per_adc: float = 0.089
    kappa_mean: float = 3.2
    kappa_std: float = 0.30
    beta_mean: float = 0.12
    beta_std: float = 0.02
    max_events: int = 2
    edge_guard: int = 8
    right_guard: int = 0
    minimum_spacing: int = 96


CS137_WEIGHTS = np.asarray([0.15, 0.70, 0.15], dtype=np.float64)
CS137_MEANS_KEV = np.asarray([58.0, 662.0, 1200.0], dtype=np.float64)
CS137_STDS_KEV = np.asarray([15.0, 20.0, 15.0], dtype=np.float64)


def _draw_positions(
    rng: np.random.Generator,
    n_events: int,
    length: int,
    guard: int,
    right_guard: int,
    minimum_spacing: int,
) -> np.ndarray:
    if n_events == 0:
        return np.empty(0, dtype=np.int64)
    available = np.arange(guard, length - right_guard, dtype=np.int64)
    if available.size == 0:
        raise ValueError("guards leave no valid event positions")
    max_events = 1 + max(0, (int(available[-1]) - int(available[0])) // max(1, minimum_spacing))
    n_events = min(n_events, max_events)
    for _ in range(100):
        p = np.sort(rng.choice(available, size=n_events, replace=False))
        if p.size < 2 or np.min(np.diff(p)) >= minimum_spacing:
            return p
    return p


def simulate_example(
    rng: np.random.Generator,
    config: SyntheticConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Generate one trace and its sparse L2-kernel coefficient target."""

    if rng.random() < config.empty_probability:
        n_events = 0
    else:
        n_events = int(np.clip(rng.poisson(config.mean_events), 1, config.max_events))
    positions = _draw_positions(
        rng,
        n_events,
        config.length,
        config.edge_guard,
        config.right_guard or config.kernel_length,
        config.minimum_spacing,
    )
    components = rng.choice(3, size=n_events, p=CS137_WEIGHTS)
    energies = np.maximum(
        rng.normal(CS137_MEANS_KEV[components], CS137_STDS_KEV[components]),
        10.0,
    )
    kappas = np.maximum(rng.normal(config.kappa_mean, config.kappa_std, n_events), 0.5)
    betas = np.maximum(rng.normal(config.beta_mean, config.beta_std, n_events), 0.01)

    y = np.zeros(config.length, dtype=np.float64)
    x = np.zeros(config.length, dtype=np.float64)
    for position, energy, kappa, beta in zip(positions, energies, kappas, betas):
        h_l1 = gamma_kernel(config.kernel_length, float(kappa), float(beta), normalization="l1").astype(np.float64)
        h_l2_norm = np.linalg.norm(h_l1)
        h_l2 = h_l1 / h_l2_norm
        area_adc = float(energy) / config.energy_keV_per_adc
        coefficient = area_adc * h_l2_norm / config.signal_scale_adc
        end = min(config.length, int(position) + config.kernel_length)
        y[int(position) : end] += coefficient * h_l2[: end - int(position)]
        x[int(position)] += coefficient
    y += rng.normal(0.0, config.noise_sigma_scaled, size=config.length)
    metadata = {
        "positions": positions,
        "energies_keV": energies,
        "kappas": kappas,
        "betas": betas,
    }
    return y.astype(np.float32), x.astype(np.float32), metadata


def make_dataset(
    n_examples: int,
    *,
    seed: int,
    config: SyntheticConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(seed)
    y = np.empty((n_examples, cfg.length), dtype=np.float32)
    x = np.empty_like(y)
    for i in range(n_examples):
        y[i], x[i], _ = simulate_example(rng, cfg)
    return y, x


def load_cs137_trace(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the local 10 s surrogate trace and consensus generator labels."""

    root = Path(data_dir)
    trace = np.load(root / "cs137_trace_10s.npy", mmap_mode="r")
    table = np.genfromtxt(
        root / "cs137_annotations_multiwindow.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8-sig",
    )
    return trace, table
