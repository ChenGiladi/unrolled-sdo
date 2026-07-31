#!/usr/bin/env python3
"""Generate data-only inputs for the frozen controlled benchmark.

This module deliberately imports no inference, training, baseline, scoring, or
result code. It writes signals and simulator truth only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "benchmark_config.json"
ALLOWED_SIMULATOR_KEYS = {
    "length",
    "kernel_length",
    "sample_rate_hz",
    "mean_events",
    "empty_probability",
    "noise_sigma_scaled",
    "signal_scale_adc",
    "energy_keV_per_adc",
    "kappa_mean",
    "kappa_std",
    "beta_mean",
    "beta_std",
    "max_events",
    "edge_guard",
    "right_guard",
    "minimum_spacing",
}


@dataclass(frozen=True)
class SimulatorConfig:
    length: int
    kernel_length: int
    sample_rate_hz: float
    mean_events: float
    empty_probability: float
    noise_sigma_scaled: float
    signal_scale_adc: float
    energy_keV_per_adc: float
    kappa_mean: float
    kappa_std: float
    beta_mean: float
    beta_std: float
    max_events: int
    edge_guard: int
    right_guard: int
    minimum_spacing: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "protocol_name",
        "protocol_status",
        "freeze",
        "splits",
        "deployment_timing_corpus",
        "simulator",
        "regimes",
        "evaluation_contract",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"config missing required keys: {sorted(missing)}")
    if config["schema_version"] != "2.0":
        raise ValueError("schema_version must be 2.0")
    if config["protocol_name"] != "controlled_benchmark_v2":
        raise ValueError("unexpected protocol_name")
    simulator = config["simulator"]
    missing_simulator = ALLOWED_SIMULATOR_KEYS - set(simulator)
    if missing_simulator:
        raise ValueError(f"simulator missing keys: {sorted(missing_simulator)}")
    unknown_overrides: set[str] = set()
    names: list[str] = []
    for regime in config["regimes"]:
        names.append(str(regime["name"]))
        unknown_overrides.update(set(regime["overrides"]) - ALLOWED_SIMULATOR_KEYS)
    if len(names) != len(set(names)) or not names:
        raise ValueError("regime names must be nonempty and unique")
    if unknown_overrides:
        raise ValueError(f"unknown simulator overrides: {sorted(unknown_overrides)}")
    mixture = simulator.get("energy_mixture", {})
    for key in ("weights", "means_keV", "stds_keV"):
        if len(mixture.get(key, [])) != 3:
            raise ValueError(f"energy_mixture.{key} must have three values")
    weights = np.asarray(mixture["weights"], dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("energy mixture weights must be nonnegative and sum to one")
    deployment = config["deployment_timing_corpus"]
    required_deployment = {
        "status",
        "purpose",
        "seed",
        "n_traces",
        "independent_trace_seed_stride",
        "simulator",
        "timing_scope",
    }
    missing_deployment = required_deployment - set(deployment)
    if missing_deployment:
        raise ValueError(
            f"deployment timing corpus missing keys: {sorted(missing_deployment)}"
        )
    deployment_simulator = deployment["simulator"]
    missing_deployment_simulator = ALLOWED_SIMULATOR_KEYS - set(
        deployment_simulator
    )
    if missing_deployment_simulator:
        raise ValueError(
            "deployment simulator missing keys: "
            f"{sorted(missing_deployment_simulator)}"
        )
    deployment_mixture = deployment_simulator.get("energy_mixture", {})
    for key in ("weights", "means_keV", "stds_keV"):
        if len(deployment_mixture.get(key, [])) != 3:
            raise ValueError(
                f"deployment energy_mixture.{key} must have three values"
            )
    if deployment.get("n_traces") != 8:
        raise ValueError("deployment timing corpus must contain exactly 8 traces")
    if deployment.get("independent_trace_seed_stride", 0) < 1:
        raise ValueError("deployment trace seed stride must be positive")
    timing_scope = deployment["timing_scope"]
    if timing_scope.get("classical_sdo_comparison_permitted") is not False:
        raise ValueError("deployment corpus must prohibit classical-SDO comparison")
    if timing_scope.get("headline_speedup_permitted") is not False:
        raise ValueError("deployment corpus must prohibit a headline speedup ratio")
    return config


def validate_frozen(config: dict[str, Any]) -> None:
    if config["protocol_status"] != "frozen":
        raise ValueError(
            "benchmark protocol is not frozen; use --smoke-test only, or freeze "
            "the config and method hashes before generating benchmark inputs"
        )
    freeze = config["freeze"]
    hash_fields = (
        "model_sha256",
        "iterative_sdo_source_sha256",
        "unrolled_inference_source_sha256",
        "preprocessing_source_sha256",
        "scoring_source_sha256",
        "environment_lock_sha256",
    )
    for field in hash_fields:
        value = freeze.get(field)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"freeze.{field} must be a 64-character SHA-256")
        int(value, 16)
    for field in ("frozen_by", "frozen_utc"):
        if not isinstance(freeze.get(field), str) or not freeze[field].strip():
            raise ValueError(f"freeze.{field} must be recorded")
    split = config["splits"]
    for field in (
        "validation_seed",
        "test_seed",
        "validation_per_regime",
        "test_per_regime",
    ):
        if not isinstance(split.get(field), int) or split[field] < 1:
            raise ValueError(f"splits.{field} must be a positive integer")
    if split["validation_seed"] == split["test_seed"]:
        raise ValueError("validation_seed and test_seed must differ")
    deployment = config["deployment_timing_corpus"]
    if deployment.get("status") != "frozen":
        raise ValueError("deployment timing corpus status must be frozen")
    if not isinstance(deployment.get("seed"), int) or deployment["seed"] < 1:
        raise ValueError("deployment timing corpus seed must be a positive integer")
    if deployment["seed"] in {
        split["validation_seed"],
        split["test_seed"],
    }:
        raise ValueError("deployment seed must differ from validation/test seeds")


def gamma_kernel(length: int, kappa: float, beta: float) -> np.ndarray:
    if length < 2 or kappa <= 0 or beta <= 0:
        raise ValueError("invalid Gamma-kernel parameters")
    time = np.arange(length, dtype=np.float64)
    kernel = np.zeros_like(time)
    kernel[1:] = np.exp(kappa * np.log(time[1:]) - beta * time[1:])
    norm = kernel.sum()
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError("invalid Gamma-kernel normalization")
    return (kernel / norm).astype(np.float32)


def draw_positions(
    rng: np.random.Generator,
    n_events: int,
    config: SimulatorConfig,
) -> np.ndarray:
    if n_events == 0:
        return np.empty(0, dtype=np.int64)
    available = np.arange(
        config.edge_guard,
        config.length - config.right_guard,
        dtype=np.int64,
    )
    if available.size == 0:
        raise ValueError("guards leave no valid event positions")
    max_events = 1 + max(
        0,
        (int(available[-1]) - int(available[0]))
        // max(1, config.minimum_spacing),
    )
    n_events = min(n_events, max_events)
    positions = np.empty(0, dtype=np.int64)
    for _ in range(100):
        positions = np.sort(rng.choice(available, size=n_events, replace=False))
        if (
            positions.size < 2
            or np.min(np.diff(positions)) >= config.minimum_spacing
        ):
            return positions
    return positions


def simulate_one(
    rng: np.random.Generator,
    config: SimulatorConfig,
    mixture: dict[str, list[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if rng.random() < config.empty_probability:
        n_events = 0
    else:
        n_events = int(
            np.clip(rng.poisson(config.mean_events), 1, config.max_events)
        )
    positions = draw_positions(rng, n_events, config)
    weights = np.asarray(mixture["weights"], dtype=np.float64)
    means = np.asarray(mixture["means_keV"], dtype=np.float64)
    stds = np.asarray(mixture["stds_keV"], dtype=np.float64)
    components = rng.choice(3, size=n_events, p=weights)
    energies = np.maximum(rng.normal(means[components], stds[components]), 10.0)
    kappas = np.maximum(
        rng.normal(config.kappa_mean, config.kappa_std, n_events),
        0.5,
    )
    betas = np.maximum(
        rng.normal(config.beta_mean, config.beta_std, n_events),
        0.01,
    )

    signal = np.zeros(config.length, dtype=np.float64)
    truth_code = np.zeros(config.length, dtype=np.float64)
    for position, energy, kappa, beta in zip(
        positions,
        energies,
        kappas,
        betas,
    ):
        kernel_l1 = gamma_kernel(
            config.kernel_length,
            float(kappa),
            float(beta),
        ).astype(np.float64)
        kernel_l2_norm = np.linalg.norm(kernel_l1)
        kernel_l2 = kernel_l1 / kernel_l2_norm
        area_adc = float(energy) / config.energy_keV_per_adc
        coefficient = (
            area_adc * kernel_l2_norm / config.signal_scale_adc
        )
        start = int(position)
        end = min(config.length, start + config.kernel_length)
        signal[start:end] += coefficient * kernel_l2[: end - start]
        truth_code[start] += coefficient
    signal += rng.normal(
        0.0,
        config.noise_sigma_scaled,
        size=config.length,
    )
    return (
        signal.astype(np.float32),
        truth_code.astype(np.float32),
        positions.astype(np.int64),
        energies.astype(np.float64),
    )


def make_simulator_config(values: dict[str, Any]) -> SimulatorConfig:
    fields = {key: values[key] for key in ALLOWED_SIMULATOR_KEYS}
    config = SimulatorConfig(**fields)
    if config.length < 16 or config.kernel_length < 2:
        raise ValueError("trace and kernel lengths are too small")
    if config.right_guard < config.kernel_length:
        raise ValueError("right_guard must be at least kernel_length")
    if not 0 <= config.empty_probability <= 1:
        raise ValueError("empty_probability must be in [0, 1]")
    if config.max_events < 1 or config.mean_events < 0:
        raise ValueError("event-count parameters are invalid")
    return config


def pad_ragged(
    values: list[np.ndarray],
    *,
    fill: int | float,
    dtype: np.dtype[Any] | type,
) -> np.ndarray:
    width = max(1, max((value.size for value in values), default=0))
    output = np.full((len(values), width), fill, dtype=dtype)
    for row, value in enumerate(values):
        if value.size:
            output[row, : value.size] = value
    return output


def generate_group(
    *,
    split: str,
    regime_name: str,
    n_examples: int,
    seed: int,
    simulator: SimulatorConfig,
    mixture: dict[str, list[float]],
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    signals: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    for _ in range(n_examples):
        signal, code, event_positions, event_energies = simulate_one(
            rng,
            simulator,
            mixture,
        )
        signals.append(signal)
        codes.append(code)
        positions.append(event_positions)
        energies.append(event_energies)
    return {
        "trace_ids": np.asarray(
            [
                f"cbv2_{split}_{regime_name}_{index:05d}"
                for index in range(n_examples)
            ]
        ),
        "signal": np.stack(signals).astype(np.float32),
        "truth_code": np.stack(codes).astype(np.float32),
        "truth_positions": pad_ragged(
            positions,
            fill=-1,
            dtype=np.int64,
        ),
        "truth_energies_keV": pad_ragged(
            energies,
            fill=np.nan,
            dtype=np.float64,
        ),
        "truth_count": np.asarray(
            [value.size for value in positions],
            dtype=np.int64,
        ),
    }


def generate_deployment_group(
    *,
    n_examples: int,
    base_seed: int,
    seed_stride: int,
    simulator: SimulatorConfig,
    mixture: dict[str, list[float]],
) -> tuple[dict[str, np.ndarray], list[int]]:
    signals: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    trace_seeds: list[int] = []
    for index in range(n_examples):
        trace_seed = int(base_seed + seed_stride * index)
        trace_seeds.append(trace_seed)
        rng = np.random.default_rng(trace_seed)
        signal, code, event_positions, event_energies = simulate_one(
            rng,
            simulator,
            mixture,
        )
        signals.append(signal)
        codes.append(code)
        positions.append(event_positions)
        energies.append(event_energies)
    return (
        {
            "trace_ids": np.asarray(
                [
                    f"cbv2_deployment_nominal_{index:05d}"
                    for index in range(n_examples)
                ]
            ),
            "signal": np.stack(signals).astype(np.float32),
            "truth_code": np.stack(codes).astype(np.float32),
            "truth_positions": pad_ragged(
                positions,
                fill=-1,
                dtype=np.int64,
            ),
            "truth_energies_keV": pad_ragged(
                energies,
                fill=np.nan,
                dtype=np.float64,
            ),
            "truth_count": np.asarray(
                [value.size for value in positions],
                dtype=np.int64,
            ),
        },
        trace_seeds,
    )


def ensure_empty_output(output: Path) -> None:
    if output.exists() and any(path.is_file() for path in output.rglob("*")):
        raise FileExistsError(
            f"output is not empty: {output}; use a new directory"
        )
    output.mkdir(parents=True, exist_ok=True)


def write_group(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {
        "path": path.as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "arrays": {
            name: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": sha256_array(value),
            }
            for name, value in sorted(arrays.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="benchmark config JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new empty directory for generated inputs",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="exercise schemas with non-benchmark seeds while config is a draft",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.smoke_test:
        split_settings = {
            "validation_seed": 24681357,
            "test_seed": 975318642,
            "validation_per_regime": 2,
            "test_per_regime": 3,
        }
        deployment_seed = 314159265
        status = "smoke_test_only_not_benchmark_data"
    else:
        validate_frozen(config)
        split_settings = config["splits"]
        deployment_seed = int(config["deployment_timing_corpus"]["seed"])
        status = "frozen_benchmark_inputs"

    output = args.output.resolve()
    ensure_empty_output(output)
    simulator_values = config["simulator"]
    mixture = simulator_values["energy_mixture"]
    files: list[dict[str, Any]] = []
    seeds: dict[str, dict[str, int]] = {}
    for split in ("validation", "test"):
        split_seed = int(split_settings[f"{split}_seed"])
        seeds[split] = {}
        for index, regime in enumerate(config["regimes"]):
            name = str(regime["name"])
            values = dict(simulator_values)
            values.update(regime["overrides"])
            simulator = make_simulator_config(values)
            regime_seed = split_seed + 1009 * index
            seeds[split][name] = regime_seed
            arrays = generate_group(
                split=split,
                regime_name=name,
                n_examples=int(split_settings[f"{split}_per_regime"]),
                seed=regime_seed,
                simulator=simulator,
                mixture=mixture,
            )
            file_path = output / split / f"synthetic_{split}_{name}.npz"
            record = write_group(file_path, arrays)
            record["path"] = file_path.relative_to(output).as_posix()
            files.append(record)

    deployment = config["deployment_timing_corpus"]
    deployment_values = deployment["simulator"]
    deployment_simulator = make_simulator_config(deployment_values)
    deployment_arrays, deployment_trace_seeds = generate_deployment_group(
        n_examples=int(deployment["n_traces"]),
        base_seed=deployment_seed,
        seed_stride=int(deployment["independent_trace_seed_stride"]),
        simulator=deployment_simulator,
        mixture=deployment_values["energy_mixture"],
    )
    deployment_path = (
        output / "deployment" / "synthetic_deployment_nominal.npz"
    )
    deployment_record = write_group(deployment_path, deployment_arrays)
    deployment_record["path"] = deployment_path.relative_to(output).as_posix()
    deployment_record["purpose"] = (
        "Unrolled-SDO streaming throughput and length-scaling only"
    )
    deployment_record["classical_sdo_comparison_permitted"] = False
    files.append(deployment_record)

    manifest = {
        "schema_version": "2.0",
        "status": status,
        "contains_algorithm_outcomes": False,
        "config_path": config_path.name,
        "config_sha256": sha256_file(config_path),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "validation_per_regime": int(
            split_settings["validation_per_regime"]
        ),
        "test_per_regime": int(split_settings["test_per_regime"]),
        "regime_seeds": seeds,
        "deployment_trace_seeds": deployment_trace_seeds,
        "deployment_classical_sdo_comparison_permitted": False,
        "files": files,
    }
    manifest_path = output / "INPUT_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"generated {len(files)} input files; "
        f"manifest: {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
