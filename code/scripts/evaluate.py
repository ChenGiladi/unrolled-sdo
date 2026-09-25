#!/usr/bin/env python3
"""Evaluate exported FullSDOUnroll parameters without test-set tuning.

Run this script from any working directory.  Relative command-line paths are
resolved by the shell; defaults are anchored to the code-package directory.
The model input is the exported JSON produced by ``scripts/train.py``--the
PyTorch checkpoint is intentionally not loaded.

The synthetic protocol uses independent traces in four fixed regimes:
nominal, elevated noise, pulse-shape mismatch, and pile-up.  Nominal generator
settings are read from the model's adjacent ``run_metadata.json`` when it is
available.  One global event threshold per method is selected on *nominal
validation traces only*, then frozen for every stress-test trace and optional
local Cs-137 window.  Supplying ``--cs137-data-dir`` evaluates the ten
predefined 0.5 s windows; those windows never participate in threshold
selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from sdo_unroll.baselines import (  # noqa: E402
    adaptive_deconvolution,
    causal_convolution_numpy,
    connected_component_amplitudes,
    matched_filter,
    nonnegative_ista,
)
from sdo_unroll.data import SyntheticConfig, simulate_example  # noqa: E402
from sdo_unroll.inference import find_events, infer_numpy  # noqa: E402
from sdo_unroll.metrics import match_events  # noqa: E402


METHODS = ("full_sdo_unroll", "matched_filter", "nonnegative_ista")
LOCKED_CS137_WINDOWS = (1, 2, 5, 6, 10, 11, 14, 15, 19, 20)


@dataclass
class TraceRecord:
    trace_id: str
    dataset: str
    split: str
    regime: str
    signal: np.ndarray
    truth_positions: np.ndarray
    truth_energies_kev: np.ndarray
    truth_code: np.ndarray | None
    sample_rate_hz: float
    signal_scale_adc: float
    energy_kev_per_adc: float
    source_start_sample: int | None = None
    source_window: int | None = None


@dataclass
class InferenceRecord:
    score: np.ndarray
    code: np.ndarray
    reconstruction: np.ndarray
    kernel: np.ndarray
    runtime_seconds: float
    native_lambda_delta: float
    extras: dict[str, float]


@dataclass
class ProcessedPrediction:
    trace: TraceRecord
    inference: InferenceRecord
    predicted_positions: np.ndarray
    predicted_scores: np.ndarray
    predicted_peak_coefficients: np.ndarray
    predicted_coefficients: np.ndarray
    predicted_energies_kev: np.ndarray
    pairs: list[tuple[int, int]]
    event_reconstruction_sse: float
    raw_reconstruction_sse: float
    signal_energy: float
    energy_errors_kev: np.ndarray
    energy_percentage_errors: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        required=True,
        help="exported FullSDOUnroll JSON (not a .pt checkpoint)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CODE_ROOT / "results" / "evaluation",
        help="new or empty directory for all measured artifacts",
    )
    parser.add_argument(
        "--cs137-data-dir",
        type=Path,
        default=None,
        help=(
            "optional directory containing cs137_trace_10s.npy, "
            "cs137_annotations_multiwindow.csv, and preferably metadata.json"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--validation-per-regime", type=int, default=64)
    parser.add_argument("--test-per-regime", type=int, default=256)
    parser.add_argument(
        "--length",
        type=int,
        default=None,
        help="synthetic trace length; inferred from adjacent training metadata, else 512",
    )
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--minimum-distance", type=int, default=5)
    parser.add_argument("--threshold-grid-size", type=int, default=96)
    parser.add_argument(
        "--full-sdo-score",
        choices=("code", "alpha"),
        default="code",
        help="event-detection score for FullSDOUnroll; code is the deployable default",
    )
    parser.add_argument(
        "--threshold-selection-regimes",
        nargs="+",
        choices=("nominal", "noise", "shape_mismatch", "pile_up"),
        default=("nominal",),
        help="validation regimes pooled for threshold calibration",
    )
    parser.add_argument("--ista-iterations", type=int, default=80)
    parser.add_argument("--ista-lambda-factor", type=float, default=1.0)
    parser.add_argument("--ista-step-safety", type=float, default=0.98)
    parser.add_argument("--runtime-repeats", type=int, default=3)
    parser.add_argument("--sample-rate-hz", type=float, default=1_000_000.0)
    parser.add_argument(
        "--signal-scale-adc",
        type=float,
        default=None,
        help="trace scaling; inferred from adjacent training metadata, else 200",
    )
    parser.add_argument(
        "--energy-kev-per-adc",
        type=float,
        default=None,
        help="synthetic calibration; inferred from adjacent training metadata, else 0.089",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="cap dataset/grid/ISTA sizes for a fast end-to-end integrity run",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help=(
            "stop after frozen-threshold validation metrics; use this mode for model "
            "selection without generating or inspecting test or locked-window results"
        ),
    )
    return parser.parse_args()


def effective_settings(
    args: argparse.Namespace,
    *,
    default_length: int,
) -> dict[str, int | float | bool]:
    settings: dict[str, int | float | bool] = {
        "validation_per_regime": args.validation_per_regime,
        "test_per_regime": args.test_per_regime,
        "length": default_length if args.length is None else args.length,
        "threshold_grid_size": args.threshold_grid_size,
        "ista_iterations": args.ista_iterations,
        "runtime_repeats": args.runtime_repeats,
        "signal_scale_adc": args.signal_scale_adc,
        "energy_kev_per_adc": args.energy_kev_per_adc,
        "smoke": bool(args.smoke),
    }
    if args.smoke:
        settings["validation_per_regime"] = min(int(settings["validation_per_regime"]), 4)
        settings["test_per_regime"] = min(int(settings["test_per_regime"]), 8)
        settings["threshold_grid_size"] = min(int(settings["threshold_grid_size"]), 24)
        settings["ista_iterations"] = min(int(settings["ista_iterations"]), 8)
        settings["runtime_repeats"] = 1
    for key in (
        "validation_per_regime",
        "test_per_regime",
        "length",
        "threshold_grid_size",
        "ista_iterations",
        "runtime_repeats",
    ):
        if int(settings[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if args.tolerance < 0 or args.minimum_distance < 1:
        raise ValueError("tolerance must be nonnegative and minimum-distance positive")
    if args.signal_scale_adc <= 0 or args.energy_kev_per_adc <= 0 or args.sample_rate_hz <= 0:
        raise ValueError("scale, calibration, and sample rate must be positive")
    return settings


def prepare_output_directory(path: Path) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output}. Use a new directory to avoid stale results."
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs").mkdir(exist_ok=True)
    (output / "raw_predictions").mkdir(exist_ok=True)
    return output


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sanitise_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitise_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitise_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return sanitise_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if math.isfinite(item) else None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(sanitise_json(value), indent=2, sort_keys=True), encoding="utf-8")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if math.isfinite(item) else ""
    return value


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def energy_stratified_recall(truth_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate truth-event recall in predeclared spectroscopy energy bands."""

    bands = ("low_lt_200_keV", "mid_200_to_900_keV", "high_gt_900_keV")
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in truth_rows:
        key = (str(row["dataset"]), str(row["split"]), str(row["regime"]), str(row["method"]))
        groups.setdefault(key, []).append(row)
    result: list[dict[str, Any]] = []
    for (dataset, split, regime, method), rows in sorted(groups.items()):
        for band in bands:
            selected = [
                row
                for row in rows
                if (
                    float(row["truth_energy_kev"]) < 200.0
                    if band == "low_lt_200_keV"
                    else (
                        200.0 <= float(row["truth_energy_kev"]) <= 900.0
                        if band == "mid_200_to_900_keV"
                        else float(row["truth_energy_kev"]) > 900.0
                    )
                )
            ]
            matched = sum(row["status"] == "matched" for row in selected)
            result.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "regime": regime,
                    "method": method,
                    "energy_band": band,
                    "truth_events": len(selected),
                    "matched_events": matched,
                    "recall": matched / len(selected) if selected else np.nan,
                }
            )
    return result


def _validate_per_atom_export(parameters: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """Validate an exported PerAtomSDOUnroll JSON and return its shared kernel."""

    if parameters.get("variant") != "per_atom_deconvolution":
        raise ValueError("expected the per_atom_deconvolution PerAtomSDOUnroll variant")
    layers = int(parameters.get("n_layers", 0))
    for key in ("steps_alpha", "steps_energy", "sparsity_scales", "steps_theta", "shrinkage"):
        values = np.asarray(parameters.get(key, []), dtype=np.float64).reshape(-1)
        if layers < 1 or values.size != layers or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"invalid exported parameter array: {key}")
    eps_scales = np.asarray(parameters.get("eps_scales", []), dtype=np.float64).reshape(-1)
    if eps_scales.size != layers + 1 or not np.all(np.isfinite(eps_scales)) or np.any(eps_scales <= 0):
        raise ValueError("invalid exported parameter array: eps_scales")
    if parameters.get("preconditioner") not in {"wiener", "adjoint"}:
        raise ValueError("invalid preconditioner")
    if parameters.get("shape_mode") not in {"per_atom", "shared"}:
        raise ValueError("invalid shape_mode")
    kernel = np.asarray(parameters.get("kernel", []), dtype=np.float64).reshape(-1)
    if kernel.size < 2 or kernel.size != int(parameters.get("kernel_length", -1)):
        raise ValueError("exported kernel is invalid")
    kernel /= np.linalg.norm(kernel)
    bank = np.asarray(parameters.get("initialization_bank", []), dtype=np.float64)
    bank_theta = np.asarray(parameters.get("bank_theta", []), dtype=np.float64)
    if bank.ndim != 2 or bank.shape[1] != kernel.size or bank_theta.shape != (bank.shape[0], 2):
        raise ValueError("invalid initialization bank")
    for key in ("detection_level", "temperature", "kappa", "beta"):
        value = float(np.asarray(parameters.get(key, np.nan)).reshape(-1)[0])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid positive exported scalar: {key}")
    if not isinstance(parameters.get("kernel_bounds"), dict):
        raise ValueError("exported PerAtomSDOUnroll must include kernel_bounds")
    return parameters, kernel


def load_exported_model(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    model_path = path.expanduser().resolve()
    if model_path.suffix.lower() != ".json" or not model_path.is_file():
        raise FileNotFoundError(f"exported model JSON not found: {model_path}")
    parameters = json.loads(model_path.read_text(encoding="utf-8"))
    if parameters.get("model") == "PerAtomSDOUnroll":
        return _validate_per_atom_export(parameters)
    if parameters.get("model") != "FullSDOUnroll":
        raise ValueError("evaluation requires an exported FullSDOUnroll JSON")
    if parameters.get("variant") != "alpha_energy_poisson":
        raise ValueError("expected the alpha_energy_poisson FullSDOUnroll variant")
    layers = int(parameters.get("n_layers", 0))
    for key in ("steps_alpha", "steps_energy", "sparsity_scales", "steps_theta"):
        values = np.asarray(parameters.get(key, []), dtype=np.float64).reshape(-1)
        if (
            layers < 1
            or values.size != layers
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
        ):
            raise ValueError(f"invalid exported parameter array: {key}")
    kernel = np.asarray(parameters.get("kernel", []), dtype=np.float64).reshape(-1)
    if kernel.size < 2 or not np.all(np.isfinite(kernel)) or np.linalg.norm(kernel) <= 0:
        raise ValueError("exported kernel is invalid")
    kernel /= np.linalg.norm(kernel)
    if int(parameters.get("kernel_length", -1)) != kernel.size:
        raise ValueError("exported kernel_length does not match kernel array")
    for key in ("detection_level", "temperature", "kappa", "beta"):
        value = float(np.asarray(parameters.get(key, np.nan)).reshape(-1)[0])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid positive exported scalar: {key}")
    bounds = parameters.get("kernel_bounds")
    if not isinstance(bounds, dict):
        raise ValueError("exported FullSDOUnroll must include kernel_bounds")
    required_bounds = ("kappa_min", "kappa_max", "beta_min", "beta_max")
    if any(key not in bounds or not np.isfinite(float(bounds[key])) for key in required_bounds):
        raise ValueError("invalid kernel_bounds")
    if not (
        float(bounds["kappa_min"]) < float(bounds["kappa_max"])
        and float(bounds["beta_min"]) < float(bounds["beta_max"])
        and float(bounds["kappa_min"]) <= float(parameters["kappa"]) <= float(bounds["kappa_max"])
        and float(bounds["beta_min"]) <= float(parameters["beta"]) <= float(bounds["beta_max"])
    ):
        raise ValueError("kernel parameters fall outside invalid bounds")
    t = np.arange(kernel.size, dtype=np.float64)
    regenerated = np.zeros_like(t)
    regenerated[1:] = np.exp(
        float(parameters["kappa"]) * np.log(t[1:]) - float(parameters["beta"]) * t[1:]
    )
    regenerated /= np.linalg.norm(regenerated)
    if not np.allclose(kernel, regenerated, atol=3e-6, rtol=3e-6):
        raise ValueError("exported kernel disagrees with exported kappa and beta")
    if int(parameters.get("initialization_peak_radius", -1)) < 0:
        raise ValueError("initialization_peak_radius must be nonnegative")
    if "initialization_bank" in parameters:
        bank = np.asarray(parameters["initialization_bank"], dtype=np.float64)
        if (
            bank.ndim != 2
            or bank.shape[0] < 1
            or bank.shape[1] != kernel.size
            or not np.all(np.isfinite(bank))
            or np.any(np.linalg.norm(bank, axis=1) <= np.finfo(float).eps)
        ):
            raise ValueError("invalid initialization_bank dimensions or values")
    return parameters, kernel


def load_adjacent_training_config(model_path: Path) -> tuple[dict[str, Any] | None, Path | None]:
    metadata_path = model_path.parent / "run_metadata.json"
    if not metadata_path.is_file():
        return None, None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = metadata.get("synthetic_config")
    if not isinstance(config, dict):
        return None, metadata_path
    return config, metadata_path


def regime_definitions(
    *,
    length: int,
    kernel_length: int,
    signal_scale_adc: float,
    energy_kev_per_adc: float,
    nominal_training_config: dict[str, Any] | None,
) -> dict[str, SyntheticConfig]:
    base_values = asdict(SyntheticConfig(length=length, kernel_length=kernel_length))
    if nominal_training_config is not None:
        for key in base_values:
            if key in nominal_training_config:
                base_values[key] = nominal_training_config[key]
    # Length can be explicitly changed for a scaling experiment, but all
    # other nominal generator quantities follow the checkpoint's provenance.
    base_values.update(
        {
            "length": length,
            "kernel_length": kernel_length,
            "signal_scale_adc": signal_scale_adc,
            "energy_keV_per_adc": energy_kev_per_adc,
        }
    )
    base = SyntheticConfig(**base_values)
    return {
        "nominal": base,
        "noise": replace(base, noise_sigma_scaled=2.5 * base.noise_sigma_scaled),
        "shape_mismatch": replace(
            base,
            kappa_mean=base.kappa_mean + 1.2,
            kappa_std=0.22,
            beta_mean=base.beta_mean + 0.04,
            beta_std=0.012,
        ),
        "pile_up": replace(
            base,
            mean_events=5.0,
            empty_probability=0.02,
            max_events=10,
            minimum_spacing=1,
        ),
    }


def generate_synthetic_split(
    split: str,
    n_per_regime: int,
    regimes: dict[str, SyntheticConfig],
    *,
    seed: int,
    sample_rate_hz: float,
) -> tuple[dict[str, list[TraceRecord]], dict[str, int]]:
    if split not in {"validation", "test"}:
        raise ValueError("synthetic split must be validation or test")
    split_offset = 10_000 if split == "validation" else 20_000
    records: dict[str, list[TraceRecord]] = {}
    seeds: dict[str, int] = {}
    for regime_index, (regime, config) in enumerate(regimes.items()):
        regime_seed = int(seed + split_offset + 1_009 * regime_index)
        seeds[regime] = regime_seed
        rng = np.random.default_rng(regime_seed)
        group: list[TraceRecord] = []
        for index in range(n_per_regime):
            signal, true_code, metadata = simulate_example(rng, config)
            positions = np.asarray(metadata["positions"], dtype=np.int64)
            energies = np.asarray(metadata["energies_keV"], dtype=np.float64)
            group.append(
                TraceRecord(
                    trace_id=f"synthetic_{split}_{regime}_{index:05d}",
                    dataset="synthetic",
                    split=split,
                    regime=regime,
                    signal=signal,
                    truth_positions=positions,
                    truth_energies_kev=energies,
                    truth_code=true_code,
                    sample_rate_hz=float(sample_rate_hz),
                    signal_scale_adc=float(config.signal_scale_adc),
                    energy_kev_per_adc=float(config.energy_keV_per_adc),
                )
            )
        records[regime] = group
    return records, seeds


def pad_ragged(
    arrays: Sequence[np.ndarray],
    *,
    fill: int | float,
    dtype: np.dtype[Any] | type,
) -> np.ndarray:
    width = max(1, max((array.size for array in arrays), default=0))
    result = np.full((len(arrays), width), fill, dtype=dtype)
    for row, array in enumerate(arrays):
        if array.size:
            result[row, : array.size] = array
    return result


def save_synthetic_inputs(output: Path, groups: dict[str, list[TraceRecord]]) -> None:
    for regime, records in groups.items():
        if not records:
            continue
        split = records[0].split
        positions = [record.truth_positions for record in records]
        energies = [record.truth_energies_kev for record in records]
        np.savez_compressed(
            output / "inputs" / f"synthetic_{split}_{regime}.npz",
            trace_ids=np.asarray([record.trace_id for record in records]),
            signal=np.stack([record.signal for record in records]).astype(np.float32),
            truth_code=np.stack([record.truth_code for record in records]).astype(np.float32),
            truth_positions=pad_ragged(positions, fill=-1, dtype=np.int64),
            truth_energies_kev=pad_ragged(energies, fill=np.nan, dtype=np.float64),
            truth_count=np.asarray([item.size for item in positions], dtype=np.int64),
        )


def _declared_checksum_status(data_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    status: dict[str, Any] = {}
    declared = (
        metadata.get("checksums", metadata.get("checksums_sha256", {}))
        if isinstance(metadata, dict)
        else {}
    )
    for filename in ("cs137_trace_10s.npy", "cs137_annotations_multiwindow.csv"):
        path = data_dir / filename
        actual = sha256_file(path)
        expected = declared.get(filename)
        match = expected is None or actual.lower() == str(expected).lower()
        status[filename] = {"actual_sha256": actual, "declared_sha256": expected, "matches": match}
        if not match:
            raise ValueError(f"declared checksum differs for locked input: {path}")
    return status


def load_locked_cs137(
    data_dir: Path,
    *,
    signal_scale_adc: float,
    fallback_energy_kev_per_adc: float,
) -> tuple[list[TraceRecord], dict[str, Any]]:
    root = data_dir.expanduser().resolve()
    trace_path = root / "cs137_trace_10s.npy"
    annotations_path = root / "cs137_annotations_multiwindow.csv"
    if not trace_path.is_file() or not annotations_path.is_file():
        raise FileNotFoundError(
            "Cs-137 directory must contain cs137_trace_10s.npy and "
            "cs137_annotations_multiwindow.csv"
        )
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    checksum_status = _declared_checksum_status(root, metadata)

    declared_windows = (
        metadata.get("annotations", {}).get("multiwindow", {}).get("windows")
        if isinstance(metadata, dict)
        else None
    )
    if declared_windows is not None and tuple(int(item) for item in declared_windows) != LOCKED_CS137_WINDOWS:
        raise ValueError("metadata window list does not match the locked ten-window protocol")

    sampling_rate = float(
        metadata.get("trace", {}).get(
            "sampling_rate_hz",
            metadata.get("adc", {}).get("sampling_rate_hz", 1_000_000.0),
        )
    )
    window_duration = float(
        metadata.get("annotations", {}).get("multiwindow", {}).get("window_duration_s", 0.5)
    )
    window_samples = int(round(sampling_rate * window_duration))
    calibration = float(
        metadata.get("calibration", {}).get("energy_keV_per_adc", fallback_energy_kev_per_adc)
    )
    trace = np.load(trace_path, mmap_mode="r")
    if trace.ndim != 1 or trace.size < LOCKED_CS137_WINDOWS[-1] * window_samples:
        raise ValueError("Cs-137 trace is shorter than the locked window protocol requires")
    table = np.genfromtxt(
        annotations_path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8-sig",
    )
    required = {"sample_index", "energy_keV", "window"}
    if table.dtype.names is None or not required.issubset(table.dtype.names):
        raise ValueError(f"annotation table must contain {sorted(required)}")
    consensus_table = table[table["consensus"] == 1] if "consensus" in table.dtype.names else table
    annotation_metadata = metadata.get("annotations", {}).get("multiwindow", {})
    declared_total = annotation_metadata.get(
        "n_events_total", annotation_metadata.get("n_pulses_total")
    )
    locked_rows = consensus_table[np.isin(consensus_table["window"], LOCKED_CS137_WINDOWS)]
    if declared_total is not None and int(declared_total) != int(locked_rows.size):
        raise ValueError("locked annotation row count disagrees with metadata")
    declared_counts = annotation_metadata.get("event_counts_by_window", {})
    for window in LOCKED_CS137_WINDOWS:
        actual_count = int(np.sum(locked_rows["window"] == window))
        if str(window) in declared_counts and int(declared_counts[str(window)]) != actual_count:
            raise ValueError(f"annotation count disagrees with metadata for window {window}")

    records: list[TraceRecord] = []
    for window in LOCKED_CS137_WINDOWS:
        start = (window - 1) * window_samples
        stop = start + window_samples
        selected = table[table["window"] == window]
        if "consensus" in table.dtype.names:
            selected = selected[selected["consensus"] == 1]
        positions = np.asarray(selected["sample_index"], dtype=np.int64) - start
        energies = np.asarray(selected["energy_keV"], dtype=np.float64)
        order = np.argsort(positions)
        positions, energies = positions[order], energies[order]
        if positions.size and (positions.min() < 0 or positions.max() >= window_samples):
            raise ValueError(f"annotation outside locked window {window}")
        signal = np.asarray(trace[start:stop], dtype=np.float32) / np.float32(signal_scale_adc)
        records.append(
            TraceRecord(
                trace_id=f"cs137_window_{window:02d}",
                dataset="cs137_local_surrogate",
                split="locked_test",
                regime="locked_windows",
                signal=signal,
                truth_positions=positions,
                truth_energies_kev=energies,
                truth_code=None,
                sample_rate_hz=sampling_rate,
                signal_scale_adc=float(signal_scale_adc),
                energy_kev_per_adc=calibration,
                source_start_sample=start,
                source_window=window,
            )
        )
    info = {
        "data_directory": root,
        "trace_path": trace_path,
        "annotations_path": annotations_path,
        "metadata_path": metadata_path if metadata_path.is_file() else None,
        "locked_windows": LOCKED_CS137_WINDOWS,
        "window_samples": window_samples,
        "window_duration_seconds": window_duration,
        "sampling_rate_hz": sampling_rate,
        "signal_scale_adc": signal_scale_adc,
        "energy_kev_per_adc": calibration,
        "checksums": checksum_status,
        "statistical_unit": "predefined windows from one surrogate trace",
        "independent_acquisitions": False,
        "interpretation": "locked local transfer test, not independent-acquisition population evidence",
        "threshold_usage": "frozen synthetic-validation thresholds; no Cs-137 tuning",
    }
    return records, info


def infer_method(
    method: str,
    signal: np.ndarray,
    parameters: dict[str, Any],
    kernel: np.ndarray,
    *,
    ista_iterations: int,
    ista_lambda_factor: float,
    ista_step_safety: float,
    full_sdo_score: str = "code",
) -> dict[str, Any]:
    if method == "full_sdo_unroll":
        output = infer_numpy(signal, parameters)
        if full_sdo_score not in {"code", "alpha"}:
            raise ValueError("full_sdo_score must be code or alpha")
        # The deployable event estimate is the nonnegative sparse coefficient
        # alpha * energy. The alpha option is retained only for a paired legacy
        # readout comparison on identical confirmation traces.
        output["score"] = output[full_sdo_score]
        return output
    if method == "matched_filter":
        return matched_filter(
            signal,
            kernel,
            peak_radius=int(parameters.get("initialization_peak_radius", 3)),
        )
    if method == "nonnegative_ista":
        return nonnegative_ista(
            signal,
            kernel,
            n_iterations=ista_iterations,
            lambda_factor=ista_lambda_factor,
            step_safety=ista_step_safety,
        )
    if method == "untrained_deconvolution":
        return adaptive_deconvolution(signal, kernel)
    if method == "untrained_deconvolution_refit":
        return adaptive_deconvolution(signal, kernel, refit=True)
    raise ValueError(f"unknown method: {method}")


def timed_inference(
    method: str,
    signal: np.ndarray,
    parameters: dict[str, Any],
    kernel: np.ndarray,
    *,
    repeats: int,
    ista_iterations: int,
    ista_lambda_factor: float,
    ista_step_safety: float,
    full_sdo_score: str,
) -> InferenceRecord:
    elapsed: list[float] = []
    output: dict[str, Any] | None = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        output = infer_method(
            method,
            signal,
            parameters,
            kernel,
            ista_iterations=ista_iterations,
            ista_lambda_factor=ista_lambda_factor,
            ista_step_safety=ista_step_safety,
            full_sdo_score=full_sdo_score,
        )
        elapsed.append((time.perf_counter_ns() - started) * 1e-9)
    assert output is not None
    score = np.asarray(output["score"], dtype=np.float64).reshape(-1)
    code = np.asarray(output["code"], dtype=np.float64).reshape(-1)
    reconstruction = np.asarray(output["reconstruction"], dtype=np.float64).reshape(-1)
    result_kernel = np.asarray(output["kernel"], dtype=np.float64).reshape(-1)
    if score.size != signal.size or code.size != signal.size or reconstruction.size != signal.size:
        raise ValueError(f"{method} returned an array with the wrong length")
    if not (np.all(np.isfinite(score)) and np.all(np.isfinite(code)) and np.all(np.isfinite(reconstruction))):
        raise FloatingPointError(f"{method} returned non-finite predictions")
    if (
        result_kernel.size < 2
        or not np.all(np.isfinite(result_kernel))
        or np.linalg.norm(result_kernel) <= np.finfo(float).eps
    ):
        raise FloatingPointError(f"{method} returned an invalid kernel")
    result_kernel /= np.linalg.norm(result_kernel)
    if np.min(score) < -1e-10 or np.min(code) < -1e-10:
        raise FloatingPointError(f"{method} violated nonnegativity")
    native_lambda = float(np.asarray(output.get("lambda_delta", np.nan)).reshape(-1)[0])
    scalar_extras: dict[str, float] = {}
    for key in (
        "lambda",
        "noise_sigma",
        "step",
        "iterations",
        "kappa",
        "beta",
        "occurrence_lambda_delta",
    ):
        if key in output:
            scalar_extras[key] = float(output[key])
    return InferenceRecord(
        score=np.maximum(score, 0.0),
        code=np.maximum(code, 0.0),
        reconstruction=reconstruction,
        kernel=result_kernel,
        runtime_seconds=float(np.median(elapsed)),
        native_lambda_delta=native_lambda,
        extras=scalar_extras,
    )


def infer_group(
    method: str,
    records: Sequence[TraceRecord],
    parameters: dict[str, Any],
    kernel: np.ndarray,
    *,
    repeats: int,
    settings: dict[str, int | float | bool],
    args: argparse.Namespace,
) -> list[InferenceRecord]:
    return [
        timed_inference(
            method,
            record.signal,
            parameters,
            kernel,
            repeats=repeats,
            ista_iterations=int(settings["ista_iterations"]),
            ista_lambda_factor=args.ista_lambda_factor,
            ista_step_safety=args.ista_step_safety,
            full_sdo_score=args.full_sdo_score,
        )
        for record in records
    ]


def threshold_candidates(
    outputs: Sequence[InferenceRecord],
    *,
    minimum_distance: int,
    grid_size: int,
) -> np.ndarray:
    peak_heights: list[np.ndarray] = []
    for output in outputs:
        _, heights = find_events(
            output.score,
            threshold=np.nextafter(0.0, -np.inf),
            minimum_distance=minimum_distance,
        )
        positive = heights[np.isfinite(heights) & (heights > 0)]
        if positive.size:
            peak_heights.append(positive)
    if not peak_heights:
        return np.asarray([np.inf], dtype=np.float64)
    values = np.concatenate(peak_heights)
    quantiles = np.linspace(0.0, 1.0, max(2, grid_size), dtype=np.float64)
    candidates = np.quantile(values, quantiles)
    candidates = np.concatenate(
        (
            np.asarray([0.0]),
            candidates,
            np.asarray([np.nextafter(float(values.max()), np.inf)]),
        )
    )
    return np.unique(candidates)


def micro_event_counts(
    records: Sequence[TraceRecord],
    outputs: Sequence[InferenceRecord],
    threshold: float,
    *,
    tolerance: int,
    minimum_distance: int,
) -> tuple[int, int, int, float, float, float]:
    tp = fp = fn = 0
    for record, output in zip(records, outputs, strict=True):
        positions, _ = find_events(
            output.score,
            threshold,
            minimum_distance=minimum_distance,
        )
        pairs, missed, false = match_events(record.truth_positions, positions, tolerance)
        tp += len(pairs)
        fn += int(missed.size)
        fp += int(false.size)
    precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def tune_threshold(
    method: str,
    records: Sequence[TraceRecord],
    outputs: Sequence[InferenceRecord],
    *,
    tolerance: int,
    minimum_distance: int,
    grid_size: int,
    selection_regimes: Sequence[str],
) -> tuple[float, list[dict[str, Any]]]:
    candidates = threshold_candidates(
        outputs,
        minimum_distance=minimum_distance,
        grid_size=grid_size,
    )
    rows: list[dict[str, Any]] = []
    best_index = 0
    best_key = (-np.inf, -np.inf, -np.inf)
    for index, threshold in enumerate(candidates):
        tp, fp, fn, precision, recall, f1 = micro_event_counts(
            records,
            outputs,
            float(threshold),
            tolerance=tolerance,
            minimum_distance=minimum_distance,
        )
        row = {
            "method": method,
            "split": "validation",
            "regimes": ",".join(selection_regimes),
            "candidate_index": index,
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "selected": 0,
        }
        rows.append(row)
        # Deterministic policy: maximise micro-F1, then recall, then choose the
        # lower threshold.  No test-set statistic appears in this ordering.
        key = (round(f1, 15), round(recall, 15), -float(threshold))
        if key > best_key:
            best_key = key
            best_index = index
    rows[best_index]["selected"] = 1
    return float(rows[best_index]["threshold"]), rows


def process_group(
    method: str,
    records: Sequence[TraceRecord],
    outputs: Sequence[InferenceRecord],
    threshold: float,
    *,
    tolerance: int,
    minimum_distance: int,
    truth_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
) -> list[ProcessedPrediction]:
    processed: list[ProcessedPrediction] = []
    for record, inference in zip(records, outputs, strict=True):
        positions, scores = find_events(
            inference.score,
            threshold,
            minimum_distance=minimum_distance,
        )
        peak_coefficients = inference.code[positions]
        coefficients = connected_component_amplitudes(
            inference.code,
            positions,
            maximum_radius=inference.kernel.size,
        )
        conversion = (
            record.signal_scale_adc
            * record.energy_kev_per_adc
            * float(inference.kernel.sum())
        )
        estimated_energies = coefficients * conversion
        pairs, missed, false = match_events(record.truth_positions, positions, tolerance)
        truth_to_prediction = {truth_index: pred_index for truth_index, pred_index in pairs}
        prediction_to_truth = {pred_index: truth_index for truth_index, pred_index in pairs}

        sparse_code = np.zeros_like(inference.code)
        sparse_code[positions] = coefficients
        event_reconstruction = causal_convolution_numpy(sparse_code, inference.kernel)
        event_residual = np.asarray(record.signal, dtype=np.float64) - event_reconstruction
        raw_residual = np.asarray(record.signal, dtype=np.float64) - inference.reconstruction
        signal_energy = float(np.dot(record.signal.astype(np.float64), record.signal.astype(np.float64)))

        energy_errors = np.asarray(
            [
                estimated_energies[pred_index] - record.truth_energies_kev[truth_index]
                for truth_index, pred_index in pairs
            ],
            dtype=np.float64,
        )
        energy_percentage_errors = np.asarray(
            [
                100.0
                * abs(estimated_energies[pred_index] - record.truth_energies_kev[truth_index])
                / max(abs(record.truth_energies_kev[truth_index]), np.finfo(float).eps)
                for truth_index, pred_index in pairs
            ],
            dtype=np.float64,
        )

        for truth_index, (position, energy) in enumerate(
            zip(record.truth_positions, record.truth_energies_kev, strict=True)
        ):
            pred_index = truth_to_prediction.get(truth_index)
            truth_rows.append(
                {
                    "dataset": record.dataset,
                    "split": record.split,
                    "regime": record.regime,
                    "trace_id": record.trace_id,
                    "method": method,
                    "truth_event_index": truth_index,
                    "truth_position": int(position),
                    "truth_energy_kev": float(energy),
                    "status": "matched" if pred_index is not None else "missed",
                    "matched_prediction_index": pred_index,
                    "predicted_position": int(positions[pred_index]) if pred_index is not None else None,
                    "predicted_energy_kev": (
                        float(estimated_energies[pred_index]) if pred_index is not None else None
                    ),
                    "timing_error_samples": (
                        int(positions[pred_index] - position) if pred_index is not None else None
                    ),
                    "energy_error_kev": (
                        float(estimated_energies[pred_index] - energy) if pred_index is not None else None
                    ),
                }
            )
        for pred_index, (position, score, peak_coefficient, coefficient, energy) in enumerate(
            zip(
                positions,
                scores,
                peak_coefficients,
                coefficients,
                estimated_energies,
                strict=True,
            )
        ):
            truth_index = prediction_to_truth.get(pred_index)
            prediction_rows.append(
                {
                    "dataset": record.dataset,
                    "split": record.split,
                    "regime": record.regime,
                    "trace_id": record.trace_id,
                    "method": method,
                    "prediction_index": pred_index,
                    "predicted_position": int(position),
                    "detection_score": float(score),
                    "peak_coefficient": float(peak_coefficient),
                    "coefficient": float(coefficient),
                    "predicted_energy_kev": float(energy),
                    "status": "matched" if truth_index is not None else "false_positive",
                    "matched_truth_index": truth_index,
                    "truth_position": (
                        int(record.truth_positions[truth_index]) if truth_index is not None else None
                    ),
                    "truth_energy_kev": (
                        float(record.truth_energies_kev[truth_index]) if truth_index is not None else None
                    ),
                }
            )

        tp, fp, fn = len(pairs), int(false.size), int(missed.size)
        precision = tp / (tp + fp) if tp + fp else (1.0 if record.truth_positions.size == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        duration = record.signal.size / record.sample_rate_hz
        true_rate = record.truth_positions.size / duration
        predicted_rate = positions.size / duration
        occurrence_lambda_delta = inference.extras.get("occurrence_lambda_delta", np.nan)
        timing_offsets = np.asarray(
            [abs(int(record.truth_positions[i]) - int(positions[j])) for i, j in pairs],
            dtype=np.float64,
        )
        trace_row: dict[str, Any] = {
            "dataset": record.dataset,
            "split": record.split,
            "regime": record.regime,
            "trace_id": record.trace_id,
            "source_window": record.source_window,
            "source_start_sample": record.source_start_sample,
            "method": method,
            "threshold": threshold,
            "n_samples": record.signal.size,
            "duration_seconds": duration,
            "true_events": record.truth_positions.size,
            "predicted_events": positions.size,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "timing_mae_samples": float(timing_offsets.mean()) if timing_offsets.size else np.nan,
            "energy_mae_kev": float(np.mean(np.abs(energy_errors))) if energy_errors.size else np.nan,
            "energy_rmse_kev": float(np.sqrt(np.mean(energy_errors**2))) if energy_errors.size else np.nan,
            "energy_mape_percent": (
                float(energy_percentage_errors.mean()) if energy_percentage_errors.size else np.nan
            ),
            "true_rate_cps": true_rate,
            "predicted_rate_cps": predicted_rate,
            "absolute_rate_error_cps": abs(predicted_rate - true_rate),
            "rate_error_percent": (
                100.0 * abs(predicted_rate - true_rate) / true_rate if true_rate > 0 else np.nan
            ),
            "native_lambda_delta": inference.native_lambda_delta,
            "native_rate_cps": inference.native_lambda_delta * record.sample_rate_hz,
            "occurrence_lambda_delta": occurrence_lambda_delta,
            "occurrence_rate_cps": occurrence_lambda_delta * record.sample_rate_hz,
            "native_rate_is_calibrated": int(
                np.isfinite(occurrence_lambda_delta)
                and not np.isclose(
                    inference.native_lambda_delta,
                    occurrence_lambda_delta,
                    atol=1e-15,
                    rtol=1e-12,
                )
            ),
            "event_reconstruction_squared_error": float(np.dot(event_residual, event_residual)),
            "raw_reconstruction_squared_error": float(np.dot(raw_residual, raw_residual)),
            "signal_squared_energy": signal_energy,
            "reconstruction_nmse": (
                float(np.dot(event_residual, event_residual)) / max(signal_energy, np.finfo(float).eps)
            ),
            "raw_output_nmse": (
                float(np.dot(raw_residual, raw_residual)) / max(signal_energy, np.finfo(float).eps)
            ),
            "inference_seconds": inference.runtime_seconds,
            "throughput_samples_per_second": record.signal.size / inference.runtime_seconds,
        }
        for key, value in inference.extras.items():
            trace_row[f"inference_{key}"] = value
        trace_rows.append(trace_row)
        processed.append(
            ProcessedPrediction(
                trace=record,
                inference=inference,
                predicted_positions=positions,
                predicted_scores=scores,
                predicted_peak_coefficients=peak_coefficients,
                predicted_coefficients=coefficients,
                predicted_energies_kev=estimated_energies,
                pairs=pairs,
                event_reconstruction_sse=float(np.dot(event_residual, event_residual)),
                raw_reconstruction_sse=float(np.dot(raw_residual, raw_residual)),
                signal_energy=signal_energy,
                energy_errors_kev=energy_errors,
                energy_percentage_errors=energy_percentage_errors,
            )
        )
    return processed


def aggregate_predictions(
    processed: Sequence[ProcessedPrediction],
    *,
    dataset: str,
    split: str,
    regime: str,
    method: str,
    threshold: float,
    tolerance: int,
    minimum_distance: int,
) -> dict[str, Any]:
    if not processed:
        raise ValueError("cannot aggregate an empty prediction group")
    total_true = sum(item.trace.truth_positions.size for item in processed)
    total_predicted = sum(item.predicted_positions.size for item in processed)
    tp = sum(len(item.pairs) for item in processed)
    fp = total_predicted - tp
    fn = total_true - tp
    precision = tp / (tp + fp) if tp + fp else (1.0 if total_true == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    total_duration = sum(item.trace.signal.size / item.trace.sample_rate_hz for item in processed)
    true_rate = total_true / total_duration
    predicted_rate = total_predicted / total_duration
    energy_errors = [item.energy_errors_kev for item in processed if item.energy_errors_kev.size]
    energy_percentage = [
        item.energy_percentage_errors for item in processed if item.energy_percentage_errors.size
    ]
    energy_error = np.concatenate(energy_errors) if energy_errors else np.empty(0)
    energy_percent = np.concatenate(energy_percentage) if energy_percentage else np.empty(0)
    signal_energy = sum(item.signal_energy for item in processed)
    event_sse = sum(item.event_reconstruction_sse for item in processed)
    raw_sse = sum(item.raw_reconstruction_sse for item in processed)
    runtimes = np.asarray([item.inference.runtime_seconds for item in processed], dtype=np.float64)
    total_samples = sum(item.trace.signal.size for item in processed)
    native_expected_events = 0.0
    native_available = True
    occurrence_expected_events = 0.0
    occurrence_available = True
    for item in processed:
        if not np.isfinite(item.inference.native_lambda_delta):
            native_available = False
        else:
            native_expected_events += item.inference.native_lambda_delta * item.trace.signal.size
        occurrence_lambda_delta = item.inference.extras.get("occurrence_lambda_delta", np.nan)
        if not np.isfinite(occurrence_lambda_delta):
            occurrence_available = False
        else:
            occurrence_expected_events += occurrence_lambda_delta * item.trace.signal.size
    native_rate = native_expected_events / total_duration if native_available else np.nan
    occurrence_rate = (
        occurrence_expected_events / total_duration if occurrence_available else np.nan
    )
    return {
        "dataset": dataset,
        "split": split,
        "regime": regime,
        "method": method,
        "threshold": threshold,
        "threshold_source": "synthetic_validation_only",
        "matching_tolerance_samples": tolerance,
        "minimum_detection_distance_samples": minimum_distance,
        "n_traces": len(processed),
        "n_samples": total_samples,
        "duration_seconds": total_duration,
        "true_events": total_true,
        "predicted_events": total_predicted,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_events_for_energy": energy_error.size,
        "energy_match_coverage": energy_error.size / max(total_true, 1),
        "energy_bias_kev": float(energy_error.mean()) if energy_error.size else np.nan,
        "energy_mae_kev": float(np.mean(np.abs(energy_error))) if energy_error.size else np.nan,
        "energy_rmse_kev": float(np.sqrt(np.mean(energy_error**2))) if energy_error.size else np.nan,
        "energy_mape_percent": float(energy_percent.mean()) if energy_percent.size else np.nan,
        "true_rate_cps": true_rate,
        "predicted_rate_cps": predicted_rate,
        "rate_error_percent": 100.0 * abs(predicted_rate - true_rate) / max(true_rate, np.finfo(float).eps),
        "native_rate_cps": native_rate,
        "native_rate_error_percent": (
            100.0 * abs(native_rate - true_rate) / max(true_rate, np.finfo(float).eps)
            if np.isfinite(native_rate)
            else np.nan
        ),
        "occurrence_rate_cps": occurrence_rate,
        "occurrence_rate_error_percent": (
            100.0 * abs(occurrence_rate - true_rate) / max(true_rate, np.finfo(float).eps)
            if np.isfinite(occurrence_rate)
            else np.nan
        ),
        "native_rate_is_calibrated": int(
            np.isfinite(native_rate)
            and np.isfinite(occurrence_rate)
            and not np.isclose(native_rate, occurrence_rate, atol=1e-12, rtol=1e-12)
        ),
        "reconstruction_nmse": event_sse / max(signal_energy, np.finfo(float).eps),
        "raw_output_nmse": raw_sse / max(signal_energy, np.finfo(float).eps),
        "inference_seconds_total": float(runtimes.sum()),
        "inference_milliseconds_mean": float(1e3 * runtimes.mean()),
        "inference_milliseconds_median": float(1e3 * np.median(runtimes)),
        "inference_milliseconds_p95": float(1e3 * np.quantile(runtimes, 0.95)),
        "throughput_traces_per_second": len(processed) / max(float(runtimes.sum()), np.finfo(float).eps),
        "throughput_samples_per_second": total_samples / max(float(runtimes.sum()), np.finfo(float).eps),
    }


def save_raw_predictions(
    path: Path,
    processed: Sequence[ProcessedPrediction],
    *,
    method: str,
    threshold: float,
) -> None:
    if not processed:
        raise ValueError("cannot save empty raw predictions")
    codes = np.stack([item.inference.code for item in processed]).astype(np.float32)
    scores = [item.inference.score for item in processed]
    score_equals_code = all(np.array_equal(score, item.inference.code) for score, item in zip(scores, processed))
    positions = [item.predicted_positions for item in processed]
    pred_scores = [item.predicted_scores for item in processed]
    peak_coefficients = [item.predicted_peak_coefficients for item in processed]
    coefficients = [item.predicted_coefficients for item in processed]
    energies = [item.predicted_energies_kev for item in processed]
    payload: dict[str, Any] = {
        "method": np.asarray(method),
        "threshold": np.asarray(threshold, dtype=np.float64),
        "trace_ids": np.asarray([item.trace.trace_id for item in processed]),
        "code": codes,
        "kernel": np.stack([item.inference.kernel for item in processed]).astype(np.float32),
        "score_equals_code": np.asarray(score_equals_code),
        "predicted_positions": pad_ragged(positions, fill=-1, dtype=np.int64),
        "predicted_scores": pad_ragged(pred_scores, fill=np.nan, dtype=np.float64),
        "predicted_peak_coefficients": pad_ragged(
            peak_coefficients, fill=np.nan, dtype=np.float64
        ),
        "predicted_coefficients": pad_ragged(coefficients, fill=np.nan, dtype=np.float64),
        "predicted_energies_kev": pad_ragged(energies, fill=np.nan, dtype=np.float64),
        "predicted_count": np.asarray([array.size for array in positions], dtype=np.int64),
        "runtime_seconds": np.asarray(
            [item.inference.runtime_seconds for item in processed], dtype=np.float64
        ),
        "native_lambda_delta": np.asarray(
            [item.inference.native_lambda_delta for item in processed], dtype=np.float64
        ),
        "source_start_sample": np.asarray(
            [
                -1 if item.trace.source_start_sample is None else item.trace.source_start_sample
                for item in processed
            ],
            dtype=np.int64,
        ),
        "source_window": np.asarray(
            [-1 if item.trace.source_window is None else item.trace.source_window for item in processed],
            dtype=np.int64,
        ),
    }
    if not score_equals_code:
        payload["score"] = np.stack(scores).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main() -> None:
    args = parse_args()
    if args.validation_only and args.cs137_data_dir is not None:
        raise ValueError("--validation-only cannot be combined with --cs137-data-dir")
    if len(set(args.threshold_selection_regimes)) != len(args.threshold_selection_regimes):
        raise ValueError("--threshold-selection-regimes must not contain duplicates")
    requested_arguments = vars(args).copy()
    model_path = args.model_json.expanduser().resolve()
    parameters, kernel = load_exported_model(model_path)
    nominal_training_config, training_metadata_path = load_adjacent_training_config(model_path)
    source_files = {
        "evaluate": Path(__file__).resolve(),
        "baselines": CODE_ROOT / "sdo_unroll" / "baselines.py",
        "data_generator": CODE_ROOT / "sdo_unroll" / "data.py",
        "numpy_inference": CODE_ROOT / "sdo_unroll" / "inference.py",
        "metrics": CODE_ROOT / "sdo_unroll" / "metrics.py",
        "model_definition": CODE_ROOT / "sdo_unroll" / "model.py",
    }
    source_code_at_start = {
        name: {"path": path, "sha256": sha256_file(path)}
        for name, path in source_files.items()
    }
    model_sha256_at_start = sha256_file(model_path)
    training_metadata_sha256_at_start = (
        sha256_file(training_metadata_path) if training_metadata_path is not None else None
    )
    args.signal_scale_adc = float(
        args.signal_scale_adc
        if args.signal_scale_adc is not None
        else (
            nominal_training_config.get("signal_scale_adc", 200.0)
            if nominal_training_config is not None
            else 200.0
        )
    )
    args.energy_kev_per_adc = float(
        args.energy_kev_per_adc
        if args.energy_kev_per_adc is not None
        else (
            nominal_training_config.get("energy_keV_per_adc", 0.089)
            if nominal_training_config is not None
            else 0.089
        )
    )
    default_length = int(
        nominal_training_config.get("length", 512)
        if nominal_training_config is not None
        else 512
    )
    settings = effective_settings(args, default_length=default_length)
    output = prepare_output_directory(args.output_dir)
    started = time.perf_counter()
    if int(settings["length"]) < kernel.size + 8:
        raise ValueError("synthetic trace length must exceed exported kernel length by at least 8")
    regimes = regime_definitions(
        length=int(settings["length"]),
        kernel_length=int(kernel.size),
        signal_scale_adc=args.signal_scale_adc,
        energy_kev_per_adc=args.energy_kev_per_adc,
        nominal_training_config=nominal_training_config,
    )

    print("generating independent synthetic validation traces", flush=True)
    validation_groups, validation_seeds = generate_synthetic_split(
        "validation",
        int(settings["validation_per_regime"]),
        regimes,
        seed=args.seed,
        sample_rate_hz=args.sample_rate_hz,
    )
    save_synthetic_inputs(output, validation_groups)

    # Warm up each implementation before retaining validation inference times.
    warmup_trace = validation_groups["nominal"][0].signal
    for method in METHODS:
        infer_method(
            method,
            warmup_trace,
            parameters,
            kernel,
            ista_iterations=int(settings["ista_iterations"]),
            ista_lambda_factor=args.ista_lambda_factor,
            ista_step_safety=args.ista_step_safety,
            full_sdo_score=args.full_sdo_score,
        )

    validation_outputs: dict[str, dict[str, list[InferenceRecord]]] = {method: {} for method in METHODS}
    thresholds: dict[str, float] = {}
    threshold_search_rows: list[dict[str, Any]] = []
    for method in METHODS:
        print(f"validation inference: {method}", flush=True)
        for regime, records in validation_groups.items():
            outputs = infer_group(
                method,
                records,
                parameters,
                kernel,
                repeats=1,
                settings=settings,
                args=args,
            )
            validation_outputs[method][regime] = outputs
        selection_records = [
            record
            for regime in args.threshold_selection_regimes
            for record in validation_groups[regime]
        ]
        selection_outputs = [
            item
            for regime in args.threshold_selection_regimes
            for item in validation_outputs[method][regime]
        ]
        threshold, search_rows = tune_threshold(
            method,
            selection_records,
            selection_outputs,
            tolerance=args.tolerance,
            minimum_distance=args.minimum_distance,
            grid_size=int(settings["threshold_grid_size"]),
            selection_regimes=args.threshold_selection_regimes,
        )
        thresholds[method] = threshold
        threshold_search_rows.extend(search_rows)
        print(f"selected validation-only threshold for {method}: {threshold:.8g}", flush=True)

    write_csv(output / "threshold_search.csv", threshold_search_rows)
    write_json(
        output / "selected_thresholds.json",
        {
            method: {
                "threshold": threshold,
                "selection_split": "synthetic_validation",
                "selection_regimes": list(args.threshold_selection_regimes),
                "criterion": "pooled validation micro-F1; tie -> recall; tie -> lower threshold",
                "test_or_cs137_statistics_used": False,
            }
            for method, threshold in thresholds.items()
        },
    )

    split_groups: list[tuple[str, dict[str, list[TraceRecord]]]] = [
        ("validation", validation_groups)
    ]
    test_seeds: dict[str, int] = {}
    if args.validation_only:
        print("validation-only mode; test traces were not generated", flush=True)
    else:
        # Test traces are generated only after thresholds have been selected.
        print("thresholds frozen; generating independent synthetic test traces", flush=True)
        test_groups, test_seeds = generate_synthetic_split(
            "test",
            int(settings["test_per_regime"]),
            regimes,
            seed=args.seed,
            sample_rate_hz=args.sample_rate_hz,
        )
        save_synthetic_inputs(output, test_groups)
        split_groups.append(("test", test_groups))

    summary_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    for split, groups in split_groups:
        for method in METHODS:
            all_processed: list[ProcessedPrediction] = []
            for regime, records in groups.items():
                print(f"evaluating {split}/{regime}: {method}", flush=True)
                if split == "validation":
                    outputs = validation_outputs[method][regime]
                else:
                    outputs = infer_group(
                        method,
                        records,
                        parameters,
                        kernel,
                        repeats=int(settings["runtime_repeats"]),
                        settings=settings,
                        args=args,
                    )
                processed = process_group(
                    method,
                    records,
                    outputs,
                    thresholds[method],
                    tolerance=args.tolerance,
                    minimum_distance=args.minimum_distance,
                    truth_rows=truth_rows,
                    prediction_rows=prediction_rows,
                    trace_rows=trace_rows,
                )
                all_processed.extend(processed)
                summary_rows.append(
                    aggregate_predictions(
                        processed,
                        dataset="synthetic",
                        split=split,
                        regime=regime,
                        method=method,
                        threshold=thresholds[method],
                        tolerance=args.tolerance,
                        minimum_distance=args.minimum_distance,
                    )
                )
                save_raw_predictions(
                    output / "raw_predictions" / f"synthetic_{split}_{regime}_{method}.npz",
                    processed,
                    method=method,
                    threshold=thresholds[method],
                )
            summary_rows.append(
                aggregate_predictions(
                    all_processed,
                    dataset="synthetic",
                    split=split,
                    regime="overall",
                    method=method,
                    threshold=thresholds[method],
                    tolerance=args.tolerance,
                    minimum_distance=args.minimum_distance,
                )
            )

    cs137_info: dict[str, Any] | None = None
    if args.cs137_data_dir is not None:
        print("loading the ten locked local Cs-137 windows", flush=True)
        cs137_records, cs137_info = load_locked_cs137(
            args.cs137_data_dir,
            signal_scale_adc=args.signal_scale_adc,
            fallback_energy_kev_per_adc=args.energy_kev_per_adc,
        )
        for method in METHODS:
            # The first long-window call is an untimed FFT-size warm-up.
            infer_method(
                method,
                cs137_records[0].signal,
                parameters,
                kernel,
                ista_iterations=int(settings["ista_iterations"]),
                ista_lambda_factor=args.ista_lambda_factor,
                ista_step_safety=args.ista_step_safety,
                full_sdo_score=args.full_sdo_score,
            )
            print(f"evaluating locked Cs-137 windows: {method}", flush=True)
            outputs = infer_group(
                method,
                cs137_records,
                parameters,
                kernel,
                repeats=int(settings["runtime_repeats"]),
                settings=settings,
                args=args,
            )
            processed = process_group(
                method,
                cs137_records,
                outputs,
                thresholds[method],
                tolerance=args.tolerance,
                minimum_distance=args.minimum_distance,
                truth_rows=truth_rows,
                prediction_rows=prediction_rows,
                trace_rows=trace_rows,
            )
            summary_rows.append(
                aggregate_predictions(
                    processed,
                    dataset="cs137_local_surrogate",
                    split="locked_test",
                    regime="locked_windows",
                    method=method,
                    threshold=thresholds[method],
                    tolerance=args.tolerance,
                    minimum_distance=args.minimum_distance,
                )
            )
            for item in processed:
                summary_rows.append(
                    aggregate_predictions(
                        [item],
                        dataset="cs137_local_surrogate",
                        split="locked_test",
                        regime=f"window_{item.trace.source_window:02d}",
                        method=method,
                        threshold=thresholds[method],
                        tolerance=args.tolerance,
                        minimum_distance=args.minimum_distance,
                    )
                )
            save_raw_predictions(
                output / "raw_predictions" / f"cs137_locked_windows_{method}.npz",
                processed,
                method=method,
                threshold=thresholds[method],
            )

    selection_regimes_text = ",".join(args.threshold_selection_regimes)
    for row in summary_rows:
        row["threshold_selection_regimes"] = selection_regimes_text
    write_csv(output / "evaluation_summary.csv", summary_rows)
    write_json(
        output / "evaluation_summary.json",
        {"selected_thresholds": thresholds, "rows": summary_rows},
    )
    write_csv(output / "trace_metrics.csv", trace_rows)
    write_csv(output / "truth_events.csv", truth_rows)
    write_csv(output / "predicted_events.csv", prediction_rows)
    write_csv(output / "energy_stratified_recall.csv", energy_stratified_recall(truth_rows))

    elapsed = time.perf_counter() - started
    run_metadata = {
        "command": [sys.executable, *sys.argv],
        "code_root": CODE_ROOT,
        "path_convention": (
            "defaults are anchored to code_root; user-supplied relative paths are resolved "
            "against the invoking process working directory"
        ),
        "requested_arguments": requested_arguments,
        "effective_arguments": vars(args),
        "effective_settings": settings,
        "model": {
            "path": model_path,
            "sha256": model_sha256_at_start,
            "format_version": parameters.get("format_version"),
            "model": parameters.get("model"),
            "variant": parameters.get("variant"),
            "n_layers": parameters.get("n_layers"),
            "kernel_length": kernel.size,
            "adjacent_training_metadata": training_metadata_path,
            "adjacent_training_metadata_sha256": (
                training_metadata_sha256_at_start
            ),
        },
        "synthetic": {
            "statistical_unit": "independently generated trace",
            "generator": "sdo_unroll.data.simulate_example",
            "regime_order": list(regimes),
            "nominal_source": (
                "adjacent training run_metadata.json synthetic_config"
                if nominal_training_config is not None
                else "sdo_unroll.data.SyntheticConfig defaults"
            ),
            "regime_configs": {name: asdict(config) for name, config in regimes.items()},
            "validation_seeds": validation_seeds,
            "test_seeds": test_seeds,
            "split_policy": (
                "validation-only model-selection run; no test traces generated"
                if args.validation_only
                else "validation and test use disjoint Generator instances and seed ranges; "
                "test generation occurs after threshold freezing"
            ),
        },
        "threshold_policy": {
            "one_global_threshold_per_method": True,
            "selection_data": list(args.threshold_selection_regimes),
            "criterion": "micro-F1, then recall, then lower threshold",
            "full_sdo_unroll_score": (
                "nonnegative sparse coefficient alpha * energy"
                if args.full_sdo_score == "code"
                else "relaxed occurrence alpha (legacy paired-control mode)"
            ),
            "test_tuning": False,
            "cs137_tuning": False,
            "selected": thresholds,
        },
        "metrics": {
            "event_matching": "maximum-cardinality one-to-one matching",
            "tolerance_samples": args.tolerance,
            "minimum_detection_distance_samples": args.minimum_distance,
            "energy_error_population": "temporally matched events only",
            "energy_recall_bands_kev": ["<200", "200--900", ">900"],
            "energy_conversion": (
                "coefficient * signal_scale_adc * energy_keV_per_adc * "
                "sum(final per-trace L2-normalised kernel)"
            ),
            "event_coefficient": (
                "sum of the detected peak's contiguous positive code component, bounded by "
                "neighbor midpoints and one kernel length; single-sample sparse codes are unchanged"
            ),
            "rate_error": "absolute pooled count-rate error divided by pooled true count rate",
            "reconstruction_nmse": "thresholded event-code reconstruction SSE / signal energy",
            "raw_output_nmse": "unthresholded method-output reconstruction SSE / signal energy",
        },
        "timing": {
            "scope": "inference only; excludes file I/O, event extraction, matching, and metrics",
            "warmup": "one untimed call per method and signal length",
            "validation_repetitions": 1,
            "test_and_locked_repetitions": settings["runtime_repeats"],
            "per_trace_statistic": "median wall-clock time via perf_counter_ns",
            "execution": "sequential, batch size one, NumPy/SciPy CPU",
        },
        "cs137": cs137_info,
        "runtime_seconds_total": elapsed,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "source_code": source_code_at_start,
        "result_policy": "all reported numbers are computed from saved predictions; none are hand-entered",
    }
    write_json(output / "run_metadata.json", run_metadata)

    artifact_rows: list[dict[str, Any]] = []
    for artifact in sorted(path for path in output.rglob("*") if path.is_file()):
        if artifact.name == "artifact_manifest.json":
            continue
        artifact_rows.append(
            {
                "path": artifact.relative_to(output).as_posix(),
                "bytes": artifact.stat().st_size,
                "sha256": sha256_file(artifact),
            }
        )
    write_json(output / "artifact_manifest.json", {"artifacts": artifact_rows})
    print(f"saved measured evaluation artifacts to {output}", flush=True)


if __name__ == "__main__":
    main()
