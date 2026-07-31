#!/usr/bin/env python3
"""Fail-closed verification of the canonical packaged inference artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from sdo_unroll.baselines import connected_component_amplitudes  # noqa: E402
from sdo_unroll.inference import find_events  # noqa: E402
from scripts.evaluate import infer_method, load_locked_cs137, pad_ragged  # noqa: E402


REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
SPLITS = ("validation", "test")
METHODS = ("full_sdo_unroll", "matched_filter", "nonnegative_ista")
SOURCE_PATHS = {
    "baselines": Path("sdo_unroll/baselines.py"),
    "data_generator": Path("sdo_unroll/data.py"),
    "evaluate": Path("scripts/evaluate.py"),
    "metrics": Path("sdo_unroll/metrics.py"),
    "model_definition": Path("sdo_unroll/model.py"),
    "numpy_inference": Path("sdo_unroll/inference.py"),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        help=(
            "run registry; defaults to the releasable synthetic registry, or to "
            "the local rights-gated registry when --include-locked is supplied"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=CODE_ROOT.parent / "data" / "cs137",
        help="rights-gated locked Cs-137 source directory",
    )
    parser.add_argument(
        "--include-locked",
        action="store_true",
        help="also verify the rights-gated ten-window continuity artifact",
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument(
        "--float-tolerance",
        type=float,
        default=0.0,
        help=(
            "absolute tolerance for floating-point array comparisons; 0 keeps the "
            "canonical exact byte-level check (guaranteed only on the pinned "
            "Windows environment), while a small value such as 1e-9 absorbs the "
            "1-ULP libm differences seen on other platforms (applied as both a "
            "relative and an absolute bound; 1e-9 is a safe cross-platform choice)"
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def resolve_registered(relative: str, context: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"{context}: registry paths must be relative")
    resolved = (CODE_ROOT / candidate).resolve()
    try:
        resolved.relative_to(CODE_ROOT)
    except ValueError as error:
        raise ValueError(f"{context}: registry path escapes code root") from error
    return resolved


def require_file_hash(path: Path, expected: str, context: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{context}: missing file: {path}")
    actual = sha256_file(path)
    if actual.lower() != str(expected).lower():
        raise AssertionError(f"{context}: SHA-256 differs: {actual} != {expected}")


_FLOAT_ATOL = 0.0


def arrays_equal(actual: np.ndarray, expected: np.ndarray) -> bool:
    if np.issubdtype(actual.dtype, np.inexact):
        if _FLOAT_ATOL > 0.0:
            return bool(
                np.allclose(
                    actual, expected, rtol=_FLOAT_ATOL, atol=_FLOAT_ATOL, equal_nan=True
                )
            )
        return bool(np.array_equal(actual, expected, equal_nan=True))
    return bool(np.array_equal(actual, expected))


def require_equal(actual: np.ndarray, expected: np.ndarray, context: str) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{context}: shape/dtype differ: {actual.shape}/{actual.dtype} "
            f"!= {expected.shape}/{expected.dtype}"
        )
    if arrays_equal(actual, expected):
        return
    if np.issubdtype(actual.dtype, np.inexact):
        equal = (actual == expected) | (np.isnan(actual) & np.isnan(expected))
        mismatch = int(np.count_nonzero(~equal))
        finite = np.isfinite(actual) & np.isfinite(expected)
        max_abs = (
            float(np.max(np.abs(actual[finite].astype(np.float64) - expected[finite].astype(np.float64))))
            if np.any(finite)
            else float("nan")
        )
        detail = f"; max_abs={max_abs:.9g}"
    else:
        mismatch = int(np.count_nonzero(actual != expected))
        detail = ""
    raise AssertionError(f"{context}: {mismatch} values differ{detail}")


def verify_manifest(run_dir: Path, expected_hash: str, context: str) -> int:
    manifest_path = run_dir / "artifact_manifest.json"
    require_file_hash(manifest_path, expected_hash, context + ":manifest")
    manifest = read_json(manifest_path)
    entries = manifest.get("artifacts")
    if not isinstance(entries, list) or not entries:
        raise AssertionError(f"{context}: artifact manifest is empty or malformed")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"bytes", "path", "sha256"}:
            raise AssertionError(f"{context}: malformed manifest entry")
        relative = str(entry["path"])
        if relative in seen:
            raise AssertionError(f"{context}: duplicate manifest path: {relative}")
        seen.add(relative)
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise AssertionError(f"{context}: unsafe manifest path: {relative}")
        path = (run_dir / candidate).resolve()
        try:
            path.relative_to(run_dir.resolve())
        except ValueError as error:
            raise AssertionError(f"{context}: manifest path escapes run directory") from error
        require_file_hash(path, str(entry["sha256"]), context + ":" + relative)
        if path.stat().st_size != int(entry["bytes"]):
            raise AssertionError(f"{context}:{relative}: byte count differs")
    return len(entries)


def verify_inventory(
    run_dir: Path,
    *,
    include_locked: bool,
    context: str,
) -> None:
    expected_inputs = {
        f"synthetic_{split}_{regime}.npz" for split in SPLITS for regime in REGIMES
    }
    actual_inputs = {path.name for path in (run_dir / "inputs").glob("*.npz")}
    if actual_inputs != expected_inputs:
        raise AssertionError(
            f"{context}: input inventory differs; "
            f"missing={sorted(expected_inputs - actual_inputs)}, "
            f"extra={sorted(actual_inputs - expected_inputs)}"
        )
    expected_raw = {
        f"synthetic_{split}_{regime}_{method}.npz"
        for split in SPLITS
        for regime in REGIMES
        for method in METHODS
    }
    if include_locked:
        expected_raw |= {f"cs137_locked_windows_{method}.npz" for method in METHODS}
    actual_raw = {path.name for path in (run_dir / "raw_predictions").glob("*.npz")}
    if actual_raw != expected_raw:
        raise AssertionError(
            f"{context}: raw-prediction inventory differs; "
            f"missing={sorted(expected_raw - actual_raw)}, "
            f"extra={sorted(actual_raw - expected_raw)}"
        )


def verify_input_archive(path: Path, expected_count: int, context: str) -> dict[str, np.ndarray]:
    expected_keys = {
        "trace_ids",
        "signal",
        "truth_code",
        "truth_positions",
        "truth_energies_kev",
        "truth_count",
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected_keys:
            raise AssertionError(f"{context}: input schema differs: {sorted(archive.files)}")
        values = {key: np.array(archive[key], copy=True) for key in archive.files}
    trace_ids = values["trace_ids"]
    signal = values["signal"]
    truth_code = values["truth_code"]
    positions = values["truth_positions"]
    energies = values["truth_energies_kev"]
    counts = values["truth_count"]
    if trace_ids.ndim != 1 or trace_ids.dtype.kind != "U" or trace_ids.size != expected_count:
        raise AssertionError(f"{context}: invalid trace_ids")
    if np.unique(trace_ids).size != trace_ids.size:
        raise AssertionError(f"{context}: trace_ids are not unique")
    if signal.dtype != np.float32 or signal.ndim != 2 or signal.shape[0] != expected_count:
        raise AssertionError(f"{context}: invalid signal matrix")
    if truth_code.dtype != np.float32 or truth_code.shape != signal.shape:
        raise AssertionError(f"{context}: invalid truth_code matrix")
    if positions.dtype != np.int64 or positions.ndim != 2 or positions.shape[0] != expected_count:
        raise AssertionError(f"{context}: invalid truth_positions matrix")
    if energies.dtype != np.float64 or energies.shape != positions.shape:
        raise AssertionError(f"{context}: invalid truth_energies_kev matrix")
    if counts.dtype != np.int64 or counts.shape != (expected_count,):
        raise AssertionError(f"{context}: invalid truth_count vector")
    if not (np.all(np.isfinite(signal)) and np.all(np.isfinite(truth_code))):
        raise AssertionError(f"{context}: non-finite input signal or truth code")
    if np.any(truth_code < 0) or np.any(counts < 0) or np.any(counts > positions.shape[1]):
        raise AssertionError(f"{context}: invalid truth values or counts")
    for row, count in enumerate(counts):
        count = int(count)
        if np.any(positions[row, :count] < 0) or np.any(positions[row, :count] >= signal.shape[1]):
            raise AssertionError(f"{context}: truth position outside trace")
        if not np.all(np.isfinite(energies[row, :count])) or np.any(energies[row, :count] <= 0):
            raise AssertionError(f"{context}: invalid truth energy")
        if np.any(positions[row, count:] != -1) or not np.all(np.isnan(energies[row, count:])):
            raise AssertionError(f"{context}: invalid ragged-array padding")
    return values


def verify_threshold_selection(
    run_dir: Path,
    metadata: dict[str, Any],
    context: str,
) -> dict[str, float]:
    policy = metadata.get("threshold_policy", {})
    if policy.get("selection_data") != ["nominal"]:
        raise AssertionError(f"{context}: threshold selection is not nominal-validation-only")
    if policy.get("test_tuning") is not False or policy.get("cs137_tuning") is not False:
        raise AssertionError(f"{context}: test or locked tuning is declared")
    selected = read_json(run_dir / "selected_thresholds.json")
    if set(selected) != set(METHODS):
        raise AssertionError(f"{context}: selected-threshold method set differs")
    rows_by_method: dict[str, list[dict[str, str]]] = {method: [] for method in METHODS}
    with (run_dir / "threshold_search.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            method = str(row.get("method"))
            if method not in rows_by_method:
                raise AssertionError(f"{context}: unknown threshold-search method: {method}")
            if row.get("split") != "validation" or row.get("regimes") != "nominal":
                raise AssertionError(f"{context}: threshold-search row uses non-nominal data")
            rows_by_method[method].append(row)
    thresholds: dict[str, float] = {}
    for method, rows in rows_by_method.items():
        if not rows:
            raise AssertionError(f"{context}: no threshold candidates for {method}")
        marked = [row for row in rows if int(row["selected"]) == 1]
        if len(marked) != 1:
            raise AssertionError(f"{context}: {method} does not have exactly one selected row")
        best = max(
            rows,
            key=lambda row: (
                round(float(row["f1"]), 15),
                round(float(row["recall"]), 15),
                -float(row["threshold"]),
            ),
        )
        if int(best["candidate_index"]) != int(marked[0]["candidate_index"]):
            raise AssertionError(f"{context}: {method} selected row is not the declared argmax")
        declared = selected[method]
        if declared.get("selection_split") != "synthetic_validation":
            raise AssertionError(f"{context}: {method} selection split differs")
        if declared.get("selection_regimes") != ["nominal"]:
            raise AssertionError(f"{context}: {method} selection regime differs")
        if declared.get("test_or_cs137_statistics_used") is not False:
            raise AssertionError(f"{context}: {method} declares test/locked threshold use")
        threshold = float(best["threshold"])
        thresholds[method] = threshold
        if float(declared["threshold"]) != threshold:
            raise AssertionError(f"{context}: {method} selected-threshold JSON differs")
        if float(policy.get("selected", {}).get(method, np.nan)) != threshold:
            raise AssertionError(f"{context}: {method} run-metadata threshold differs")
    return thresholds


def verify_run_binding(
    run: dict[str, Any],
    *,
    include_locked: bool,
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, float], int]:
    context = str(run.get("id", "unnamed_run"))
    required = {
        "id",
        "model_json",
        "model_sha256",
        "evaluation_dir",
        "run_metadata_sha256",
        "artifact_manifest_sha256",
        "score_mode",
    }
    if not required.issubset(run):
        raise AssertionError(f"{context}: registry entry is incomplete")
    if run["score_mode"] not in {"alpha", "code"}:
        raise AssertionError(f"{context}: invalid score mode")
    model_path = resolve_registered(str(run["model_json"]), context + ":model")
    run_dir = resolve_registered(str(run["evaluation_dir"]), context + ":evaluation")
    require_file_hash(model_path, str(run["model_sha256"]), context + ":model")
    require_file_hash(
        run_dir / "run_metadata.json",
        str(run["run_metadata_sha256"]),
        context + ":run_metadata",
    )
    metadata = read_json(run_dir / "run_metadata.json")
    if metadata.get("model", {}).get("sha256") != str(run["model_sha256"]):
        raise AssertionError(f"{context}: run metadata is bound to a different model")
    if metadata.get("effective_arguments", {}).get("full_sdo_score") != run["score_mode"]:
        raise AssertionError(f"{context}: run score mode differs from registry")
    if bool(metadata.get("cs137") is not None) != include_locked:
        raise AssertionError(f"{context}: locked-data scope differs from registry")
    source_metadata = metadata.get("source_code")
    if not isinstance(source_metadata, dict) or set(source_metadata) != set(SOURCE_PATHS):
        raise AssertionError(f"{context}: source-code provenance is incomplete")
    for key, relative in SOURCE_PATHS.items():
        require_file_hash(
            CODE_ROOT / relative,
            str(source_metadata[key]["sha256"]),
            f"{context}:source:{key}",
        )
    adjacent_hash = metadata.get("model", {}).get("adjacent_training_metadata_sha256")
    if adjacent_hash:
        require_file_hash(model_path.parent / "run_metadata.json", adjacent_hash, context + ":training")
    manifest_count = verify_manifest(
        run_dir,
        str(run["artifact_manifest_sha256"]),
        context,
    )
    verify_inventory(run_dir, include_locked=include_locked, context=context)
    thresholds = verify_threshold_selection(run_dir, metadata, context)
    parameters = read_json(model_path)
    if parameters.get("model") != "FullSDOUnroll" or parameters.get("variant") != "alpha_energy_poisson":
        raise AssertionError(f"{context}: unsupported exported model")
    return run_dir, metadata, parameters, thresholds, manifest_count


def verify_prediction_archive(
    *,
    method: str,
    signals: Sequence[np.ndarray],
    trace_ids: np.ndarray,
    signal_scales: Sequence[float],
    energy_factors: Sequence[float],
    source_starts: np.ndarray,
    source_windows: np.ndarray,
    parameters: dict[str, Any],
    reference_kernel: np.ndarray,
    raw_path: Path,
    threshold: float,
    score_mode: str,
    ista_iterations: int,
    ista_lambda_factor: float,
    ista_step_safety: float,
    minimum_distance: int,
    context: str,
) -> int:
    if method not in METHODS:
        raise ValueError(f"{context}: unsupported method: {method}")
    expected_score_equals_code = method != "full_sdo_unroll" or score_mode == "code"
    expected_keys = {
        "method",
        "threshold",
        "trace_ids",
        "code",
        "kernel",
        "score_equals_code",
        "predicted_positions",
        "predicted_scores",
        "predicted_peak_coefficients",
        "predicted_coefficients",
        "predicted_energies_kev",
        "predicted_count",
        "runtime_seconds",
        "native_lambda_delta",
        "source_start_sample",
        "source_window",
    }
    if not expected_score_equals_code:
        expected_keys.add("score")
    with np.load(raw_path, allow_pickle=False) as raw:
        if set(raw.files) != expected_keys:
            raise AssertionError(f"{context}: raw schema differs: {sorted(raw.files)}")
        saved = {key: np.array(raw[key], copy=True) for key in raw.files}
    count = len(signals)
    if count < 1 or trace_ids.shape != (count,):
        raise AssertionError(f"{context}: zero or inconsistent trace count")
    require_equal(saved["method"], np.asarray(method), context + ":method")
    require_equal(saved["threshold"], np.asarray(threshold, dtype=np.float64), context + ":threshold")
    require_equal(saved["trace_ids"], trace_ids, context + ":trace_ids")
    require_equal(
        saved["score_equals_code"],
        np.asarray(expected_score_equals_code),
        context + ":score_equals_code",
    )
    if saved["runtime_seconds"].dtype != np.float64 or saved["runtime_seconds"].shape != (count,):
        raise AssertionError(f"{context}: runtime schema differs")
    if not np.all(np.isfinite(saved["runtime_seconds"])) or np.any(saved["runtime_seconds"] <= 0):
        raise AssertionError(f"{context}: runtime values are invalid")

    codes: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    kernels: list[np.ndarray] = []
    positions_all: list[np.ndarray] = []
    detection_scores_all: list[np.ndarray] = []
    peaks_all: list[np.ndarray] = []
    coefficients_all: list[np.ndarray] = []
    energies_all: list[np.ndarray] = []
    native_all: list[float] = []
    for index, signal in enumerate(signals):
        output = infer_method(
            method,
            signal,
            parameters,
            reference_kernel,
            ista_iterations=ista_iterations,
            ista_lambda_factor=ista_lambda_factor,
            ista_step_safety=ista_step_safety,
            full_sdo_score=score_mode,
        )
        code = np.maximum(np.asarray(output["code"], dtype=np.float64).reshape(-1), 0.0)
        score = np.maximum(np.asarray(output["score"], dtype=np.float64).reshape(-1), 0.0)
        kernel = np.asarray(output["kernel"], dtype=np.float64).reshape(-1)
        kernel /= np.linalg.norm(kernel)
        positions, detection_scores = find_events(
            score,
            threshold,
            minimum_distance=minimum_distance,
        )
        peaks = code[positions]
        coefficients = connected_component_amplitudes(
            code,
            positions,
            maximum_radius=kernel.size,
        )
        conversion = float(signal_scales[index]) * float(energy_factors[index]) * float(kernel.sum())
        energies = coefficients * conversion
        codes.append(code)
        scores.append(score)
        kernels.append(kernel)
        positions_all.append(positions)
        detection_scores_all.append(detection_scores)
        peaks_all.append(peaks)
        coefficients_all.append(coefficients)
        energies_all.append(energies)
        native_all.append(float(np.asarray(output.get("lambda_delta", np.nan)).reshape(-1)[0]))

    require_equal(saved["code"], np.stack(codes).astype(np.float32), context + ":code")
    require_equal(saved["kernel"], np.stack(kernels).astype(np.float32), context + ":kernel")
    if not expected_score_equals_code:
        require_equal(saved["score"], np.stack(scores).astype(np.float32), context + ":score")
    require_equal(
        saved["predicted_positions"],
        pad_ragged(positions_all, fill=-1, dtype=np.int64),
        context + ":predicted_positions",
    )
    require_equal(
        saved["predicted_scores"],
        pad_ragged(detection_scores_all, fill=np.nan, dtype=np.float64),
        context + ":predicted_scores",
    )
    require_equal(
        saved["predicted_peak_coefficients"],
        pad_ragged(peaks_all, fill=np.nan, dtype=np.float64),
        context + ":predicted_peak_coefficients",
    )
    require_equal(
        saved["predicted_coefficients"],
        pad_ragged(coefficients_all, fill=np.nan, dtype=np.float64),
        context + ":predicted_coefficients",
    )
    require_equal(
        saved["predicted_energies_kev"],
        pad_ragged(energies_all, fill=np.nan, dtype=np.float64),
        context + ":predicted_energies_kev",
    )
    require_equal(
        saved["predicted_count"],
        np.asarray([item.size for item in positions_all], dtype=np.int64),
        context + ":predicted_count",
    )
    require_equal(
        saved["native_lambda_delta"],
        np.asarray(native_all, dtype=np.float64),
        context + ":native_lambda_delta",
    )
    require_equal(saved["source_start_sample"], source_starts, context + ":source_start_sample")
    require_equal(saved["source_window"], source_windows, context + ":source_window")
    return count


def verify_synthetic_run(run: dict[str, Any]) -> tuple[int, int, int, dict[str, str]]:
    context = str(run["id"])
    run_dir, metadata, parameters, thresholds, manifest_count = verify_run_binding(
        run,
        include_locked=False,
    )
    expected_counts = {
        "validation": int(run["validation_traces_per_regime"]),
        "test": int(run["test_traces_per_regime"]),
    }
    settings = metadata.get("effective_settings", {})
    if int(settings.get("validation_per_regime", -1)) != expected_counts["validation"]:
        raise AssertionError(f"{context}: validation trace count differs from registry")
    if int(settings.get("test_per_regime", -1)) != expected_counts["test"]:
        raise AssertionError(f"{context}: test trace count differs from registry")
    if metadata.get("synthetic", {}).get("regime_order") != list(REGIMES):
        raise AssertionError(f"{context}: regime order differs")
    minimum_distance = int(metadata.get("metrics", {}).get("minimum_detection_distance_samples", -1))
    effective_arguments = metadata.get("effective_arguments", {})
    ista_iterations = int(settings["ista_iterations"])
    ista_lambda_factor = float(effective_arguments["ista_lambda_factor"])
    ista_step_safety = float(effective_arguments["ista_step_safety"])
    reference_kernel = np.asarray(parameters["kernel"], dtype=np.float64).reshape(-1)
    reference_kernel /= np.linalg.norm(reference_kernel)
    signal_scale = float(settings["signal_scale_adc"])
    energy_factor = float(settings["energy_kev_per_adc"])
    total = 0
    method_predictions = 0
    input_hashes: dict[str, str] = {}
    for split in SPLITS:
        for regime in REGIMES:
            stem = f"synthetic_{split}_{regime}"
            input_path = run_dir / "inputs" / f"{stem}.npz"
            values = verify_input_archive(input_path, expected_counts[split], f"{context}:{stem}")
            input_hashes[f"{stem}.npz"] = sha256_file(input_path)
            count = values["signal"].shape[0]
            total += count
            for method in METHODS:
                method_predictions += verify_prediction_archive(
                    method=method,
                    signals=values["signal"],
                    trace_ids=values["trace_ids"],
                    signal_scales=[signal_scale] * count,
                    energy_factors=[energy_factor] * count,
                    source_starts=np.full(count, -1, dtype=np.int64),
                    source_windows=np.full(count, -1, dtype=np.int64),
                    parameters=parameters,
                    reference_kernel=reference_kernel,
                    raw_path=run_dir / "raw_predictions" / f"{stem}_{method}.npz",
                    threshold=thresholds[method],
                    score_mode=str(run["score_mode"]),
                    ista_iterations=ista_iterations,
                    ista_lambda_factor=ista_lambda_factor,
                    ista_step_safety=ista_step_safety,
                    minimum_distance=minimum_distance,
                    context=f"{context}:{stem}:{method}",
                )
    expected_total = len(REGIMES) * sum(expected_counts.values())
    if total != expected_total:
        raise AssertionError(f"{context}: verified {total} traces, expected {expected_total}")
    expected_method_predictions = expected_total * len(METHODS)
    if method_predictions != expected_method_predictions:
        raise AssertionError(
            f"{context}: verified {method_predictions} method/trace predictions, "
            f"expected {expected_method_predictions}"
        )
    return total, method_predictions, manifest_count, input_hashes


def verify_locked(run: dict[str, Any], data_dir: Path) -> tuple[int, int, int]:
    context = str(run["id"])
    run_dir, metadata, parameters, thresholds, manifest_count = verify_run_binding(
        run,
        include_locked=True,
    )
    settings = metadata.get("effective_settings", {})
    records, _ = load_locked_cs137(
        data_dir,
        signal_scale_adc=float(settings["signal_scale_adc"]),
        fallback_energy_kev_per_adc=float(settings["energy_kev_per_adc"]),
    )
    expected_windows = int(run["expected_windows"])
    if len(records) != expected_windows or expected_windows < 1:
        raise AssertionError(f"{context}: locked window count differs from registry")
    minimum_distance = int(metadata.get("metrics", {}).get("minimum_detection_distance_samples", -1))
    settings = metadata.get("effective_settings", {})
    effective_arguments = metadata.get("effective_arguments", {})
    reference_kernel = np.asarray(parameters["kernel"], dtype=np.float64).reshape(-1)
    reference_kernel /= np.linalg.norm(reference_kernel)
    method_predictions = 0
    for method in METHODS:
        method_predictions += verify_prediction_archive(
            method=method,
            signals=[record.signal for record in records],
            trace_ids=np.asarray([record.trace_id for record in records]),
            signal_scales=[record.signal_scale_adc for record in records],
            energy_factors=[record.energy_kev_per_adc for record in records],
            source_starts=np.asarray(
                [record.source_start_sample for record in records], dtype=np.int64
            ),
            source_windows=np.asarray([record.source_window for record in records], dtype=np.int64),
            parameters=parameters,
            reference_kernel=reference_kernel,
            raw_path=run_dir / "raw_predictions" / f"cs137_locked_windows_{method}.npz",
            threshold=thresholds[method],
            score_mode=str(run["score_mode"]),
            ista_iterations=int(settings["ista_iterations"]),
            ista_lambda_factor=float(effective_arguments["ista_lambda_factor"]),
            ista_step_safety=float(effective_arguments["ista_step_safety"]),
            minimum_distance=minimum_distance,
            context=context + f":cs137_locked_windows:{method}",
        )
    expected_method_predictions = expected_windows * len(METHODS)
    if method_predictions != expected_method_predictions:
        raise AssertionError(
            f"{context}: verified {method_predictions} locked method/window predictions, "
            f"expected {expected_method_predictions}"
        )
    return expected_windows, method_predictions, manifest_count


def write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = arguments()
    global _FLOAT_ATOL
    _FLOAT_ATOL = float(args.float_tolerance)
    started = time.perf_counter()
    try:
        registry_path = (
            args.registry.expanduser().resolve()
            if args.registry is not None
            else CODE_ROOT
            / "results"
            / (
                "LOCAL_CANONICAL_RUN_REGISTRY.json"
                if args.include_locked
                else "CANONICAL_RUN_REGISTRY.json"
            )
        )
        registry = read_json(registry_path)
        if int(registry.get("schema_version", -1)) != 2:
            raise AssertionError("canonical registry schema_version must be 2")
        runs = registry.get("synthetic_runs")
        if not isinstance(runs, list) or len(runs) != 4:
            raise AssertionError("canonical registry must contain exactly four synthetic runs")
        identifiers = [str(run.get("id")) for run in runs]
        if len(set(identifiers)) != len(identifiers):
            raise AssertionError("canonical registry contains duplicate run IDs")
        total_synthetic = 0
        total_synthetic_method_predictions = 0
        total_manifests = 0
        paired_inputs: dict[str, str] | None = None
        run_reports: list[dict[str, Any]] = []
        for run in runs:
            traces, method_predictions, manifest_count, input_hashes = verify_synthetic_run(run)
            if paired_inputs is None:
                paired_inputs = input_hashes
            elif input_hashes != paired_inputs:
                raise AssertionError(f"{run['id']}: confirmation inputs are not identical across runs")
            total_synthetic += traces
            total_synthetic_method_predictions += method_predictions
            total_manifests += manifest_count
            run_reports.append(
                {
                    "id": run["id"],
                    "score_mode": run["score_mode"],
                    "synthetic_traces_verified": traces,
                    "synthetic_method_trace_predictions_verified": method_predictions,
                    "manifest_entries_verified": manifest_count,
                }
            )
        if total_synthetic < 1:
            raise AssertionError("zero synthetic traces were verified")
        locked = 0
        locked_method_predictions = 0
        if args.include_locked:
            locked_entry = registry.get("locked_continuity")
            if not isinstance(locked_entry, dict):
                raise AssertionError("registry lacks the locked continuity entry")
            locked, locked_method_predictions, locked_manifest_count = verify_locked(
                locked_entry,
                args.data_dir.expanduser().resolve(),
            )
            total_manifests += locked_manifest_count
        scope = "FULL_SYNTHETIC_AND_LOCKED" if args.include_locked else "FULL_SYNTHETIC"
        report = {
            "result": "PASS",
            "status": scope,
            "registry": str(registry_path),
            "registry_sha256": sha256_file(registry_path),
            "canonical_synthetic_runs_verified": len(runs),
            "synthetic_traces_verified": total_synthetic,
            "synthetic_method_trace_predictions_verified": total_synthetic_method_predictions,
            "locked_traces_verified": locked,
            "locked_method_trace_predictions_verified": locked_method_predictions,
            "manifest_entries_verified": total_manifests,
            "paired_input_archives_verified_identical": len(paired_inputs or {}),
            "methods_computationally_regenerated": list(METHODS),
            "run_reports": run_reports,
            "deterministic_fields_verified_element_exact": [
                "model and source hashes",
                "artifact manifests",
                "trace IDs and source mapping",
                "score mode and selected threshold",
                "all-method code and score after float32 serialization",
                "per-trace normalized kernel after float32 serialization",
                "predicted positions, scores, counts, peak coefficients, component coefficients",
                "predicted energies and native lambda-delta",
            ],
            "schema_only_fields": ["runtime_seconds"],
            "reconstruction_note": (
                "Reconstruction arrays were not serialized by the evaluation pipeline and are not "
                "claimed as packaged fields; event outputs are independently regenerated from inputs."
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_report(args.output_json, report)
        print(json.dumps(report, indent=2, sort_keys=True))
    except Exception as error:
        report = {
            "result": "FAIL",
            "status": "FAIL",
            "error_type": type(error).__name__,
            "error": str(error),
            "include_locked": bool(args.include_locked),
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_report(args.output_json, report)
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
