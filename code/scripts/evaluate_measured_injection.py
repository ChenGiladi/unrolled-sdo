#!/usr/bin/env python3
"""Semi-synthetic pulse-injection evaluation on measured detector backgrounds.

This protocol does *not* create measured event truth.  It extracts an empirical
pulse template and amplitude distribution from the dedicated calibration array,
injects known pulses into disjoint reset-free measured background segments, and
runs the exported Unrolled-SDO model on paired uninjected/injected waveforms.

Only detections newly appearing in the injected member of a pair are scored.
Detections that can be paired to an uninjected-background detection are treated
as endogenous measured candidates and are excluded from injection false-positive
counts.  A global score threshold is selected on validation injections only,
written and frozen, and test injections are generated only afterward.

The primary result is therefore a semi-synthetic incremental-detection metric,
not accuracy on naturally occurring measured events and not source activity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy
from scipy.ndimage import maximum_filter1d, median_filter


SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
for import_root in (SCRIPT_DIR, CODE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evaluate import load_exported_model, sha256_file, write_csv, write_json  # noqa: E402
from sdo_unroll.inference import find_events, infer_numpy  # noqa: E402
from sdo_unroll.metrics import match_events  # noqa: E402


DATASET_LABEL = "semi_synthetic_measured_background_injection"
METHOD_LABEL = "full_sdo_unroll_empirical_kernel_paired_increment"


@dataclass(frozen=True)
class MeasuredDataset:
    path: Path
    arrays: dict[str, np.ndarray]
    segments: tuple[np.ndarray, ...]
    eligible_background_indices: np.ndarray
    calibration: np.ndarray
    calibration_start: int
    calibration_end: int
    sample_interval_seconds: float


@dataclass(frozen=True)
class InjectionPair:
    trace_id: str
    split: str
    segment_index: int
    original_start: int
    original_end: int
    background_adc: np.ndarray
    injected_adc: np.ndarray
    injection_component_adc: np.ndarray
    truth_positions: np.ndarray
    truth_areas_adc: np.ndarray
    truth_peak_amplitudes_adc: np.ndarray


@dataclass(frozen=True)
class PairInference:
    pair: InjectionPair
    background_output: dict[str, Any]
    injected_output: dict[str, Any]
    background_runtime_seconds: float
    injected_runtime_seconds: float


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        required=True,
        help="exported FullSDOUnroll parameter JSON; never a PyTorch checkpoint",
    )
    parser.add_argument(
        "--data-npz",
        type=Path,
        default=CODE_ROOT.parent / "data" / "measured" / "signal_1_cropped.npz",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--validation-segments", type=int, default=24)
    parser.add_argument("--test-segments", type=int, default=48)
    parser.add_argument("--injections-per-segment", type=int, default=2)
    parser.add_argument("--sigma-adc", type=float, default=33.6)
    parser.add_argument("--median-window", type=int, default=51)
    parser.add_argument("--template-length", type=int, default=64)
    parser.add_argument("--template-prepeak-samples", type=int, default=5)
    parser.add_argument("--template-target", type=int, default=128)
    parser.add_argument("--template-threshold-sigma", type=float, default=5.0)
    parser.add_argument("--calibration-chunk-length", type=int, default=8192)
    parser.add_argument("--reset-threshold-adc", type=float, default=-2000.0)
    parser.add_argument("--reset-guard-samples", type=int, default=50)
    parser.add_argument("--background-exclusion-sigma", type=float, default=3.0)
    parser.add_argument("--background-exclusion-radius", type=int, default=96)
    parser.add_argument("--edge-guard", type=int, default=96)
    parser.add_argument("--injection-spacing", type=int, default=128)
    parser.add_argument("--signal-scale-adc", type=float, default=200.0)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--background-cancellation-tolerance", type=int, default=5)
    parser.add_argument("--minimum-distance", type=int, default=5)
    parser.add_argument("--threshold-grid-size", type=int, default=96)
    parser.add_argument("--runtime-repeats", type=int, default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="cap split/template/grid sizes for a fast end-to-end integrity run",
    )
    return parser.parse_args(argv)


def effective_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = {
        "validation_segments": int(args.validation_segments),
        "test_segments": int(args.test_segments),
        "injections_per_segment": int(args.injections_per_segment),
        "template_target": int(args.template_target),
        "threshold_grid_size": int(args.threshold_grid_size),
        "runtime_repeats": int(args.runtime_repeats),
        "smoke": bool(args.smoke),
    }
    if args.smoke:
        settings.update(
            validation_segments=min(settings["validation_segments"], 2),
            test_segments=min(settings["test_segments"], 2),
            injections_per_segment=min(settings["injections_per_segment"], 1),
            template_target=min(settings["template_target"], 16),
            threshold_grid_size=min(settings["threshold_grid_size"], 16),
            runtime_repeats=1,
        )
    for key, value in settings.items():
        if key != "smoke" and int(value) < 1:
            raise ValueError(f"{key} must be positive")
    if args.median_window < 3 or args.median_window % 2 == 0:
        raise ValueError("median-window must be an odd integer >=3")
    if args.template_length < 8 or args.template_prepeak_samples < 0:
        raise ValueError("invalid empirical-template geometry")
    if args.template_prepeak_samples >= args.template_length:
        raise ValueError("template-prepeak-samples must be shorter than the template")
    if args.sigma_adc <= 0 or args.signal_scale_adc <= 0:
        raise ValueError("sigma-adc and signal-scale-adc must be positive")
    if args.tolerance < 0 or args.background_cancellation_tolerance < 0:
        raise ValueError("matching tolerances must be nonnegative")
    if args.minimum_distance < 1 or args.injection_spacing < 1:
        raise ValueError("minimum-distance and injection-spacing must be positive")
    return settings


def prepare_output(path: Path) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def preprocess(raw: np.ndarray, median_window: int) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    return values - median_filter(values, size=median_window, mode="reflect")


def region_peaks(mask: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Return one maximum per true region, including boundary-touching regions."""

    binary = np.asarray(mask, dtype=bool).reshape(-1)
    values = np.asarray(score, dtype=np.float64).reshape(-1)
    if binary.size != values.size:
        raise ValueError("mask and score lengths differ")
    padded = np.pad(binary.astype(np.int8), (1, 1))
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    return np.asarray(
        [int(start) + int(np.argmax(values[start:stop])) for start, stop in zip(starts, stops, strict=True)],
        dtype=np.int64,
    )


def load_measured_dataset(npz_path: Path) -> MeasuredDataset:
    path = npz_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"measured NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "segments_concat",
            "segment_lengths",
            "segment_orig_starts",
            "segment_orig_ends",
            "calibration",
            "cal_orig_start",
            "cal_orig_end",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"measured NPZ lacks required arrays: {sorted(missing)}")
        arrays = {key: np.asarray(data[key]) for key in data.files}
    lengths = np.asarray(arrays["segment_lengths"], dtype=np.int64).reshape(-1)
    starts = np.asarray(arrays["segment_orig_starts"], dtype=np.int64).reshape(-1)
    ends = np.asarray(arrays["segment_orig_ends"], dtype=np.int64).reshape(-1)
    concat = np.asarray(arrays["segments_concat"]).reshape(-1)
    if not (lengths.size == starts.size == ends.size) or lengths.size == 0:
        raise ValueError("measured segment index arrays disagree")
    if np.any(lengths <= 0) or np.any(ends - starts != lengths) or int(lengths.sum()) != concat.size:
        raise ValueError("invalid concatenated measured-segment schema")
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    segments = tuple(concat[offsets[i] : offsets[i + 1]] for i in range(lengths.size))
    cal_start = int(np.asarray(arrays["cal_orig_start"]).reshape(-1)[0])
    cal_end = int(np.asarray(arrays["cal_orig_end"]).reshape(-1)[0])
    calibration = np.asarray(arrays["calibration"]).reshape(-1)
    if cal_end <= cal_start or calibration.size != cal_end - cal_start:
        raise ValueError("calibration interval and calibration array disagree")
    disjoint = (ends <= cal_start) | (starts >= cal_end)
    eligible = np.flatnonzero(disjoint).astype(np.int64)
    if eligible.size == 0:
        raise ValueError("no measured background segment is disjoint from calibration")
    index_path = path.with_name("signal_1_cropped_index.json")
    sample_interval = 1e-7
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        sample_interval = float(index.get("sampling_interval_s", sample_interval))
    if not np.isfinite(sample_interval) or sample_interval <= 0:
        raise ValueError("invalid measured sample interval")
    return MeasuredDataset(
        path=path,
        arrays=arrays,
        segments=segments,
        eligible_background_indices=eligible,
        calibration=calibration,
        calibration_start=cal_start,
        calibration_end=cal_end,
        sample_interval_seconds=sample_interval,
    )


def extract_calibration_template(
    calibration: np.ndarray,
    *,
    calibration_start: int,
    sigma_adc: float,
    median_window: int,
    template_length: int,
    prepeak_samples: int,
    target: int,
    threshold_sigma: float,
    chunk_length: int,
    reset_threshold_adc: float,
    reset_guard_samples: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Extract isolated pulses exclusively from the dedicated calibration array."""

    raw = np.asarray(calibration, dtype=np.float64).reshape(-1)
    signal = preprocess(raw, median_window)
    reset_positions = np.flatnonzero(np.diff(raw) < reset_threshold_adc)
    reset_mask = np.zeros(raw.size, dtype=bool)
    for position in reset_positions:
        lo = max(0, int(position) - reset_guard_samples)
        hi = min(raw.size, int(position) + reset_guard_samples + 2)
        reset_mask[lo:hi] = True
    threshold = threshold_sigma * sigma_adc
    peaks = region_peaks(signal > threshold, signal)
    pulses: list[np.ndarray] = []
    areas: list[float] = []
    provenance: list[dict[str, Any]] = []
    for peak_index, peak_value in enumerate(peaks):
        peak = int(peak_value)
        start = peak - prepeak_samples
        stop = start + template_length
        if start < 0 or stop > signal.size or np.any(reset_mask[start:stop]):
            continue
        if peak_index > 0 and peak - int(peaks[peak_index - 1]) < template_length:
            continue
        if peak_index + 1 < peaks.size and int(peaks[peak_index + 1]) - peak < template_length:
            continue
        pulse = signal[start:stop].copy()
        peak_amplitude = float(np.max(pulse))
        positive_area = float(np.sum(np.clip(pulse, 0.0, None)))
        if not np.isfinite(peak_amplitude) or peak_amplitude <= threshold or positive_area <= 0:
            continue
        pulses.append(pulse)
        areas.append(positive_area)
        provenance.append(
            {
                "template_pulse_index": len(pulses) - 1,
                "calibration_chunk": int(start // max(1, chunk_length)),
                "calibration_local_peak": peak,
                "source_sample_peak": calibration_start + peak,
                "extraction_start_local": start,
                "source_sample_start": calibration_start + start,
                "peak_amplitude_adc": peak_amplitude,
                "positive_area_adc": positive_area,
                "source_is_calibration_array": True,
            }
        )
        if len(pulses) == target:
            break
    if len(pulses) < target:
        raise RuntimeError(f"only {len(pulses)} isolated calibration pulses found; target={target}")
    matrix = np.stack(pulses)
    maxima = np.maximum(np.max(matrix, axis=1), np.finfo(float).eps)
    mean_template = np.mean(matrix / maxima[:, None], axis=0)
    peak = int(np.argmax(mean_template))
    tail = np.flatnonzero(mean_template[peak:] > 0.05 * float(mean_template[peak]))
    if not tail.size:
        raise RuntimeError("calibration template has no positive tail")
    truncation = min(template_length, peak + int(tail[-1]) + 3)
    template = mean_template[:truncation]
    total = float(template.sum())
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("calibration template cannot be unit-sum normalised")
    template = template / total
    return template, matrix, provenance, np.asarray(areas, dtype=np.float64)


def split_background_indices(
    eligible: np.ndarray,
    *,
    validation_count: int,
    test_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(eligible, dtype=np.int64).reshape(-1)
    if values.size < validation_count + test_count:
        raise ValueError("insufficient calibration-disjoint background segments")
    permutation = np.random.default_rng(seed).permutation(values)
    validation = permutation[:validation_count]
    test = permutation[validation_count : validation_count + test_count]
    if np.intersect1d(validation, test).size:
        raise AssertionError("validation/test background split overlap")
    return validation, test


def choose_injection_positions(
    background_adc: np.ndarray,
    *,
    rng: np.random.Generator,
    count: int,
    template_length: int,
    sigma_adc: float,
    exclusion_sigma: float,
    exclusion_radius: int,
    edge_guard: int,
    minimum_spacing: int,
) -> np.ndarray:
    signal = np.asarray(background_adc, dtype=np.float64).reshape(-1)
    guard = max(int(exclusion_radius), int(template_length))
    local_abs_max = maximum_filter1d(
        np.abs(signal), size=2 * guard + 1, mode="constant", cval=np.inf
    )
    start = max(int(edge_guard), 1)
    stop = signal.size - int(template_length) - int(edge_guard)
    if stop <= start:
        raise RuntimeError("background segment is too short for guarded injection")
    candidates = np.flatnonzero(
        (np.arange(signal.size) >= start)
        & (np.arange(signal.size) < stop)
        & (local_abs_max < exclusion_sigma * sigma_adc)
    )
    if candidates.size == 0:
        raise RuntimeError("no eligible quiet position in measured background")
    chosen: list[int] = []
    for candidate in rng.permutation(candidates):
        value = int(candidate)
        if all(abs(value - previous) >= minimum_spacing for previous in chosen):
            chosen.append(value)
            if len(chosen) == count:
                break
    if len(chosen) != count:
        raise RuntimeError(f"only {len(chosen)} of {count} guarded injection positions available")
    return np.asarray(sorted(chosen), dtype=np.int64)


def generate_injection_pairs(
    dataset: MeasuredDataset,
    segment_indices: np.ndarray,
    *,
    split: str,
    seed: int,
    template_l1: np.ndarray,
    calibration_areas_adc: np.ndarray,
    median_window: int,
    injections_per_segment: int,
    sigma_adc: float,
    exclusion_sigma: float,
    exclusion_radius: int,
    edge_guard: int,
    injection_spacing: int,
) -> list[InjectionPair]:
    """Generate a split; callers invoke test generation only after threshold freeze."""

    rng = np.random.default_rng(seed)
    starts = np.asarray(dataset.arrays["segment_orig_starts"], dtype=np.int64)
    ends = np.asarray(dataset.arrays["segment_orig_ends"], dtype=np.int64)
    areas = np.sort(np.asarray(calibration_areas_adc, dtype=np.float64).reshape(-1))
    low, high = np.quantile(areas, [0.10, 0.90])
    empirical_areas = areas[(areas >= low) & (areas <= high)]
    if empirical_areas.size == 0:
        raise RuntimeError("calibration pulse-area distribution is empty")
    pairs: list[InjectionPair] = []
    for segment_index_value in np.asarray(segment_indices, dtype=np.int64):
        segment_index = int(segment_index_value)
        raw_background = np.asarray(dataset.segments[segment_index], dtype=np.float64)
        background = preprocess(raw_background, median_window)
        try:
            positions = choose_injection_positions(
                background,
                rng=rng,
                count=injections_per_segment,
                template_length=template_l1.size,
                sigma_adc=sigma_adc,
                exclusion_sigma=exclusion_sigma,
                exclusion_radius=exclusion_radius,
                edge_guard=edge_guard,
                minimum_spacing=injection_spacing,
            )
        except RuntimeError:
            # Eligibility is decided without model output or injection truth.
            # A curated reset-free segment may still be too short or too busy
            # for the requested guarded injections; skip it deterministically
            # instead of weakening the predeclared guards.
            continue
        selected_areas = rng.choice(empirical_areas, size=injections_per_segment, replace=True)
        component = np.zeros(raw_background.size, dtype=np.float64)
        for position, area in zip(positions, selected_areas, strict=True):
            component[position : position + template_l1.size] += float(area) * template_l1
        injected = preprocess(raw_background + component, median_window)
        pairs.append(
            InjectionPair(
                trace_id=f"{split}_{len(pairs):04d}_segment_{segment_index:03d}",
                split=split,
                segment_index=segment_index,
                original_start=int(starts[segment_index]),
                original_end=int(ends[segment_index]),
                background_adc=background,
                injected_adc=injected,
                injection_component_adc=component,
                truth_positions=positions,
                truth_areas_adc=np.asarray(selected_areas, dtype=np.float64),
                truth_peak_amplitudes_adc=np.asarray(selected_areas, dtype=np.float64)
                * float(np.max(template_l1)),
            )
        )
    if not pairs:
        raise RuntimeError(f"no {split} background could satisfy the injection guards")
    return pairs


def infer_pairs(
    pairs: Sequence[InjectionPair],
    parameters: dict[str, Any],
    template_l2: np.ndarray,
    *,
    signal_scale_adc: float,
    repeats: int,
) -> list[PairInference]:
    if not pairs:
        raise ValueError("cannot infer an empty injection split")
    infer_numpy(
        pairs[0].background_adc / signal_scale_adc,
        parameters,
        kernel_override=template_l2,
    )
    result: list[PairInference] = []
    for pair in pairs:
        background_times: list[float] = []
        injected_times: list[float] = []
        background_output: dict[str, Any] | None = None
        injected_output: dict[str, Any] | None = None
        for _ in range(repeats):
            started = time.perf_counter_ns()
            background_output = infer_numpy(
                pair.background_adc / signal_scale_adc,
                parameters,
                kernel_override=template_l2,
            )
            background_times.append((time.perf_counter_ns() - started) * 1e-9)
            started = time.perf_counter_ns()
            injected_output = infer_numpy(
                pair.injected_adc / signal_scale_adc,
                parameters,
                kernel_override=template_l2,
            )
            injected_times.append((time.perf_counter_ns() - started) * 1e-9)
        assert background_output is not None and injected_output is not None
        for output in (background_output, injected_output):
            for key in ("alpha", "energy", "code", "reconstruction"):
                values = np.asarray(output[key], dtype=np.float64).reshape(-1)
                if values.size != pair.background_adc.size or not np.all(np.isfinite(values)):
                    raise RuntimeError(f"invalid {key} inference output for {pair.trace_id}")
        result.append(
            PairInference(
                pair=pair,
                background_output=background_output,
                injected_output=injected_output,
                background_runtime_seconds=float(np.median(background_times)),
                injected_runtime_seconds=float(np.median(injected_times)),
            )
        )
    return result


def paired_incremental_events(
    inference: PairInference,
    threshold: float,
    *,
    minimum_distance: int,
    cancellation_tolerance: int,
) -> dict[str, np.ndarray | list[tuple[int, int]]]:
    background_positions, background_scores = find_events(
        inference.background_output["code"], threshold, minimum_distance=minimum_distance
    )
    injected_positions, injected_scores = find_events(
        inference.injected_output["code"], threshold, minimum_distance=minimum_distance
    )
    persistent_pairs, unmatched_background, incremental_indices = match_events(
        background_positions, injected_positions, cancellation_tolerance
    )
    incremental_positions = injected_positions[incremental_indices]
    incremental_scores = injected_scores[incremental_indices]
    return {
        "background_positions": background_positions,
        "background_scores": background_scores,
        "injected_positions": injected_positions,
        "injected_scores": injected_scores,
        "persistent_pairs": persistent_pairs,
        "unmatched_background_indices": unmatched_background,
        "incremental_indices": incremental_indices,
        "incremental_positions": incremental_positions,
        "incremental_scores": incremental_scores,
    }


def threshold_candidates(
    inferences: Sequence[PairInference], *, minimum_distance: int, grid_size: int
) -> np.ndarray:
    heights: list[np.ndarray] = []
    for inference in inferences:
        for output in (inference.background_output, inference.injected_output):
            _, values = find_events(
                output["code"], np.nextafter(0.0, -np.inf), minimum_distance=minimum_distance
            )
            positive = values[np.isfinite(values) & (values > 0)]
            if positive.size:
                heights.append(positive)
    if not heights:
        return np.asarray([np.inf], dtype=np.float64)
    values = np.concatenate(heights)
    candidates = np.quantile(values, np.linspace(0.0, 1.0, max(2, grid_size)))
    return np.unique(
        np.concatenate(([0.0], candidates, [np.nextafter(float(values.max()), np.inf)]))
    )


def micro_counts(
    inferences: Sequence[PairInference],
    threshold: float,
    *,
    tolerance: int,
    minimum_distance: int,
    cancellation_tolerance: int,
) -> tuple[int, int, int, float, float, float]:
    tp = fp = fn = 0
    for inference in inferences:
        paired = paired_incremental_events(
            inference,
            threshold,
            minimum_distance=minimum_distance,
            cancellation_tolerance=cancellation_tolerance,
        )
        pairs, missed, false = match_events(
            inference.pair.truth_positions,
            np.asarray(paired["incremental_positions"]),
            tolerance,
        )
        tp += len(pairs)
        fn += int(missed.size)
        fp += int(false.size)
    precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def tune_threshold(
    validation_inferences: Sequence[PairInference],
    *,
    tolerance: int,
    minimum_distance: int,
    cancellation_tolerance: int,
    grid_size: int,
) -> tuple[float, list[dict[str, Any]]]:
    candidates = threshold_candidates(
        validation_inferences, minimum_distance=minimum_distance, grid_size=grid_size
    )
    rows: list[dict[str, Any]] = []
    best_index = 0
    best_key = (-np.inf, -np.inf, -np.inf)
    for index, threshold in enumerate(candidates):
        tp, fp, fn, precision, recall, f1 = micro_counts(
            validation_inferences,
            float(threshold),
            tolerance=tolerance,
            minimum_distance=minimum_distance,
            cancellation_tolerance=cancellation_tolerance,
        )
        rows.append(
            {
                "dataset": DATASET_LABEL,
                "method": METHOD_LABEL,
                "split": "injection_validation",
                "threshold_source": "semi_synthetic_injection_validation_only",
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
        )
        key = (round(f1, 15), round(recall, 15), -float(threshold))
        if key > best_key:
            best_key = key
            best_index = index
    rows[best_index]["selected"] = 1
    return float(rows[best_index]["threshold"]), rows


def evaluate_split(
    inferences: Sequence[PairInference],
    threshold: float,
    *,
    tolerance: int,
    minimum_distance: int,
    cancellation_tolerance: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    trace_rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    offsets: list[int] = []
    tp_total = fp_total = fn_total = 0
    for inference in inferences:
        paired = paired_incremental_events(
            inference,
            threshold,
            minimum_distance=minimum_distance,
            cancellation_tolerance=cancellation_tolerance,
        )
        incremental_positions = np.asarray(paired["incremental_positions"], dtype=np.int64)
        incremental_scores = np.asarray(paired["incremental_scores"], dtype=np.float64)
        truth_pairs, missed_truth, false_incremental = match_events(
            inference.pair.truth_positions, incremental_positions, tolerance
        )
        tp, fn, fp = len(truth_pairs), int(missed_truth.size), int(false_incremental.size)
        tp_total += tp
        fn_total += fn
        fp_total += fp
        truth_to_estimate = {truth_index: estimate_index for truth_index, estimate_index in truth_pairs}
        matched_incremental = {estimate_index for _, estimate_index in truth_pairs}
        for truth_index, (position, area, peak) in enumerate(
            zip(
                inference.pair.truth_positions,
                inference.pair.truth_areas_adc,
                inference.pair.truth_peak_amplitudes_adc,
                strict=True,
            )
        ):
            estimate_index = truth_to_estimate.get(truth_index)
            estimated_position = (
                int(incremental_positions[estimate_index]) if estimate_index is not None else None
            )
            offset = estimated_position - int(position) if estimated_position is not None else None
            if offset is not None:
                offsets.append(abs(offset))
            truth_rows.append(
                {
                    "dataset": DATASET_LABEL,
                    "split": inference.pair.split,
                    "trace_id": inference.pair.trace_id,
                    "segment_index": inference.pair.segment_index,
                    "truth_index": truth_index,
                    "truth_position": int(position),
                    "injected_area_adc": float(area),
                    "injected_peak_amplitude_adc": float(peak),
                    "status": "matched" if estimate_index is not None else "missed",
                    "matched_incremental_position": estimated_position,
                    "offset_samples": offset,
                    "has_injection_truth": True,
                    "has_measured_event_truth": False,
                }
            )
        for event_index, (position, score) in enumerate(
            zip(incremental_positions, incremental_scores, strict=True)
        ):
            event_rows.append(
                {
                    "dataset": DATASET_LABEL,
                    "split": inference.pair.split,
                    "trace_id": inference.pair.trace_id,
                    "segment_index": inference.pair.segment_index,
                    "event_index": event_index,
                    "position": int(position),
                    "score": float(score),
                    "status": "matched_injection" if event_index in matched_incremental else "incremental_false_positive",
                    "has_injection_truth": True,
                    "has_measured_event_truth": False,
                }
            )
        precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fn == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        trace_rows.append(
            {
                "dataset": DATASET_LABEL,
                "method": METHOD_LABEL,
                "split": inference.pair.split,
                "trace_id": inference.pair.trace_id,
                "segment_index": inference.pair.segment_index,
                "original_start_sample": inference.pair.original_start,
                "original_end_sample": inference.pair.original_end,
                "n_samples": inference.pair.background_adc.size,
                "injection_truth_events": inference.pair.truth_positions.size,
                "background_detections": np.asarray(paired["background_positions"]).size,
                "injected_detections": np.asarray(paired["injected_positions"]).size,
                "persistent_detections": len(paired["persistent_pairs"]),
                "incremental_detections": incremental_positions.size,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "threshold": threshold,
                "background_runtime_seconds": inference.background_runtime_seconds,
                "injected_runtime_seconds": inference.injected_runtime_seconds,
                "background_native_lambda_delta": float(inference.background_output["lambda_delta"]),
                "injected_native_lambda_delta": float(inference.injected_output["lambda_delta"]),
                "has_injection_truth": True,
                "has_measured_event_truth": False,
            }
        )
    precision = tp_total / (tp_total + fp_total) if tp_total + fp_total else 0.0
    recall = tp_total / (tp_total + fn_total) if tp_total + fn_total else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "traces": len(inferences),
        "injection_truth_events": tp_total + fn_total,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timing_mae_samples": float(np.mean(offsets)) if offsets else None,
        "metric_scope": "known injected pulses and injection-induced detections only",
    }
    return trace_rows, truth_rows, event_rows, summary


def hash_injection_plan(pairs: Sequence[InjectionPair]) -> str:
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update(pair.trace_id.encode("utf-8"))
        for values in (pair.truth_positions, pair.truth_areas_adc):
            array = np.ascontiguousarray(values)
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def pack_ragged(arrays: Sequence[np.ndarray], dtype: Any) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for index, array in enumerate(arrays):
        offsets[index + 1] = offsets[index] + np.asarray(array).size
    if offsets[-1]:
        values = np.concatenate([np.asarray(array, dtype=dtype).reshape(-1) for array in arrays])
    else:
        values = np.empty(0, dtype=dtype)
    return values, offsets


def write_raw_predictions(
    path: Path,
    inferences: Sequence[PairInference],
    threshold: float,
    *,
    minimum_distance: int,
    cancellation_tolerance: int,
) -> None:
    pairs = [inference.pair for inference in inferences]
    raw_fields: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    getters = {
        "background_preprocessed_adc": lambda item: item.pair.background_adc,
        "injected_preprocessed_adc": lambda item: item.pair.injected_adc,
        "injection_component_adc": lambda item: item.pair.injection_component_adc,
        "background_alpha": lambda item: item.background_output["alpha"],
        "background_code": lambda item: item.background_output["code"],
        "background_reconstruction": lambda item: item.background_output["reconstruction"],
        "injected_alpha": lambda item: item.injected_output["alpha"],
        "injected_code": lambda item: item.injected_output["code"],
        "injected_reconstruction": lambda item: item.injected_output["reconstruction"],
    }
    for name, getter in getters.items():
        raw_fields[name] = pack_ragged([np.asarray(getter(item)) for item in inferences], np.float32)
    event_fields: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "truth_positions": pack_ragged([pair.truth_positions for pair in pairs], np.int64),
        "truth_areas_adc": pack_ragged([pair.truth_areas_adc for pair in pairs], np.float64),
    }
    incremental_positions: list[np.ndarray] = []
    background_positions: list[np.ndarray] = []
    injected_positions: list[np.ndarray] = []
    for inference in inferences:
        paired = paired_incremental_events(
            inference,
            threshold,
            minimum_distance=minimum_distance,
            cancellation_tolerance=cancellation_tolerance,
        )
        incremental_positions.append(np.asarray(paired["incremental_positions"]))
        background_positions.append(np.asarray(paired["background_positions"]))
        injected_positions.append(np.asarray(paired["injected_positions"]))
    event_fields.update(
        incremental_positions=pack_ragged(incremental_positions, np.int64),
        background_positions=pack_ragged(background_positions, np.int64),
        injected_positions=pack_ragged(injected_positions, np.int64),
    )
    payload: dict[str, np.ndarray] = {
        "trace_ids": np.asarray([pair.trace_id for pair in pairs]),
        "splits": np.asarray([pair.split for pair in pairs]),
        "segment_indices": np.asarray([pair.segment_index for pair in pairs], dtype=np.int64),
        "original_starts": np.asarray([pair.original_start for pair in pairs], dtype=np.int64),
        "original_ends": np.asarray([pair.original_end for pair in pairs], dtype=np.int64),
        "frozen_threshold": np.asarray(threshold, dtype=np.float64),
    }
    for name, (values, offsets) in {**raw_fields, **event_fields}.items():
        payload[f"{name}_values"] = values
        payload[f"{name}_offsets"] = offsets
    np.savez_compressed(path, **payload)


def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = effective_settings(args)
    output_dir = prepare_output(args.output_dir)
    model_path = args.model_json.expanduser().resolve()
    parameters, _ = load_exported_model(model_path)
    dataset = load_measured_dataset(args.data_npz)
    if dataset.eligible_background_indices.size < settings["validation_segments"] + settings["test_segments"]:
        raise ValueError("not enough calibration-disjoint backgrounds for requested split")

    template_l1, pulse_matrix, template_provenance, calibration_areas = extract_calibration_template(
        dataset.calibration,
        calibration_start=dataset.calibration_start,
        sigma_adc=args.sigma_adc,
        median_window=args.median_window,
        template_length=args.template_length,
        prepeak_samples=args.template_prepeak_samples,
        target=settings["template_target"],
        threshold_sigma=args.template_threshold_sigma,
        chunk_length=args.calibration_chunk_length,
        reset_threshold_adc=args.reset_threshold_adc,
        reset_guard_samples=args.reset_guard_samples,
    )
    template_l2 = template_l1 / np.linalg.norm(template_l1)
    validation_indices, test_indices = split_background_indices(
        dataset.eligible_background_indices,
        validation_count=settings["validation_segments"],
        test_count=settings["test_segments"],
        seed=args.seed,
    )

    # Stage 1: generate and evaluate validation injections only.
    validation_seed = int(args.seed) + 1_000_003
    validation_pairs = generate_injection_pairs(
        dataset,
        validation_indices,
        split="injection_validation",
        seed=validation_seed,
        template_l1=template_l1,
        calibration_areas_adc=calibration_areas,
        median_window=args.median_window,
        injections_per_segment=settings["injections_per_segment"],
        sigma_adc=args.sigma_adc,
        exclusion_sigma=args.background_exclusion_sigma,
        exclusion_radius=args.background_exclusion_radius,
        edge_guard=args.edge_guard,
        injection_spacing=args.injection_spacing,
    )
    validation_inferences = infer_pairs(
        validation_pairs,
        parameters,
        template_l2,
        signal_scale_adc=args.signal_scale_adc,
        repeats=settings["runtime_repeats"],
    )
    threshold, threshold_rows = tune_threshold(
        validation_inferences,
        tolerance=args.tolerance,
        minimum_distance=args.minimum_distance,
        cancellation_tolerance=args.background_cancellation_tolerance,
        grid_size=settings["threshold_grid_size"],
    )
    write_csv(output_dir / "threshold_search.csv", threshold_rows)
    selected_threshold = {
        "dataset": DATASET_LABEL,
        "method": METHOD_LABEL,
        "threshold": threshold,
        "threshold_source": "semi_synthetic_injection_validation_only",
        "validation_injection_plan_sha256": hash_injection_plan(validation_pairs),
        "test_data_generated_or_inferred_before_selection": False,
    }
    write_json(output_dir / "selected_threshold.json", selected_threshold)
    threshold_file_hash_before_test = sha256_file(output_dir / "selected_threshold.json")

    # Stage 2: only after the threshold artifact exists, generate the test injections.
    test_seed = int(args.seed) + 2_000_003
    test_pairs = generate_injection_pairs(
        dataset,
        test_indices,
        split="injection_test",
        seed=test_seed,
        template_l1=template_l1,
        calibration_areas_adc=calibration_areas,
        median_window=args.median_window,
        injections_per_segment=settings["injections_per_segment"],
        sigma_adc=args.sigma_adc,
        exclusion_sigma=args.background_exclusion_sigma,
        exclusion_radius=args.background_exclusion_radius,
        edge_guard=args.edge_guard,
        injection_spacing=args.injection_spacing,
    )
    test_inferences = infer_pairs(
        test_pairs,
        parameters,
        template_l2,
        signal_scale_adc=args.signal_scale_adc,
        repeats=settings["runtime_repeats"],
    )

    validation_rows, validation_truth, validation_events, validation_summary = evaluate_split(
        validation_inferences,
        threshold,
        tolerance=args.tolerance,
        minimum_distance=args.minimum_distance,
        cancellation_tolerance=args.background_cancellation_tolerance,
    )
    test_rows, test_truth, test_events, test_summary = evaluate_split(
        test_inferences,
        threshold,
        tolerance=args.tolerance,
        minimum_distance=args.minimum_distance,
        cancellation_tolerance=args.background_cancellation_tolerance,
    )
    write_csv(output_dir / "injection_trace_metrics.csv", [*validation_rows, *test_rows])
    write_csv(output_dir / "injection_truth.csv", [*validation_truth, *test_truth])
    # Every test configuration has at least one event; still permit a zero-FP perfect run.
    if validation_events or test_events:
        write_csv(output_dir / "injection_incremental_events.csv", [*validation_events, *test_events])
    else:
        (output_dir / "injection_incremental_events.csv").write_text(
            "dataset,split,trace_id,position,status\n", encoding="utf-8"
        )
    write_csv(output_dir / "template_pulse_provenance.csv", template_provenance)
    np.savetxt(
        output_dir / "empirical_template.csv",
        np.column_stack((np.arange(template_l1.size), template_l1, template_l2)),
        delimiter=",",
        header="sample,template_l1,template_l2",
        comments="",
    )
    all_inferences = [*validation_inferences, *test_inferences]
    write_raw_predictions(
        output_dir / "injection_raw_predictions.npz",
        all_inferences,
        threshold,
        minimum_distance=args.minimum_distance,
        cancellation_tolerance=args.background_cancellation_tolerance,
    )

    summary = {
        "dataset": DATASET_LABEL,
        "verdict_scope": "semi-synthetic incremental pulse detection on measured backgrounds",
        "has_injection_truth": True,
        "has_measured_event_truth": False,
        "is_measured_event_accuracy": False,
        "is_source_activity_validation": False,
        "sample_rate_hz": 1.0 / dataset.sample_interval_seconds,
        "native_sample_rate_used_without_resampling": True,
        "threshold": selected_threshold,
        "validation": validation_summary,
        "test_primary": test_summary,
        "limitations": [
            "Truth exists only for injected pulses; naturally occurring measured events remain unlabeled.",
            "Paired cancellation requires an uninjected counterpart and is an evaluation device, not a deployable detector mode.",
            "Calibration template, empirical injection amplitudes, and backgrounds come from one acquisition.",
            "The empirical-kernel override disables the network's Gamma-shape adaptation block.",
            "The model schedules were learned at 1 MHz but are evaluated at the native 10 MHz without retraining.",
            "Quiet-position exclusion avoids strong endogenous candidates and does not test natural overlap or severe pile-up.",
            "Selected reset-free background segments are a curated subset rather than independent acquisitions.",
        ],
    }
    write_json(output_dir / "injection_summary.json", summary)

    starts = np.asarray(dataset.arrays["segment_orig_starts"], dtype=np.int64)
    ends = np.asarray(dataset.arrays["segment_orig_ends"], dtype=np.int64)
    selected_indices = np.concatenate((validation_indices, test_indices))
    selected_disjoint = bool(
        np.all(
            (ends[selected_indices] <= dataset.calibration_start)
            | (starts[selected_indices] >= dataset.calibration_end)
        )
    )
    index_path = dataset.path.with_name("signal_1_cropped_index.json")
    run_metadata = {
        "command": [sys.executable, *sys.argv],
        "arguments": vars(args),
        "effective_settings": settings,
        "model_json": {"path": model_path, "sha256": sha256_file(model_path)},
        "measured_data": {
            "path": dataset.path,
            "sha256": sha256_file(dataset.path),
            "index_path": index_path if index_path.is_file() else None,
            "index_sha256": sha256_file(index_path) if index_path.is_file() else None,
            "calibration_interval_source_samples": [dataset.calibration_start, dataset.calibration_end],
            "background_segments_total": len(dataset.segments),
            "calibration_disjoint_background_segments": int(dataset.eligible_background_indices.size),
            "selected_backgrounds_disjoint_from_calibration": selected_disjoint,
            "has_measured_event_ground_truth": False,
        },
        "split": {
            "split_seed": args.seed,
            "validation_segment_indices": validation_indices,
            "test_segment_indices": test_indices,
            "validation_test_disjoint": bool(np.intersect1d(validation_indices, test_indices).size == 0),
            "validation_injection_seed": validation_seed,
            "test_injection_seed": test_seed,
        },
        "template": {
            "source": "dedicated calibration array only",
            "isolated_pulses": pulse_matrix.shape[0],
            "initial_length_samples": args.template_length,
            "final_length_samples": template_l1.size,
            "unit_sum": float(template_l1.sum()),
            "l2_norm": float(np.linalg.norm(template_l2)),
            "calibration_area_adc_quantiles": {
                str(q): float(np.quantile(calibration_areas, q)) for q in (0.1, 0.5, 0.9)
            },
        },
        "protocol": {
            "label": DATASET_LABEL,
            "threshold_source": "injection validation only",
            "threshold_frozen_before_test_generation": True,
            "selected_threshold_sha256_before_test_generation": threshold_file_hash_before_test,
            "validation_plan_sha256": hash_injection_plan(validation_pairs),
            "test_plan_sha256": hash_injection_plan(test_pairs),
            "paired_background_cancellation": (
                "maximum-cardinality/minimum-distance matching removes injected-trace detections "
                "that persist from the uninjected member before injection truth is scored"
            ),
            "background_preprocessing": f"reflect-mode running median, width {args.median_window}",
            "injection_domain": "raw measured ADC before identical preprocessing of each pair",
            "sample_rate_transfer": "native 10 MHz, no resampling, empirical-kernel override",
        },
        "source_code": {
            "evaluate_measured_injection": {
                "path": Path(__file__).resolve(),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "numpy_inference": {
                "path": CODE_ROOT / "sdo_unroll" / "inference.py",
                "sha256": sha256_file(CODE_ROOT / "sdo_unroll" / "inference.py"),
            },
            "event_matching": {
                "path": CODE_ROOT / "sdo_unroll" / "metrics.py",
                "sha256": sha256_file(CODE_ROOT / "sdo_unroll" / "metrics.py"),
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "limitations": summary["limitations"],
    }
    if not selected_disjoint:
        raise AssertionError("selected background segment overlaps the calibration interval")
    write_json(output_dir / "run_metadata.json", run_metadata)

    artifacts = []
    for artifact in sorted(item for item in output_dir.iterdir() if item.is_file()):
        artifacts.append(
            {"path": artifact.name, "bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)}
        )
    write_json(output_dir / "artifact_manifest.json", {"artifacts": artifacts})
    print(f"saved {DATASET_LABEL} artifacts to {output_dir}")
    print(
        "test injection-only: "
        f"P={test_summary['precision']:.3f} R={test_summary['recall']:.3f} "
        f"F1={test_summary['f1']:.3f} ({test_summary['injection_truth_events']} injections)"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
