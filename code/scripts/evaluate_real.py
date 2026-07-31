#!/usr/bin/env python3
"""Exploratory frozen-threshold agreement test on curated measured segments.

There is no pulse-level ground truth for these data.  This script therefore
reports event counts/rates and agreement with the exact empirical-template
matched-filter reference protocol; it does not report accuracy, precision,
recall, or F1.  The unrolled-model threshold must come from a completed
synthetic evaluation and is never tuned on the measured segments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy
from scipy.ndimage import median_filter
from scipy.signal import correlate


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from evaluate import load_exported_model, sha256_file  # noqa: E402
from sdo_unroll.inference import find_events, infer_numpy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model-json", type=Path, required=True)
    parser.add_argument(
        "--evaluation-summary",
        type=Path,
        required=True,
        help="evaluation_summary.csv supplying the frozen full_sdo_unroll threshold",
    )
    parser.add_argument(
        "--data-npz",
        type=Path,
        default=CODE_ROOT.parent / "data" / "measured" / "signal_1_cropped.npz",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sigma-adc", type=float, default=33.6)
    parser.add_argument("--threshold-multiplier", type=float, default=5.0)
    parser.add_argument("--median-window", type=int, default=51)
    parser.add_argument("--template-length", type=int, default=64)
    parser.add_argument("--template-target", type=int, default=500)
    parser.add_argument("--expected-template-pulses", type=int, default=510)
    parser.add_argument("--template-max-segments", type=int, default=200)
    parser.add_argument("--analysis-segments", type=int, default=20)
    parser.add_argument("--signal-scale-adc", type=float, default=200.0)
    parser.add_argument("--minimum-distance", type=int, default=5)
    parser.add_argument("--runtime-repeats", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def prepare_output(path: Path) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if math.isfinite(item) else None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        ""
                        if row.get(key) is None
                        or (
                            isinstance(row.get(key), (float, np.floating))
                            and not np.isfinite(float(row[key]))
                        )
                        else row.get(key)
                    )
                    for key in fields
                }
            )


def load_frozen_threshold(summary_path: Path, model_path: Path) -> tuple[float, dict[str, Any]]:
    path = summary_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"evaluation summary not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("method") == "full_sdo_unroll"]
    thresholds = {float(row["threshold"]) for row in rows if row.get("threshold")}
    if len(thresholds) != 1:
        raise ValueError("evaluation summary must contain one frozen full_sdo_unroll threshold")
    if any(row.get("threshold_source") != "synthetic_validation_only" for row in rows):
        raise ValueError("model threshold was not selected by a validation-only protocol")
    run_metadata_path = path.parent / "run_metadata.json"
    if not run_metadata_path.is_file():
        raise FileNotFoundError("synthetic evaluation run_metadata.json is required for provenance")
    metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    selection_data = metadata.get("threshold_policy", {}).get("selection_data")
    if selection_data != ["nominal"]:
        raise ValueError(
            "measured continuity evaluation requires a nominal-validation-only threshold"
        )
    if any(row.get("threshold_selection_regimes") != "nominal" for row in rows):
        raise ValueError("evaluation-summary threshold regime metadata is not nominal")
    expected_model_hash = metadata.get("model", {}).get("sha256")
    actual_model_hash = sha256_file(model_path)
    if expected_model_hash != actual_model_hash:
        raise ValueError("evaluation summary was produced by a different exported model JSON")
    return thresholds.pop(), {
        "summary_path": path,
        "summary_sha256": sha256_file(path),
        "run_metadata_path": run_metadata_path,
        "run_metadata_sha256": sha256_file(run_metadata_path),
        "threshold_source": "synthetic validation only",
        "threshold_selection_regimes": selection_data,
    }


def contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """Exact reference behavior; boundary-touching regions are omitted."""

    transitions = np.diff(np.asarray(mask, dtype=np.int8))
    rises = np.flatnonzero(transitions == 1) + 1
    falls = np.flatnonzero(transitions == -1) + 1
    if rises.size and falls.size and falls[0] < rises[0]:
        falls = falls[1:]
    count = min(rises.size, falls.size)
    return [
        (int(rise), int(fall))
        for rise, fall in zip(rises[:count], falls[:count], strict=True)
        if fall > rise
    ]


def preprocess_segment(raw: np.ndarray, median_window: int) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64)
    return values - median_filter(values, size=median_window, mode="reflect")


def load_segments(npz_path: Path) -> tuple[dict[str, np.ndarray], list[np.ndarray], np.ndarray]:
    path = npz_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"curated measured NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "segments_concat",
            "segment_lengths",
            "segment_orig_starts",
            "segment_orig_ends",
        }
        if not required.issubset(data.files):
            raise ValueError(f"measured NPZ lacks required arrays: {sorted(required.difference(data.files))}")
        arrays = {key: np.asarray(data[key]) for key in data.files}
    lengths = np.asarray(arrays["segment_lengths"], dtype=np.int64)
    concat = np.asarray(arrays["segments_concat"])
    if lengths.ndim != 1 or np.any(lengths <= 0) or int(lengths.sum()) != concat.size:
        raise ValueError("invalid concatenated-segment schema")
    ends = np.cumsum(lengths)
    starts = ends - lengths
    segments = [concat[start:end] for start, end in zip(starts, ends, strict=True)]
    # Stable descending order intentionally preserves archive order for ties;
    # reversing an ascending argsort changes the 500-pulse overshoot.
    order = np.argsort(-lengths, kind="stable")
    return arrays, segments, order


def extract_empirical_template(
    segments: Sequence[np.ndarray],
    order: np.ndarray,
    *,
    sigma_adc: float,
    threshold_multiplier: float,
    median_window: int,
    template_length: int,
    target: int,
    max_segments: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    threshold = threshold_multiplier * sigma_adc
    half = template_length // 2
    pulses: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    for scan_rank, segment_index in enumerate(order[:max_segments]):
        signal = preprocess_segment(segments[int(segment_index)], median_window)
        regions = contiguous_regions(signal > threshold)
        peaks = np.asarray(
            [rise + int(np.argmax(signal[rise:fall])) for rise, fall in regions], dtype=np.int64
        )
        peaks.sort()
        accepted = 0
        for peak_index, peak in enumerate(peaks):
            if peak < half or peak + half >= signal.size:
                continue
            if peak_index > 0 and peaks[peak_index - 1] > peak - template_length:
                continue
            if peak_index + 1 < peaks.size and peaks[peak_index + 1] < peak + template_length:
                continue
            start = int(peak) - 5
            pulse = signal[start : start + template_length]
            if pulse.size != template_length:
                continue
            pulses.append(pulse.copy())
            provenance.append(
                {
                    "template_pulse_index": len(pulses) - 1,
                    "scan_rank": scan_rank,
                    "segment_index": int(segment_index),
                    "peak_position": int(peak),
                    "extraction_start": start,
                }
            )
            accepted += 1
        if len(pulses) >= target:
            break
    if not pulses:
        raise RuntimeError("no isolated pulses available for empirical template")
    matrix = np.stack(pulses)
    normalisers = np.maximum(matrix.max(axis=1), 1.0)
    mean_template = np.mean(matrix / normalisers[:, None], axis=0)
    peak = int(np.argmax(mean_template))
    above = np.flatnonzero(mean_template[peak:] > 0.05 * float(mean_template.max()))
    if not above.size:
        raise RuntimeError("empirical template has no positive tail")
    truncation = min(peak + int(above[-1]) + 3, template_length)
    template_l1 = mean_template[:truncation]
    total = float(template_l1.sum())
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("empirical template cannot be unit-sum normalised")
    template_l1 = template_l1 / total
    return template_l1, matrix, provenance


def empirical_matched_filter(
    signal: np.ndarray,
    template_l1: np.ndarray,
    *,
    sigma_adc: float,
    threshold_multiplier: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    energy = float(np.sum(template_l1**2))
    output = correlate(signal, template_l1, mode="same") / (energy + 1e-12)
    threshold = threshold_multiplier * sigma_adc / np.sqrt(energy + 1e-12)
    regions = contiguous_regions(output > threshold)
    positions = np.asarray(
        [rise + int(np.argmax(output[rise:fall])) for rise, fall in regions], dtype=np.int64
    )
    amplitudes = signal[positions] if positions.size else np.empty(0, dtype=np.float64)
    return output, positions, amplitudes, float(threshold)


def pad_dense(arrays: Sequence[np.ndarray], *, fill: float = np.nan) -> np.ndarray:
    width = max(array.size for array in arrays)
    result = np.full((len(arrays), width), fill, dtype=np.float32)
    for row, array in enumerate(arrays):
        result[row, : array.size] = array
    return result


def pad_events(arrays: Sequence[np.ndarray], *, fill: int | float, dtype: Any) -> np.ndarray:
    width = max(1, max(array.size for array in arrays))
    result = np.full((len(arrays), width), fill, dtype=dtype)
    for row, array in enumerate(arrays):
        result[row, : array.size] = array
    return result


def aggregate_rates(rates: np.ndarray, counts: np.ndarray, durations: np.ndarray) -> dict[str, float | int]:
    return {
        "events_total": int(counts.sum()),
        "rate_per_second_mean_across_segments": float(rates.mean()),
        "rate_per_second_std_population_across_segments": float(rates.std(ddof=0)),
        "rate_per_second_std_sample_across_segments": float(rates.std(ddof=1)),
        "pooled_rate_per_second": float(counts.sum() / durations.sum()),
    }


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.runtime_repeats = 1
    if args.runtime_repeats < 1 or args.analysis_segments < 1:
        raise ValueError("runtime repeats and analysis segment count must be positive")
    output_dir = prepare_output(args.output_dir)
    model_path = args.model_json.expanduser().resolve()
    parameters, _ = load_exported_model(model_path)
    threshold, threshold_provenance = load_frozen_threshold(
        args.evaluation_summary, model_path
    )
    data_path = args.data_npz.expanduser().resolve()
    arrays, segments, order = load_segments(data_path)
    index_path = data_path.with_name("signal_1_cropped_index.json")
    index_metadata = (
        json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    )
    sample_interval = float(index_metadata.get("sampling_interval_s", 1e-7))

    template_l1, pulse_matrix, template_provenance = extract_empirical_template(
        segments,
        order,
        sigma_adc=args.sigma_adc,
        threshold_multiplier=args.threshold_multiplier,
        median_window=args.median_window,
        template_length=args.template_length,
        target=args.template_target,
        max_segments=args.template_max_segments,
    )
    if pulse_matrix.shape[0] != args.expected_template_pulses:
        raise RuntimeError(
            f"stable reference extraction yielded {pulse_matrix.shape[0]} pulses; "
            f"expected {args.expected_template_pulses}"
        )
    template_l2 = template_l1 / np.linalg.norm(template_l1)
    analysis_order = order[: args.analysis_segments]
    # Untimed FFT-size warm-up on the first selected segment.
    first_signal = preprocess_segment(segments[int(analysis_order[0])], args.median_window)
    infer_numpy(first_signal / args.signal_scale_adc, parameters, kernel_override=template_l2)

    segment_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    preprocessed: list[np.ndarray] = []
    alpha_arrays: list[np.ndarray] = []
    code_arrays: list[np.ndarray] = []
    mf_arrays: list[np.ndarray] = []
    unrolled_positions_all: list[np.ndarray] = []
    unrolled_scores_all: list[np.ndarray] = []
    mf_positions_all: list[np.ndarray] = []
    mf_amplitudes_all: list[np.ndarray] = []
    unrolled_times: list[float] = []
    mf_times: list[float] = []

    starts = np.asarray(arrays["segment_orig_starts"], dtype=np.int64)
    ends = np.asarray(arrays["segment_orig_ends"], dtype=np.int64)
    for rank, segment_index_value in enumerate(analysis_order):
        segment_index = int(segment_index_value)
        signal = preprocess_segment(segments[segment_index], args.median_window)
        scaled = signal / args.signal_scale_adc
        model_elapsed: list[float] = []
        model_output: dict[str, Any] | None = None
        for _ in range(args.runtime_repeats):
            started = time.perf_counter_ns()
            model_output = infer_numpy(
                scaled, parameters, kernel_override=template_l2
            )
            model_elapsed.append((time.perf_counter_ns() - started) * 1e-9)
        assert model_output is not None
        unrolled_positions, unrolled_scores = find_events(
            model_output["code"], threshold, minimum_distance=args.minimum_distance
        )

        mf_elapsed: list[float] = []
        mf_output = mf_positions = mf_amplitudes = None
        mf_threshold = float("nan")
        for _ in range(args.runtime_repeats):
            started = time.perf_counter_ns()
            mf_output, mf_positions, mf_amplitudes, mf_threshold = empirical_matched_filter(
                signal,
                template_l1,
                sigma_adc=args.sigma_adc,
                threshold_multiplier=args.threshold_multiplier,
            )
            mf_elapsed.append((time.perf_counter_ns() - started) * 1e-9)
        assert mf_output is not None and mf_positions is not None and mf_amplitudes is not None
        duration = signal.size * sample_interval
        unrolled_rate = unrolled_positions.size / duration
        mf_rate = mf_positions.size / duration
        native_rate = float(model_output["lambda_delta"]) / sample_interval
        unrolled_time = float(np.median(model_elapsed))
        mf_time = float(np.median(mf_elapsed))
        segment_rows.append(
            {
                "analysis_rank": rank,
                "segment_index": segment_index,
                "original_start_sample": int(starts[segment_index]),
                "original_end_sample": int(ends[segment_index]),
                "n_samples": signal.size,
                "duration_seconds": duration,
                "unrolled_events": unrolled_positions.size,
                "unrolled_rate_per_second": unrolled_rate,
                "unrolled_native_rate_per_second": native_rate,
                "unrolled_inference_seconds": unrolled_time,
                "empirical_mf_events": mf_positions.size,
                "empirical_mf_rate_per_second": mf_rate,
                "empirical_mf_inference_seconds": mf_time,
                "rate_difference_unrolled_minus_mf_per_second": unrolled_rate - mf_rate,
            }
        )
        code = np.asarray(model_output["code"], dtype=np.float64)
        area_factor = args.signal_scale_adc * float(template_l2.sum())
        for event_index, (position, score) in enumerate(
            zip(unrolled_positions, unrolled_scores, strict=True)
        ):
            event_rows.append(
                {
                    "method": "full_sdo_unroll_empirical_kernel",
                    "analysis_rank": rank,
                    "segment_index": segment_index,
                    "event_index": event_index,
                    "position": int(position),
                    "score": float(score),
                    "estimated_area_adc": float(code[position] * area_factor),
                    "has_event_ground_truth": False,
                }
            )
        for event_index, (position, amplitude) in enumerate(
            zip(mf_positions, mf_amplitudes, strict=True)
        ):
            event_rows.append(
                {
                    "method": "empirical_matched_filter_reference",
                    "analysis_rank": rank,
                    "segment_index": segment_index,
                    "event_index": event_index,
                    "position": int(position),
                    "score": float(mf_output[position]),
                    "estimated_peak_amplitude_adc": float(amplitude),
                    "has_event_ground_truth": False,
                }
            )
        preprocessed.append(signal)
        alpha_arrays.append(np.asarray(model_output["alpha"], dtype=np.float64))
        code_arrays.append(code)
        mf_arrays.append(np.asarray(mf_output, dtype=np.float64))
        unrolled_positions_all.append(unrolled_positions)
        unrolled_scores_all.append(unrolled_scores)
        mf_positions_all.append(mf_positions)
        mf_amplitudes_all.append(mf_amplitudes)
        unrolled_times.append(unrolled_time)
        mf_times.append(mf_time)

    write_csv(output_dir / "real_segment_metrics.csv", segment_rows)
    write_csv(output_dir / "real_events.csv", event_rows)
    write_csv(output_dir / "template_pulse_provenance.csv", template_provenance)
    np.savetxt(
        output_dir / "empirical_template.csv",
        np.column_stack((np.arange(template_l1.size), template_l1, template_l2)),
        delimiter=",",
        header="sample,template_l1,template_l2",
        comments="",
    )
    np.savez_compressed(
        output_dir / "real_raw_predictions.npz",
        segment_indices=np.asarray(analysis_order, dtype=np.int64),
        segment_lengths=np.asarray([array.size for array in preprocessed], dtype=np.int64),
        preprocessed_signal_adc=pad_dense(preprocessed),
        unrolled_alpha=pad_dense(alpha_arrays),
        unrolled_code=pad_dense(code_arrays),
        empirical_mf_output=pad_dense(mf_arrays),
        unrolled_positions=pad_events(unrolled_positions_all, fill=-1, dtype=np.int64),
        unrolled_scores=pad_events(unrolled_scores_all, fill=np.nan, dtype=np.float64),
        unrolled_count=np.asarray([array.size for array in unrolled_positions_all], dtype=np.int64),
        empirical_mf_positions=pad_events(mf_positions_all, fill=-1, dtype=np.int64),
        empirical_mf_amplitudes_adc=pad_events(
            mf_amplitudes_all, fill=np.nan, dtype=np.float64
        ),
        empirical_mf_count=np.asarray([array.size for array in mf_positions_all], dtype=np.int64),
        empirical_template_l1=template_l1,
        empirical_template_l2=template_l2,
        frozen_unrolled_threshold=np.asarray(threshold),
        empirical_mf_threshold=np.asarray(mf_threshold),
        unrolled_runtime_seconds=np.asarray(unrolled_times),
        empirical_mf_runtime_seconds=np.asarray(mf_times),
    )

    durations = np.asarray([row["duration_seconds"] for row in segment_rows], dtype=np.float64)
    unrolled_counts = np.asarray([row["unrolled_events"] for row in segment_rows], dtype=np.int64)
    mf_counts = np.asarray([row["empirical_mf_events"] for row in segment_rows], dtype=np.int64)
    unrolled_rates = unrolled_counts / durations
    mf_rates = mf_counts / durations
    summary = {
        "interpretation": (
            "exploratory measured-data rate agreement only; no pulse-level ground truth and no "
            "accuracy metrics"
        ),
        "has_event_ground_truth": False,
        "analysis_segments": len(segment_rows),
        "analysis_samples_total": int(sum(row["n_samples"] for row in segment_rows)),
        "analysis_duration_seconds_total": float(durations.sum()),
        "full_sdo_unroll_empirical_kernel": {
            **aggregate_rates(unrolled_rates, unrolled_counts, durations),
            "frozen_sparse_code_threshold": threshold,
            "minimum_distance_samples": args.minimum_distance,
            "inference_seconds_median_per_segment": float(np.median(unrolled_times)),
        },
        "empirical_matched_filter_reference": {
            **aggregate_rates(mf_rates, mf_counts, durations),
            "threshold": mf_threshold,
            "inference_seconds_median_per_segment": float(np.median(mf_times)),
        },
        "agreement": {
            "total_event_count_difference_unrolled_minus_mf": int(
                unrolled_counts.sum() - mf_counts.sum()
            ),
            "mean_segment_rate_difference_per_second": float(
                np.mean(unrolled_rates - mf_rates)
            ),
            "mean_absolute_segment_rate_difference_per_second": float(
                np.mean(np.abs(unrolled_rates - mf_rates))
            ),
        },
        "template": {
            "isolated_pulses": pulse_matrix.shape[0],
            "segments_scanned": 1 + max(row["scan_rank"] for row in template_provenance),
            "initial_length_samples": args.template_length,
            "final_length_samples": template_l1.size,
            "peak_sample": int(np.argmax(template_l1)),
            "unit_sum": float(template_l1.sum()),
            "l2_energy": float(np.sum(template_l1**2)),
            "stable_descending_tie_order": True,
            "template_and_analysis_segments_overlap": True,
        },
    }
    write_json(output_dir / "real_evaluation_summary.json", summary)
    run_metadata = {
        "command": [sys.executable, *sys.argv],
        "arguments": vars(args),
        "model_json": {"path": model_path, "sha256": sha256_file(model_path)},
        "synthetic_threshold_provenance": threshold_provenance,
        "measured_data": {
            "path": data_path,
            "sha256": sha256_file(data_path),
            "index_path": index_path if index_path.is_file() else None,
            "index_sha256": sha256_file(index_path) if index_path.is_file() else None,
            "sample_interval_seconds": sample_interval,
            "is_cropped_measured_detector_data": True,
            "has_event_ground_truth": False,
        },
        "protocol": {
            "baseline": "51-sample reflect-mode median filter",
            "isolation_threshold_adc": args.threshold_multiplier * args.sigma_adc,
            "template_order": "stable descending segment length, preserving archive order for ties",
            "template_extraction": "64 samples at peak offsets -5..+58; neighbor separation >=64",
            "template_normalisation": "per-pulse peak, mean, 5%-tail truncation, then unit sum",
            "model_kernel_override": "unit-sum empirical template converted to L2 norm",
            "model_signal_scale_adc": args.signal_scale_adc,
            "model_threshold": "frozen sparse-code threshold from synthetic validation",
            "matched_filter": (
                "scipy.signal.correlate same mode / template energy; strict contiguous-region "
                "threshold; boundary-touching regions omitted"
            ),
            "statistical_caveat": (
                "top-20 reset-free segments are from one acquisition and overlap the template "
                "self-calibration pool"
            ),
        },
        "source_code": {
            "evaluate_real": {
                "path": Path(__file__).resolve(),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "numpy_inference": {
                "path": CODE_ROOT / "sdo_unroll" / "inference.py",
                "sha256": sha256_file(CODE_ROOT / "sdo_unroll" / "inference.py"),
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    write_json(output_dir / "run_metadata.json", run_metadata)
    artifacts = []
    for path in sorted(item for item in output_dir.iterdir() if item.is_file()):
        artifacts.append(
            {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    write_json(output_dir / "artifact_manifest.json", {"artifacts": artifacts})
    print(f"saved exploratory measured-data agreement artifacts to {output_dir}")
    print(
        f"unrolled={summary['full_sdo_unroll_empirical_kernel']['events_total']} events, "
        f"empirical_mf={summary['empirical_matched_filter_reference']['events_total']} events"
    )


if __name__ == "__main__":
    main()
