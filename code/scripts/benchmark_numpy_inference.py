"""Benchmark adaptive NumPy inference against the legacy forced-FFT path.

This script is read-only: it prints one JSON report and writes no artifacts.
The default paths exercise the first 500,000-sample locked continuity window.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import sdo_unroll.inference as inference_module  # noqa: E402
from sdo_unroll.inference import find_events, infer_numpy  # noqa: E402


DEFAULT_MODEL = CODE_ROOT / "results" / "training_full" / "layers4" / "seed_20260710" / "sdo_unroll_parameters.json"
DEFAULT_TRACE = CODE_ROOT.parent / "data" / "cs137" / "cs137_trace_10s.npy"
DEFAULT_EQUIVALENCE_ATOL = 1e-12
DEFAULT_EVENT_THRESHOLD = 0.26752940967083555


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-json", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--window", type=int, default=1, help="one-based 500,000-sample window")
    parser.add_argument("--window-samples", type=int, default=500_000)
    parser.add_argument("--signal-scale-adc", type=float, default=200.0)
    parser.add_argument("--event-threshold", type=float, default=DEFAULT_EVENT_THRESHOLD)
    parser.add_argument("--minimum-distance", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--equivalence-atol", type=float, default=DEFAULT_EQUIVALENCE_ATOL)
    return parser.parse_args()


@contextmanager
def forced_fft() -> Iterator[None]:
    original = inference_module.choose_conv_method
    inference_module.choose_conv_method = lambda *args, **kwargs: "fft"
    try:
        yield
    finally:
        inference_module.choose_conv_method = original


def timed_calls(signal: np.ndarray, parameters: dict[str, Any], repeats: int) -> tuple[dict[str, Any], list[float]]:
    infer_numpy(signal, parameters)
    elapsed: list[float] = []
    output: dict[str, Any] = {}
    for _ in range(repeats):
        started = time.perf_counter_ns()
        output = infer_numpy(signal, parameters)
        elapsed.append((time.perf_counter_ns() - started) * 1e-9)
    return output, elapsed


def main() -> None:
    args = parse_args()
    if args.window < 1 or args.window_samples < 1 or args.repeats < 1:
        raise ValueError("window, window-samples, and repeats must be positive")
    if args.signal_scale_adc <= 0.0 or args.equivalence_atol < 0.0:
        raise ValueError("signal scale must be positive and tolerance nonnegative")

    parameters = json.loads(args.model_json.resolve().read_text(encoding="utf-8"))
    trace = np.load(args.trace.resolve(), mmap_mode="r")
    start = (args.window - 1) * args.window_samples
    stop = start + args.window_samples
    if stop > trace.size:
        raise ValueError(f"requested [{start}, {stop}) from a {trace.size}-sample trace")
    signal = np.asarray(trace[start:stop], dtype=np.float64) / args.signal_scale_adc

    optimized, optimized_times = timed_calls(signal, parameters, args.repeats)
    with forced_fft():
        legacy_fft, legacy_times = timed_calls(signal, parameters, args.repeats)

    array_keys = ("alpha", "energy", "code", "reconstruction", "kernel")
    scalar_keys = ("lambda_delta", "kappa", "beta")
    max_absolute_delta = {
        key: float(np.max(np.abs(np.asarray(optimized[key]) - np.asarray(legacy_fft[key]))))
        for key in array_keys
    }
    max_absolute_delta.update(
        {
            key: abs(float(optimized[key]) - float(legacy_fft[key]))
            for key in scalar_keys
        }
    )
    within_tolerance = all(delta <= args.equivalence_atol for delta in max_absolute_delta.values())

    optimized_positions, optimized_heights = find_events(
        optimized["code"], args.event_threshold, minimum_distance=args.minimum_distance
    )
    legacy_positions, legacy_heights = find_events(
        legacy_fft["code"], args.event_threshold, minimum_distance=args.minimum_distance
    )
    event_positions_equal = bool(np.array_equal(optimized_positions, legacy_positions))
    event_height_max_delta = (
        float(np.max(np.abs(optimized_heights - legacy_heights)))
        if optimized_heights.size == legacy_heights.size and optimized_heights.size
        else (0.0 if optimized_heights.size == legacy_heights.size else float("inf"))
    )

    optimized_median = float(np.median(optimized_times))
    legacy_median = float(np.median(legacy_times))
    report = {
        "status": "PASS" if within_tolerance and event_positions_equal else "FAIL",
        "window": args.window,
        "samples": signal.size,
        "repeats": args.repeats,
        "equivalence_atol": args.equivalence_atol,
        "max_absolute_delta": max_absolute_delta,
        "event_positions_equal": event_positions_equal,
        "event_count": int(optimized_positions.size),
        "event_height_max_delta": event_height_max_delta,
        "optimized": {
            "times_seconds": optimized_times,
            "median_seconds": optimized_median,
            "throughput_samples_per_second": signal.size / optimized_median,
        },
        "legacy_forced_fft": {
            "times_seconds": legacy_times,
            "median_seconds": legacy_median,
            "throughput_samples_per_second": signal.size / legacy_median,
        },
        "speedup": legacy_median / optimized_median,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
