"""Fail-closed deployment benchmark for the frozen v2 Unrolled-SDO corpus.

The benchmark invokes only Unrolled-SDO NumPy inference and the shared
``find_events`` extractor. Loading, warm-up, and the separate memory probe are
excluded from the reported timing. The requested output must be a new path.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
import tracemalloc
from typing import Any, Iterator

import numpy as np
import scipy


CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from sdo_unroll.inference import find_events, infer_numpy  # noqa: E402


DATA_ROOT = PROJECT_ROOT / "data" / "controlled_benchmark_v2"
DEFAULT_CONFIG = DATA_ROOT / "benchmark_config.json"
DEFAULT_INPUT_MANIFEST = DATA_ROOT / "frozen_inputs" / "INPUT_MANIFEST.json"
DEFAULT_INPUT_KEY = "deployment/synthetic_deployment_nominal.npz"
DEFAULT_INPUT = DATA_ROOT / "frozen_inputs" / DEFAULT_INPUT_KEY
DEFAULT_MODEL = (
    CODE_ROOT
    / "results"
    / "controlled_benchmark_v2"
    / "model"
    / "unrolled_sdo_v2_parameters.json"
)
DEFAULT_THRESHOLDS = (
    CODE_ROOT
    / "results"
    / "controlled_benchmark_v2"
    / "confirmation_seed_9380000000"
    / "selected_thresholds.json"
)
METHOD = "full_sdo_unroll"
THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class BenchmarkValidationError(RuntimeError):
    """Raised when a frozen-input or provenance check fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchmarkValidationError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkValidationError(f"cannot read valid JSON: {path}: {exc}") from exc
    require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise BenchmarkValidationError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def record_hash_check(
    checks: list[dict[str, Any]], label: str, path: Path, expected: str
) -> str:
    actual = sha256_file(path)
    matches = actual.lower() == str(expected).lower()
    checks.append(
        {
            "label": label,
            "path": str(path.resolve()),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matches": matches,
        }
    )
    require(matches, f"SHA-256 mismatch for {label}: expected {expected}, got {actual}")
    return actual


def artifact_entry(manifest: dict[str, Any], relative_path: str) -> dict[str, Any]:
    artifacts = manifest.get("artifacts")
    require(isinstance(artifacts, list), "run artifact manifest has no artifacts list")
    matches = [item for item in artifacts if item.get("path") == relative_path]
    require(len(matches) == 1, f"expected one manifest entry for {relative_path}")
    require(isinstance(matches[0], dict), f"invalid manifest entry for {relative_path}")
    return matches[0]


def validate_protocol_config(config: dict[str, Any]) -> tuple[int, int, int, int]:
    require(config.get("protocol_name") == "controlled_benchmark_v2", "wrong protocol name")
    require(config.get("protocol_status") == "frozen", "benchmark protocol is not frozen")
    deployment = config.get("deployment_timing_corpus")
    require(isinstance(deployment, dict), "deployment_timing_corpus is missing")
    require(deployment.get("status") == "frozen", "deployment corpus is not frozen")
    scope = deployment.get("timing_scope")
    require(isinstance(scope, dict), "deployment timing scope is missing")
    require(scope.get("methods") == ["unrolled_sdo_streaming"], "unexpected deployment method scope")
    require(scope.get("classical_sdo_comparison_permitted") is False, "invalid comparison permission")
    require(scope.get("headline_speedup_permitted") is False, "invalid headline permission")
    simulator = deployment.get("simulator")
    require(isinstance(simulator, dict), "deployment simulator contract is missing")
    evaluation = config.get("evaluation_contract")
    require(isinstance(evaluation, dict), "evaluation contract is missing")
    n_traces = int(deployment.get("n_traces", 0))
    n_samples = int(simulator.get("length", 0))
    repeats = int(evaluation.get("runtime_repeats", 0))
    warmups = int(evaluation.get("warmup_runs", 0))
    require(n_traces > 0 and n_samples > 0, "invalid frozen deployment dimensions")
    require(repeats == 5, "frozen default must specify five timing repeats")
    require(warmups == 1, "frozen protocol must specify one warm-up")
    return n_traces, n_samples, repeats, int(evaluation.get("cpu_threads", 1))


def validate_threshold_run(
    threshold_path: Path,
    model_sha256: str,
    checks: list[dict[str, Any]],
) -> tuple[float, int, dict[str, Any]]:
    run_dir = threshold_path.parent
    manifest_path = run_dir / "artifact_manifest.json"
    metadata_path = run_dir / "run_metadata.json"
    summary_path = run_dir / "evaluation_summary.json"
    for path in (manifest_path, metadata_path, summary_path, threshold_path):
        require(path.is_file(), f"completed threshold run artifact is missing: {path}")

    manifest = load_json(manifest_path)
    for name, path in (
        ("selected_thresholds.json", threshold_path),
        ("run_metadata.json", metadata_path),
        ("evaluation_summary.json", summary_path),
    ):
        entry = artifact_entry(manifest, name)
        record_hash_check(checks, f"threshold_run/{name}", path, str(entry.get("sha256", "")))

    thresholds = load_json(threshold_path)
    metadata = load_json(metadata_path)
    summary = load_json(summary_path)
    selection = thresholds.get(METHOD)
    require(isinstance(selection, dict), f"threshold JSON has no {METHOD} entry")
    threshold = float(selection.get("threshold", math.nan))
    require(math.isfinite(threshold) and threshold >= 0.0, "selected threshold is invalid")
    forbidden_statistics_used = selection.get(
        "test_or_cs137_statistics_used",
        selection.get("test_statistics_used"),
    )
    require(forbidden_statistics_used is False, "threshold used forbidden data")
    require(selection.get("selection_split") == "synthetic_validation", "threshold is not validation-only")

    effective = metadata.get("effective_arguments") or metadata.get("requested_arguments")
    model_record = metadata.get("model")
    policy = metadata.get("threshold_policy")
    require(isinstance(effective, dict), "threshold run effective arguments are missing")
    require(isinstance(model_record, dict), "threshold run model record is missing")
    require(isinstance(policy, dict), "threshold run policy is missing")
    if "test_or_cs137_statistics_used" in selection:
        require(effective.get("validation_only") is True, "threshold run was not validation-only")
    else:
        require(policy.get("selection_split") == "validation", "threshold policy was not validation-only")
        require(policy.get("test_tuning") is False, "threshold policy used test tuning")
        require(metadata.get("test_generated") is True, "controlled confirmation run is incomplete")
    if "full_sdo_score" in effective:
        require(effective.get("full_sdo_score") == "code", "threshold run did not use sparse code")
    require(
        str(model_record.get("sha256", "")).lower() == model_sha256.lower(),
        "threshold/model hash mismatch",
    )
    selected = policy.get("selected")
    require(isinstance(selected, dict), "threshold run selected policy is missing")
    require(float(selected.get(METHOD, math.nan)) == threshold, "metadata threshold differs")
    summary_thresholds = summary.get("selected_thresholds")
    require(isinstance(summary_thresholds, dict), "threshold summary is incomplete")
    require(float(summary_thresholds.get(METHOD, math.nan)) == threshold, "summary threshold differs")
    rows = summary.get("rows")
    require(isinstance(rows, list) and rows, "completed threshold summary has no result rows")
    minimum_distance = int(effective.get("minimum_distance", 0))
    require(minimum_distance >= 1, "invalid common event-extraction distance")
    provenance = {
        "threshold_json": str(threshold_path.resolve()),
        "threshold_json_sha256": sha256_file(threshold_path),
        "run_directory": str(run_dir.resolve()),
        "selection_split": selection["selection_split"],
        "selection_regimes": selection.get("selection_regimes"),
        "forbidden_test_or_cs137_statistics_used": forbidden_statistics_used,
        "criterion": selection.get("criterion"),
    }
    return threshold, minimum_distance, provenance


def load_and_validate_inputs(
    input_path: Path,
    entry: dict[str, Any],
    expected_n_traces: int,
    expected_n_samples: int,
    checks: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float]:
    record_hash_check(checks, "deployment_npz", input_path, str(entry.get("sha256", "")))
    expected_arrays = entry.get("arrays")
    require(isinstance(expected_arrays, dict), "input manifest has no array records")
    started = time.perf_counter_ns()
    try:
        with np.load(input_path, allow_pickle=False) as archive:
            require(set(archive.files) == set(expected_arrays), "NPZ array names differ from manifest")
            signal: np.ndarray | None = None
            trace_ids: np.ndarray | None = None
            for name in sorted(expected_arrays):
                array = archive[name]
                expected = expected_arrays[name]
                require(isinstance(expected, dict), f"invalid array manifest for {name}")
                actual_hash = sha256_array(array)
                matches = actual_hash.lower() == str(expected.get("sha256", "")).lower()
                checks.append(
                    {
                        "label": f"deployment_npz/{name}",
                        "expected_sha256": expected.get("sha256"),
                        "actual_sha256": actual_hash,
                        "matches": matches,
                    }
                )
                require(matches, f"array SHA-256 mismatch: {name}")
                require(list(array.shape) == expected.get("shape"), f"array shape mismatch: {name}")
                require(str(array.dtype) == expected.get("dtype"), f"array dtype mismatch: {name}")
                if name == "signal":
                    signal = array
                elif name == "trace_ids":
                    trace_ids = array
    except (OSError, ValueError) as exc:
        raise BenchmarkValidationError(f"cannot load deployment NPZ: {exc}") from exc
    load_seconds = (time.perf_counter_ns() - started) * 1e-9
    require(signal is not None and trace_ids is not None, "signal or trace_ids is missing")
    require(signal.shape == (expected_n_traces, expected_n_samples), "frozen signal shape differs")
    require(trace_ids.shape == (expected_n_traces,), "frozen trace-id shape differs")
    require(np.issubdtype(signal.dtype, np.floating), "signal array is not floating point")
    require(np.all(np.isfinite(signal)), "signal contains non-finite values")
    require(len(set(map(str, trace_ids.tolist()))) == expected_n_traces, "trace IDs are not unique")
    return signal, trace_ids, load_seconds


def process_memory_snapshot() -> dict[str, Any]:
    try:
        import psutil  # type: ignore[import-not-found]

        process = psutil.Process(os.getpid())
        memory = process.memory_info()
        return {
            "available": True,
            "source": "psutil.Process.memory_info",
            "rss_bytes": int(memory.rss),
            "process_lifetime_peak_working_set_bytes": (
                int(memory.peak_wset) if hasattr(memory, "peak_wset") else None
            ),
            "os_thread_count": int(process.num_threads()),
        }
    except (ImportError, OSError):
        return {
            "available": False,
            "source": "unavailable",
            "rss_bytes": None,
            "process_lifetime_peak_working_set_bytes": None,
            "os_thread_count": None,
        }


def environment_snapshot() -> dict[str, Any]:
    pools: list[dict[str, Any]] | None = None
    try:
        from threadpoolctl import threadpool_info  # type: ignore[import-not-found]

        pools = threadpool_info()
    except ImportError:
        pass
    memory = process_memory_snapshot()
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "process_id": os.getpid(),
        "python_thread_count": threading.active_count(),
        "os_thread_count": memory["os_thread_count"],
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENVIRONMENT_VARIABLES},
        "native_thread_pools": pools,
        "timer": "time.perf_counter_ns",
    }


@contextmanager
def limited_native_threads(requested: int) -> Iterator[dict[str, Any]]:
    try:
        from threadpoolctl import threadpool_info, threadpool_limits  # type: ignore[import-not-found]
    except ImportError:
        yield {
            "requested_threads": requested,
            "mechanism": "unavailable; thread environment recorded only",
            "native_thread_pools_during_benchmark": None,
        }
        return
    with threadpool_limits(limits=requested):
        yield {
            "requested_threads": requested,
            "mechanism": "threadpoolctl.threadpool_limits",
            "native_thread_pools_during_benchmark": threadpool_info(),
        }


def validate_inference_output(output: dict[str, Any], n_samples: int) -> np.ndarray:
    require(isinstance(output, dict) and "code" in output, "inference returned no sparse code")
    code = np.asarray(output["code"], dtype=np.float64).reshape(-1)
    require(code.shape == (n_samples,), "inference returned the wrong code length")
    require(np.all(np.isfinite(code)), "inference returned non-finite values")
    require(float(np.min(code)) >= -1e-12, "inference violated nonnegativity")
    return code


def benchmark_trace(
    signal: np.ndarray,
    trace_id: str,
    trace_index: int,
    parameters: dict[str, Any],
    threshold: float,
    minimum_distance: int,
    repeats: int,
) -> dict[str, Any]:
    warm_output = infer_numpy(signal, parameters)
    warm_code = validate_inference_output(warm_output, signal.size)
    warm_positions, _ = find_events(
        warm_code, threshold, minimum_distance=minimum_distance
    )
    warm_event_count = int(warm_positions.size)
    del warm_output, warm_code, warm_positions

    measurements: list[dict[str, Any]] = []
    for repeat in range(1, repeats + 1):
        combined_start = time.perf_counter_ns()
        output = infer_numpy(signal, parameters)
        inference_stop = time.perf_counter_ns()
        extraction_start = time.perf_counter_ns()
        positions, _ = find_events(
            output["code"], threshold, minimum_distance=minimum_distance
        )
        extraction_stop = time.perf_counter_ns()
        inference_seconds = (inference_stop - combined_start) * 1e-9
        extraction_seconds = (extraction_stop - extraction_start) * 1e-9
        combined_seconds = (extraction_stop - combined_start) * 1e-9
        require(inference_seconds > 0.0 and extraction_seconds > 0.0, "nonpositive timing")
        validate_inference_output(output, signal.size)
        require(int(positions.size) == warm_event_count, "event count changed across repeats")
        measurements.append(
            {
                "repeat": repeat,
                "inference_seconds": inference_seconds,
                "event_extraction_seconds": extraction_seconds,
                "combined_seconds": combined_seconds,
                "event_count": int(positions.size),
            }
        )
        del output, positions

    gc.collect()
    before_memory = process_memory_snapshot()
    require(not tracemalloc.is_tracing(), "tracemalloc was already active")
    tracemalloc.start()
    memory_output = infer_numpy(signal, parameters)
    memory_positions, _ = find_events(
        memory_output["code"], threshold, minimum_distance=minimum_distance
    )
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    after_memory = process_memory_snapshot()
    validate_inference_output(memory_output, signal.size)
    require(int(memory_positions.size) == warm_event_count, "memory probe changed event count")
    del memory_output, memory_positions

    inference_times = np.asarray([row["inference_seconds"] for row in measurements])
    extraction_times = np.asarray([row["event_extraction_seconds"] for row in measurements])
    combined_times = np.asarray([row["combined_seconds"] for row in measurements])

    def stage(values: np.ndarray) -> dict[str, float]:
        median = float(np.median(values))
        return {
            "median_latency_seconds": median,
            "minimum_latency_seconds": float(np.min(values)),
            "maximum_latency_seconds": float(np.max(values)),
            "throughput_samples_per_second_from_median": signal.size / median,
        }

    return {
        "trace_index": trace_index,
        "trace_id": trace_id,
        "n_samples": int(signal.size),
        "warmup_runs": 1,
        "warmup_event_count": warm_event_count,
        "measurements": measurements,
        "summary": {
            "inference": stage(inference_times),
            "event_extraction": stage(extraction_times),
            "combined": stage(combined_times),
            "event_count": warm_event_count,
        },
        "memory_probe": {
            "included_in_timing": False,
            "scope": "one additional inference plus find_events call",
            "tracemalloc_interpretation": "peak Python-traced allocation; not total process memory",
            "peak_python_traced_bytes": int(peak_traced),
            "process_memory_before": before_memory,
            "process_memory_after": after_memory,
        },
    }


def aggregate_trace_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_samples = sum(int(row["n_samples"]) for row in rows)

    def aggregate_stage(name: str) -> dict[str, Any]:
        medians = np.asarray(
            [row["summary"][name]["median_latency_seconds"] for row in rows],
            dtype=np.float64,
        )
        throughputs = np.asarray(
            [row["summary"][name]["throughput_samples_per_second_from_median"] for row in rows],
            dtype=np.float64,
        )
        all_repeats = np.asarray(
            [
                measurement[f"{name}_seconds"]
                for row in rows
                for measurement in row["measurements"]
            ],
            dtype=np.float64,
        )
        slowest_index = int(np.argmax(medians))
        slowest = rows[slowest_index]
        return {
            "aggregate_throughput_samples_per_second": total_samples / float(np.sum(medians)),
            "median_trace_latency_seconds": float(np.median(medians)),
            "median_trace_throughput_samples_per_second": float(np.median(throughputs)),
            "all_repeat_median_latency_seconds": float(np.median(all_repeats)),
            "all_repeat_p95_latency_seconds": float(np.quantile(all_repeats, 0.95)),
            "slowest_trace": {
                "trace_index": slowest["trace_index"],
                "trace_id": slowest["trace_id"],
                "latency_seconds": float(medians[slowest_index]),
                "throughput_samples_per_second": float(throughputs[slowest_index]),
            },
        }

    peaks = np.asarray(
        [row["memory_probe"]["peak_python_traced_bytes"] for row in rows], dtype=np.int64
    )
    peak_index = int(np.argmax(peaks))
    event_counts = np.asarray([row["summary"]["event_count"] for row in rows], dtype=np.int64)
    return {
        "trace_count": len(rows),
        "total_samples": total_samples,
        "event_counts": {
            "total": int(np.sum(event_counts)),
            "median_per_trace": float(np.median(event_counts)),
            "minimum_per_trace": int(np.min(event_counts)),
            "maximum_per_trace": int(np.max(event_counts)),
        },
        "inference": aggregate_stage("inference"),
        "event_extraction": aggregate_stage("event_extraction"),
        "combined": aggregate_stage("combined"),
        "memory": {
            "metric": "peak Python-traced allocation from separate untimed tracemalloc probe",
            "median_peak_python_traced_bytes": float(np.median(peaks)),
            "maximum_peak_python_traced_bytes": int(np.max(peaks)),
            "maximum_trace": {
                "trace_index": rows[peak_index]["trace_index"],
                "trace_id": rows[peak_index]["trace_id"],
            },
        },
    }


def run_benchmark(args: argparse.Namespace, checks: list[dict[str, Any]]) -> dict[str, Any]:
    config_path = args.config.resolve()
    manifest_path = args.input_manifest.resolve()
    input_path = args.input_npz.resolve()
    model_path = args.model_json.resolve()
    threshold_path = args.threshold_json.resolve()
    for path in (config_path, manifest_path, input_path, model_path, threshold_path):
        require(path.is_file(), f"required input is missing: {path}")

    config = load_json(config_path)
    expected_n_traces, expected_n_samples, configured_repeats, requested_threads = (
        validate_protocol_config(config)
    )
    require(args.repeats >= 1, "repeats must be positive")
    manifest = load_json(manifest_path)
    require(
        manifest.get("config_path") == config_path.name,
        "input manifest is not bound to the supplied benchmark-config filename",
    )
    record_hash_check(checks, "benchmark_config", config_path, str(manifest.get("config_sha256", "")))

    files = manifest.get("files")
    require(isinstance(files, list), "input manifest has no files list")
    input_entries = [item for item in files if item.get("path") == args.input_key]
    require(len(input_entries) == 1, f"expected one input-manifest entry for {args.input_key}")
    input_entry = input_entries[0]
    require(isinstance(input_entry, dict), "invalid deployment manifest entry")
    expected_input_path = (manifest_path.parent / args.input_key).resolve()
    require(input_path == expected_input_path, "input NPZ path does not match its manifest entry")

    freeze = config.get("freeze")
    require(isinstance(freeze, dict), "benchmark freeze record is missing")
    expected_model_sha = str(freeze.get("model_sha256", ""))
    actual_model_sha = record_hash_check(checks, "model_json", model_path, expected_model_sha)
    parameters = load_json(model_path)
    threshold, minimum_distance, threshold_provenance = validate_threshold_run(
        threshold_path, actual_model_sha, checks
    )
    signals, trace_ids, load_seconds = load_and_validate_inputs(
        input_path,
        input_entry,
        expected_n_traces,
        expected_n_samples,
        checks,
    )

    rows: list[dict[str, Any]] = []
    with limited_native_threads(requested_threads) as thread_control:
        for index in range(expected_n_traces):
            rows.append(
                benchmark_trace(
                    signals[index],
                    str(trace_ids[index]),
                    index,
                    parameters,
                    threshold,
                    minimum_distance,
                    args.repeats,
                )
            )

    require(all(check.get("matches") is True for check in checks), "not all hash checks passed")
    return {
        "method": "unrolled_sdo_numpy",
        "hash_binding": {
            "input": "deployment NPZ -> INPUT_MANIFEST entry; INPUT_MANIFEST -> benchmark_config SHA-256",
            "model": "model JSON -> benchmark_config.freeze.model_sha256",
        },
        "input_loading_seconds_excluded_from_timing": load_seconds,
        "threshold": threshold,
        "minimum_event_distance_samples": minimum_distance,
        "threshold_provenance": threshold_provenance,
        "timing_contract": {
            "warmup_runs_per_trace": 1,
            "measured_repeats_per_trace": args.repeats,
            "frozen_default_repeats": configured_repeats,
            "uses_frozen_default_repeats": args.repeats == configured_repeats,
            "inference": "infer_numpy only; includes its input dtype conversion",
            "event_extraction": "common find_events only",
            "combined": "single outer interval around infer_numpy followed by find_events",
            "excluded": ["file loading", "warm-up", "memory probe", "JSON serialization"],
        },
        "thread_control": thread_control,
        "per_trace": rows,
        "aggregate": aggregate_trace_results(rows),
    }


def write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise BenchmarkValidationError(f"output already exists; choose a new path: {path}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--input-key", default=DEFAULT_INPUT_KEY)
    parser.add_argument("--input-npz", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model-json", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold-json", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True, help="new JSON path; never overwritten")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        print(f"refusing to overwrite existing output: {output}", file=sys.stderr)
        return 2
    started = utc_now()
    checks: list[dict[str, Any]] = []
    base: dict[str, Any] = {
        "schema_version": "deployment_benchmark_v2.0",
        "started_utc": started,
        "output_path": str(output),
        "environment": environment_snapshot(),
    }
    try:
        benchmark = run_benchmark(args, checks)
        report = {
            **base,
            "status": "PASS",
            "completed_utc": utc_now(),
            "hash_checks": checks,
            "benchmark": benchmark,
        }
        exit_code = 0
    except Exception as exc:
        report = {
            **base,
            "status": "FAIL",
            "completed_utc": utc_now(),
            "hash_checks": checks,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
        exit_code = 1
    try:
        write_json_exclusive(output, report)
    except BenchmarkValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(output)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
