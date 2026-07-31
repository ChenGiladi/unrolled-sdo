#!/usr/bin/env python3
"""Corrective warm-up and one-thread timing audit for frozen v3 test inputs.

This script does not recompute accuracy, tune thresholds, or generate data.  It
times the already frozen classical-SDO and Unrolled-SDO implementations on a
deterministic balanced subset of the manifested v3 test inputs.  Each
method/trace pair receives one untimed warm-up followed by five measured calls,
with native numerical pools constrained to one thread.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts import evaluate as evaluation  # noqa: E402
from scripts.controlled_benchmark_v3 import _classical_inference_record  # noqa: E402
from sdo_unroll.classical_sdo import (  # noqa: E402
    ClassicalSDOConfig,
    run_classical_sdo,
    solver_seed_for_trace,
)


REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
METHODS = ("classical_sdo", "full_sdo_unroll")
SAMPLE_RATE_HZ = 1_000_000.0
SIGNAL_SCALE_ADC = 200.0
ENERGY_KEV_PER_ADC = 0.089
SOLVER_SEED_BASE = 9_680_000_000


class TimingAuditError(RuntimeError):
    """Raised before a report is accepted when a frozen invariant fails."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "confirmation_seed_9680000000",
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v2"
        / "model"
        / "unrolled_sdo_v2_parameters.json",
    )
    parser.add_argument("--traces-per-regime", type=int, default=128)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--minimum-speed-ratio", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise TimingAuditError(f"missing JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TimingAuditError(f"JSON root must be an object: {path}")
    return payload


def verify_run_manifest(run_dir: Path) -> tuple[Path, dict[str, str]]:
    manifest_path = run_dir / "artifact_manifest.json"
    payload = read_json(manifest_path)
    entries = payload.get("artifacts")
    if not isinstance(entries, list) or not entries:
        raise TimingAuditError("frozen run manifest is empty")
    hashes: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise TimingAuditError("invalid frozen run-manifest entry")
        relative = str(entry["path"])
        if relative in hashes or "\\" in relative or Path(relative).is_absolute():
            raise TimingAuditError(f"unsafe/duplicate manifest path: {relative}")
        path = run_dir / relative
        if not path.is_file() or path.stat().st_size != int(entry.get("bytes", -1)):
            raise TimingAuditError(f"manifested artifact absent or resized: {relative}")
        digest = sha256_file(path)
        if digest != str(entry.get("sha256", "")).lower():
            raise TimingAuditError(f"manifested artifact hash changed: {relative}")
        hashes[relative] = digest
    return manifest_path, hashes


def load_regime(
    run_dir: Path,
    regime: str,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, np.ndarray]]]:
    input_path = run_dir / "inputs" / f"synthetic_test_{regime}.npz"
    with np.load(input_path, allow_pickle=False) as archive:
        trace_ids = np.asarray(archive["trace_ids"])[indices]
        signals = np.asarray(archive["signal"], dtype=np.float32)[indices]
    frozen: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        path = run_dir / "raw_predictions" / f"synthetic_test_{regime}_{method}.npz"
        with np.load(path, allow_pickle=False) as archive:
            all_ids = np.asarray(archive["trace_ids"])
            if not np.array_equal(all_ids[indices], trace_ids):
                raise TimingAuditError(f"frozen prediction IDs disagree for {regime}/{method}")
            frozen[method] = {
                "code": np.asarray(archive["code"])[indices],
                "kernel": np.asarray(archive["kernel"])[indices],
                "native_lambda_delta": np.asarray(archive["native_lambda_delta"])[indices],
            }
    return trace_ids, signals, frozen


def assert_frozen_equivalence(
    record: evaluation.InferenceRecord,
    expected: dict[str, np.ndarray],
    row_index: int,
    context: str,
) -> None:
    if not np.array_equal(record.code.astype(np.float32), expected["code"][row_index]):
        raise TimingAuditError(f"code changed during corrective timing: {context}")
    if not np.array_equal(record.kernel.astype(np.float32), expected["kernel"][row_index]):
        raise TimingAuditError(f"kernel changed during corrective timing: {context}")
    expected_lambda = float(expected["native_lambda_delta"][row_index])
    if not math.isclose(record.native_lambda_delta, expected_lambda, rel_tol=2e-7, abs_tol=1e-12):
        raise TimingAuditError(f"native rate changed during corrective timing: {context}")


def unrolled_once(
    signal: np.ndarray,
    parameters: dict[str, Any],
    kernel: np.ndarray,
) -> evaluation.InferenceRecord:
    return evaluation.timed_inference(
        "full_sdo_unroll",
        signal,
        parameters,
        kernel,
        repeats=1,
        ista_iterations=80,
        ista_lambda_factor=1.0,
        ista_step_safety=0.98,
        full_sdo_score="code",
    )


def classical_once(
    signal: np.ndarray,
    trace_id: str,
    kernel: np.ndarray,
    config: ClassicalSDOConfig,
) -> evaluation.InferenceRecord:
    result = run_classical_sdo(
        signal,
        kernel,
        sample_rate_hz=SAMPLE_RATE_HZ,
        signal_scale_adc=SIGNAL_SCALE_ADC,
        energy_kev_per_adc=ENERGY_KEV_PER_ADC,
        solver_seed=solver_seed_for_trace(trace_id, SOLVER_SEED_BASE),
        config=config,
        runtime_repeats=1,
    )
    return _classical_inference_record(result)


def measured_call(call: Callable[[], evaluation.InferenceRecord]) -> tuple[evaluation.InferenceRecord, float]:
    record = call()
    runtime = float(record.runtime_seconds)
    if not math.isfinite(runtime) or runtime <= 0:
        raise TimingAuditError("nonpositive/nonfinite measured runtime")
    return record, runtime


def summarize(rows: list[dict[str, Any]], method: str, regime: str | None = None) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["method"] == method and (regime is None or row["regime"] == regime)
    ]
    medians = np.asarray([row["median_seconds"] for row in selected], dtype=np.float64)
    all_repeats = np.asarray(
        [value for row in selected for value in row["measured_seconds"]], dtype=np.float64
    )
    samples = sum(int(row["n_samples"]) for row in selected)
    return {
        "trace_count": len(selected),
        "sample_count": samples,
        "sum_trace_medians_seconds": float(np.sum(medians)),
        "throughput_samples_per_second": samples / float(np.sum(medians)),
        "trace_median_seconds_median": float(np.median(medians)),
        "trace_median_seconds_p95": float(np.quantile(medians, 0.95)),
        "all_repeat_seconds_median": float(np.median(all_repeats)),
        "all_repeat_seconds_p95": float(np.quantile(all_repeats, 0.95)),
    }


def main() -> None:
    args = parse_args()
    if args.traces_per_regime < 1 or args.stride < 1:
        raise TimingAuditError("trace count and stride must be positive")
    if args.traces_per_regime != 128 or args.stride != 4:
        raise TimingAuditError(
            "frozen corrective selection requires 128 traces per regime at stride 4"
        )
    if args.warmup_runs != 1 or args.measured_repeats != 5 or args.threads != 1:
        raise TimingAuditError("frozen corrective contract requires 1 warm-up, 5 repeats, 1 thread")
    if not math.isclose(args.minimum_speed_ratio, 20.0, rel_tol=0.0, abs_tol=0.0):
        raise TimingAuditError("frozen corrective speed gate is 20x")

    run_dir = args.run_dir.expanduser().resolve()
    model_path = args.model_json.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite timing report: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path, manifest_hashes = verify_run_manifest(run_dir)
    parameters, kernel = evaluation.load_exported_model(model_path)
    classical_config = ClassicalSDOConfig()
    classical_config.validate()

    requested_indices = np.arange(args.traces_per_regime, dtype=np.int64) * args.stride
    if int(requested_indices[-1]) >= 512:
        raise TimingAuditError("selected trace indices exceed the frozen 512-trace regime")

    source_paths = {
        "timing_script": Path(__file__).resolve(),
        "corrective_protocol": CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "CORRECTIVE_TIMING_PROTOCOL.md",
        "frozen_protocol": CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "CONTROLLED_BENCHMARK_PROTOCOL_V3.md",
        "original_analysis": run_dir
        / "analysis"
        / "controlled_benchmark_v3_analysis.json",
        "original_run_metadata": run_dir / "run_metadata.json",
        "model": model_path,
        "run_manifest": manifest_path,
        "reference_sdo": CODE_ROOT / "reference_sdo" / "sdo.py",
        "classical_adapter": CODE_ROOT / "sdo_unroll" / "classical_sdo.py",
        "unrolled_inference": CODE_ROOT / "sdo_unroll" / "inference.py",
        "shared_evaluator": CODE_ROOT / "scripts" / "evaluate.py",
        "frozen_runner": CODE_ROOT / "scripts" / "controlled_benchmark_v3.py",
        "environment_lock": CODE_ROOT / "requirements-lock.txt",
    }
    source_hashes_start = {name: sha256_file(path) for name, path in source_paths.items()}
    started_utc = utc_now()
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    pools_before = threadpool_info()

    with threadpool_limits(limits=1):
        pools_during = threadpool_info()
        if not pools_during or any(int(pool.get("num_threads", -1)) != 1 for pool in pools_during):
            raise TimingAuditError("native numerical pools were not constrained to one thread")
        for regime in REGIMES:
            trace_ids, signals, frozen = load_regime(run_dir, regime, requested_indices)
            for local_index, (trace_id_value, signal) in enumerate(zip(trace_ids, signals, strict=True)):
                trace_id = str(trace_id_value)
                calls: dict[str, Callable[[], evaluation.InferenceRecord]] = {
                    "classical_sdo": lambda s=signal, t=trace_id: classical_once(
                        s, t, kernel, classical_config
                    ),
                    "full_sdo_unroll": lambda s=signal: unrolled_once(s, parameters, kernel),
                }
                warmups: dict[str, evaluation.InferenceRecord] = {}
                for method in METHODS:
                    warmups[method] = calls[method]()
                    assert_frozen_equivalence(
                        warmups[method], frozen[method], local_index, f"{regime}/{trace_id}/{method}/warmup"
                    )

                measured: dict[str, list[float]] = {method: [] for method in METHODS}
                for repeat in range(args.measured_repeats):
                    order = METHODS if (local_index + repeat) % 2 == 0 else tuple(reversed(METHODS))
                    for method in order:
                        record, runtime = measured_call(calls[method])
                        assert_frozen_equivalence(
                            record,
                            frozen[method],
                            local_index,
                            f"{regime}/{trace_id}/{method}/repeat{repeat + 1}",
                        )
                        measured[method].append(runtime)
                for method in METHODS:
                    values = measured[method]
                    rows.append(
                        {
                            "regime": regime,
                            "trace_id": trace_id,
                            "source_trace_index": int(requested_indices[local_index]),
                            "method": method,
                            "n_samples": int(signal.size),
                            "warmup_runs": 1,
                            "measured_seconds": values,
                            "median_seconds": float(np.median(values)),
                        }
                    )

    pools_after = threadpool_info()
    aggregate = {method: summarize(rows, method) for method in METHODS}
    per_regime: dict[str, Any] = {}
    for regime in REGIMES:
        by_method = {method: summarize(rows, method, regime) for method in METHODS}
        by_method["classical_over_unrolled_ratio"] = (
            by_method["classical_sdo"]["sum_trace_medians_seconds"]
            / by_method["full_sdo_unroll"]["sum_trace_medians_seconds"]
        )
        per_regime[regime] = by_method
    ratio = (
        aggregate["classical_sdo"]["sum_trace_medians_seconds"]
        / aggregate["full_sdo_unroll"]["sum_trace_medians_seconds"]
    )
    passed = ratio >= args.minimum_speed_ratio
    source_hashes_end = {name: sha256_file(path) for name, path in source_paths.items()}
    if source_hashes_end != source_hashes_start:
        raise TimingAuditError("source/model changed during corrective timing")

    report = {
        "schema_version": "corrective_controlled_timing_v1.0",
        "status": "PASS" if passed else "FAIL",
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "elapsed_wall_seconds": time.perf_counter() - started,
        "purpose": (
            "post-confirmation timing correction only; accuracy, thresholds, and frozen v3 "
            "gate-6 verdict are not altered"
        ),
        "contract": {
            "regimes": list(REGIMES),
            "selection": "indices 0,4,...,508 within each 512-trace frozen test regime",
            "traces_per_regime": args.traces_per_regime,
            "stride": args.stride,
            "warmup_runs_per_method_trace": args.warmup_runs,
            "measured_repeats_per_method_trace": args.measured_repeats,
            "native_threads": args.threads,
            "order": "paired and alternated by trace/repeat parity",
            "timing_boundary": (
                "classical fit_hybrid core after adapter setup versus Unrolled infer_numpy core; "
                "this preserves the original method-specific core boundary and is favorable to classical SDO"
            ),
            "minimum_classical_over_unrolled_ratio": args.minimum_speed_ratio,
        },
        "gate": {
            "classical_over_unrolled_ratio": ratio,
            "minimum_ratio": args.minimum_speed_ratio,
            "pass": passed,
        },
        "aggregate": aggregate,
        "per_regime": per_regime,
        "rows": rows,
        "frozen_equivalence": {
            "warmup_and_measured_outputs_checked": len(rows) * (1 + args.measured_repeats),
            "comparison": "float32 code/kernel exact; native rate within 2e-7 relative tolerance",
            "status": "PASS",
        },
        "thread_control": {
            "mechanism": "threadpoolctl.threadpool_limits(limits=1)",
            "pools_before": pools_before,
            "pools_during": pools_during,
            "pools_after": pools_after,
        },
        "frozen_run": {
            "path": str(run_dir),
            "manifest_sha256": sha256_file(manifest_path),
            "manifested_files_verified": len(manifest_hashes),
        },
        "source_hashes": {
            name: {"path": str(source_paths[name]), "sha256": digest}
            for name, digest in source_hashes_start.items()
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "logical_cpu_count": __import__("os").cpu_count(),
        },
        "command": sys.argv,
    }
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(output_path)
    print(f"classical_over_unrolled_ratio={ratio:.6f}; status={report['status']}")


if __name__ == "__main__":
    main()
