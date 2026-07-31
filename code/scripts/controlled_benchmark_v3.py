#!/usr/bin/env python3
"""Controlled classical-SDO versus Unrolled-SDO benchmark, revision 3.

Both arms receive the same in-memory ``TraceRecord`` objects.  Method-specific
event thresholds are selected on nominal validation traces only with a
predeclared stability rule and frozen before an optional test split is
generated.  The script deliberately keeps the slow historical solver out of
the ordinary reproduction workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts import evaluate as evaluation  # noqa: E402
from sdo_unroll.classical_sdo import (  # noqa: E402
    ClassicalSDOConfig,
    ClassicalSDOResult,
    reference_source_path,
    run_classical_sdo,
    solver_seed_for_trace,
)
from sdo_unroll.inference import find_events  # noqa: E402


METHODS = ("classical_sdo", "full_sdo_unroll")
THRESHOLD_F1_SLACK = 0.02
THRESHOLD_MINIMUM_PRECISION = 0.80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9_680_000_000)
    parser.add_argument("--validation-per-regime", type=int, default=16)
    parser.add_argument("--test-per-regime", type=int, default=64)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--sample-rate-hz", type=float, default=1_000_000.0)
    parser.add_argument("--signal-scale-adc", type=float, default=None)
    parser.add_argument("--energy-kev-per-adc", type=float, default=None)
    parser.add_argument("--threshold-grid-size", type=int, default=96)
    parser.add_argument("--minimum-distance", type=int, default=1)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--runtime-repeats", type=int, default=1)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="freeze thresholds and report validation without generating any test input",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="cap each split/regime at one short trace while retaining the fixed 300+5x10 solver",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_output_directory(path: Path) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def effective_settings(args: argparse.Namespace, kernel_length: int) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "validation_per_regime": int(args.validation_per_regime),
        "test_per_regime": int(args.test_per_regime),
        "length": int(args.length),
        "threshold_grid_size": int(args.threshold_grid_size),
        "runtime_repeats": int(args.runtime_repeats),
        "smoke": bool(args.smoke),
    }
    if args.smoke:
        settings["validation_per_regime"] = 1
        settings["test_per_regime"] = 1
        # Preserve room for the nominal generator's two events separated by one
        # full kernel; shorter traces can cap positions without capping the
        # associated energy metadata in the historical generator contract.
        settings["length"] = max(2 * kernel_length + 9, min(settings["length"], 256))
        settings["threshold_grid_size"] = min(settings["threshold_grid_size"], 16)
        settings["runtime_repeats"] = 1
    for key in ("validation_per_regime", "test_per_regime", "threshold_grid_size"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if settings["runtime_repeats"] < 1:
        raise ValueError("runtime_repeats must be positive")
    if settings["length"] < kernel_length + 8:
        raise ValueError("trace length must exceed the exported kernel length by at least 8")
    return settings


def select_stable_threshold_from_rows(
    rows: Sequence[dict[str, Any]],
    *,
    f1_slack: float = THRESHOLD_F1_SLACK,
    minimum_precision: float = THRESHOLD_MINIMUM_PRECISION,
) -> tuple[float, dict[str, Any]]:
    """Select the least conservative near-optimal validation threshold.

    The rule is intentionally one-sided: retain every validation candidate
    within ``f1_slack`` of the maximum micro-F1, prefer the subset satisfying
    the precision floor, and choose its lowest threshold.  If no near-optimal
    candidate reaches the precision floor, choose the lowest threshold in the
    near-optimal set.  Test statistics never enter the selection.
    """

    if not rows:
        raise ValueError("threshold search produced no candidates")
    if not np.isfinite(f1_slack) or f1_slack < 0:
        raise ValueError("f1_slack must be finite and nonnegative")
    if not np.isfinite(minimum_precision) or not 0 <= minimum_precision <= 1:
        raise ValueError("minimum_precision must lie in [0, 1]")

    for row in rows:
        for key in ("threshold", "f1", "precision"):
            if key not in row or not np.isfinite(float(row[key])):
                raise ValueError(f"invalid threshold-search row field: {key}")

    maximum_f1 = max(float(row["f1"]) for row in rows)
    cutoff = maximum_f1 - float(f1_slack)
    near_optimal = [row for row in rows if float(row["f1"]) >= cutoff - 1e-15]
    precision_qualified = [
        row for row in near_optimal if float(row["precision"]) >= minimum_precision - 1e-15
    ]
    pool = precision_qualified if precision_qualified else near_optimal
    selected = min(
        pool,
        key=lambda row: (
            float(row["threshold"]),
            -float(row.get("recall", 0.0)),
            int(row.get("candidate_index", 0)),
        ),
    )

    for row in rows:
        row["maximum_validation_f1"] = maximum_f1
        row["f1_slack"] = float(f1_slack)
        row["minimum_precision"] = float(minimum_precision)
        row["within_f1_slack"] = int(float(row["f1"]) >= cutoff - 1e-15)
        row["meets_precision_floor"] = int(
            float(row["precision"]) >= minimum_precision - 1e-15
        )
        row["selected"] = int(row is selected)

    details = {
        "maximum_validation_f1": maximum_f1,
        "selected_validation_f1": float(selected["f1"]),
        "selected_validation_precision": float(selected["precision"]),
        "selected_validation_recall": float(selected.get("recall", np.nan)),
        "f1_slack": float(f1_slack),
        "minimum_precision": float(minimum_precision),
        "precision_floor_fallback_used": not bool(precision_qualified),
        "eligible_candidate_count": len(pool),
    }
    return float(selected["threshold"]), details


def tune_stable_threshold(
    method: str,
    records: Sequence[evaluation.TraceRecord],
    outputs: Sequence[evaluation.InferenceRecord],
    *,
    tolerance: int,
    minimum_distance: int,
    grid_size: int,
) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    """Run the shared validation sweep and apply the frozen revision-3 rule."""

    _, rows = evaluation.tune_threshold(
        method,
        records,
        outputs,
        tolerance=tolerance,
        minimum_distance=minimum_distance,
        grid_size=grid_size,
        selection_regimes=("nominal",),
    )
    threshold, details = select_stable_threshold_from_rows(rows)
    return threshold, rows, details


def maybe_generate_test_split(
    *,
    validation_only: bool,
    generator: Callable[..., tuple[dict[str, list[evaluation.TraceRecord]], dict[str, int]]],
    n_per_regime: int,
    regimes: dict[str, Any],
    seed: int,
    sample_rate_hz: float,
) -> tuple[dict[str, list[evaluation.TraceRecord]] | None, dict[str, int]]:
    """Generate test data only after the caller has frozen all thresholds."""

    if validation_only:
        return None, {}
    return generator(
        "test",
        n_per_regime,
        regimes,
        seed=seed,
        sample_rate_hz=sample_rate_hz,
    )


def _classical_inference_record(result: ClassicalSDOResult) -> evaluation.InferenceRecord:
    payload = result.inference_payload()
    return evaluation.InferenceRecord(
        score=np.asarray(payload["score"], dtype=np.float64),
        code=np.asarray(payload["code"], dtype=np.float64),
        reconstruction=np.asarray(payload["reconstruction"], dtype=np.float64),
        kernel=np.asarray(payload["kernel"], dtype=np.float64),
        runtime_seconds=float(result.runtime_seconds),
        native_lambda_delta=float(result.native_lambda_delta),
        extras={
            "lambda": float(result.reference_lambda_per_second),
            "noise_sigma": float(result.raw_adc_sigma),
            "kappa": float(payload["kappa"]),
            "beta": float(payload["beta"]),
            "solver_seed": float(result.solver_seed),
        },
    )


def infer_records(
    method: str,
    records: Sequence[evaluation.TraceRecord],
    *,
    parameters: dict[str, Any],
    kernel: np.ndarray,
    classical_config: ClassicalSDOConfig,
    solver_seed_base: int,
    runtime_repeats: int,
) -> tuple[list[evaluation.InferenceRecord], list[ClassicalSDOResult] | None]:
    outputs: list[evaluation.InferenceRecord] = []
    classical_details: list[ClassicalSDOResult] | None = [] if method == "classical_sdo" else None
    for record in records:
        if method == "classical_sdo":
            result = run_classical_sdo(
                record.signal,
                kernel,
                sample_rate_hz=record.sample_rate_hz,
                signal_scale_adc=record.signal_scale_adc,
                energy_kev_per_adc=record.energy_kev_per_adc,
                solver_seed=solver_seed_for_trace(record.trace_id, solver_seed_base),
                config=classical_config,
                runtime_repeats=runtime_repeats,
            )
            outputs.append(_classical_inference_record(result))
            assert classical_details is not None
            classical_details.append(result)
        elif method == "full_sdo_unroll":
            outputs.append(
                evaluation.timed_inference(
                    method,
                    record.signal,
                    parameters,
                    kernel,
                    repeats=runtime_repeats,
                    ista_iterations=80,
                    ista_lambda_factor=1.0,
                    ista_step_safety=0.98,
                    full_sdo_score="code",
                )
            )
        else:
            raise ValueError(f"unknown controlled method: {method}")
    return outputs, classical_details


def time_event_extraction(
    method: str,
    records: Sequence[evaluation.TraceRecord],
    outputs: Sequence[evaluation.InferenceRecord],
    *,
    threshold: float,
    minimum_distance: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record, output in zip(records, outputs, strict=True):
        started = time.perf_counter_ns()
        positions, _ = find_events(
            output.score, threshold, minimum_distance=minimum_distance
        )
        elapsed = (time.perf_counter_ns() - started) * 1e-9
        rows.append(
            {
                "dataset": record.dataset,
                "split": record.split,
                "regime": record.regime,
                "trace_id": record.trace_id,
                "method": method,
                "threshold": threshold,
                "predicted_events": int(positions.size),
                "event_extraction_seconds": elapsed,
            }
        )
    return rows


def save_classical_state(
    path: Path,
    records: Sequence[evaluation.TraceRecord],
    details: Sequence[ClassicalSDOResult],
) -> None:
    if len(records) != len(details) or not details:
        raise ValueError("classical detail count does not match trace count")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        trace_ids=np.asarray([record.trace_id for record in records]),
        solver_seeds=np.asarray([item.solver_seed for item in details], dtype=np.uint32),
        raw_adc_sigma=np.asarray([item.raw_adc_sigma for item in details], dtype=np.float64),
        reference_lambda_per_second=np.asarray(
            [item.reference_lambda_per_second for item in details], dtype=np.float64
        ),
        dictionary_coefficients_raw_adc=np.stack(
            [item.dictionary_coefficients_raw_adc for item in details]
        ).astype(np.float32),
        area_amplitudes_raw_adc=np.stack(
            [item.area_amplitudes_raw_adc for item in details]
        ).astype(np.float32),
        theta=np.stack([item.theta for item in details]).astype(np.float32),
    )


def _add_extraction_summary(
    row: dict[str, Any], extraction_rows: Sequence[dict[str, Any]]
) -> None:
    elapsed = np.asarray(
        [item["event_extraction_seconds"] for item in extraction_rows], dtype=np.float64
    )
    row["event_extraction_seconds_total"] = float(elapsed.sum())
    row["event_extraction_milliseconds_mean"] = float(1e3 * elapsed.mean())
    row["event_extraction_milliseconds_median"] = float(1e3 * np.median(elapsed))


def main() -> None:
    args = parse_args()
    requested_arguments = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    if args.sample_rate_hz <= 0 or args.minimum_distance < 1 or args.tolerance < 0:
        raise ValueError("invalid sampling or event-matching setting")
    output = prepare_output_directory(args.output_dir)
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    model_path = args.model_json.expanduser().resolve()
    parameters, kernel = evaluation.load_exported_model(model_path)
    nominal_training_config, training_metadata_path = evaluation.load_adjacent_training_config(
        model_path
    )
    signal_scale_adc = float(
        args.signal_scale_adc
        if args.signal_scale_adc is not None
        else (nominal_training_config or {}).get("signal_scale_adc", 200.0)
    )
    energy_kev_per_adc = float(
        args.energy_kev_per_adc
        if args.energy_kev_per_adc is not None
        else (nominal_training_config or {}).get("energy_keV_per_adc", 0.089)
    )
    settings = effective_settings(args, kernel.size)
    regimes = evaluation.regime_definitions(
        length=int(settings["length"]),
        kernel_length=int(kernel.size),
        signal_scale_adc=signal_scale_adc,
        energy_kev_per_adc=energy_kev_per_adc,
        nominal_training_config=nominal_training_config,
    )
    nominal = regimes["nominal"]
    classical_config = ClassicalSDOConfig(
        init_kappa=float(nominal.kappa_mean),
        init_beta=float(nominal.beta_mean),
    )
    classical_config.validate()

    source_paths = {
        "runner": Path(__file__).resolve(),
        "classical_adapter": CODE_ROOT / "sdo_unroll" / "classical_sdo.py",
        "reference_sdo": reference_source_path(),
        "evaluate": CODE_ROOT / "scripts" / "evaluate.py",
        "data_generator": CODE_ROOT / "sdo_unroll" / "data.py",
        "numpy_inference": CODE_ROOT / "sdo_unroll" / "inference.py",
        "model_definition": CODE_ROOT / "sdo_unroll" / "model.py",
        "metrics": CODE_ROOT / "sdo_unroll" / "metrics.py",
        "baselines": CODE_ROOT / "sdo_unroll" / "baselines.py",
    }
    source_hashes = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in source_paths.items()
    }
    model_hash = sha256_file(model_path)
    started = time.perf_counter()

    print("generating shared synthetic validation TraceRecords", flush=True)
    validation_groups, validation_seeds = evaluation.generate_synthetic_split(
        "validation",
        int(settings["validation_per_regime"]),
        regimes,
        seed=args.seed,
        sample_rate_hz=args.sample_rate_hz,
    )
    evaluation.save_synthetic_inputs(output, validation_groups)

    outputs: dict[str, dict[str, dict[str, list[evaluation.InferenceRecord]]]] = {
        "validation": {method: {} for method in METHODS}
    }
    classical_details: dict[str, dict[str, list[ClassicalSDOResult]]] = {
        "validation": {}
    }
    thresholds: dict[str, float] = {}
    threshold_details: dict[str, dict[str, Any]] = {}
    threshold_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for regime, records in validation_groups.items():
            print(f"validation inference {method}/{regime}", flush=True)
            method_outputs, details = infer_records(
                method,
                records,
                parameters=parameters,
                kernel=kernel,
                classical_config=classical_config,
                solver_seed_base=args.seed,
                runtime_repeats=int(settings["runtime_repeats"]),
            )
            outputs["validation"][method][regime] = method_outputs
            if details is not None:
                classical_details["validation"][regime] = details
        # The only calibration records are nominal validation records.
        threshold, rows, details = tune_stable_threshold(
            method,
            validation_groups["nominal"],
            outputs["validation"][method]["nominal"],
            tolerance=args.tolerance,
            minimum_distance=args.minimum_distance,
            grid_size=int(settings["threshold_grid_size"]),
        )
        thresholds[method] = threshold
        threshold_details[method] = details
        threshold_rows.extend(rows)
        print(
            f"froze stable nominal-validation threshold {method}={threshold:.8g}",
            flush=True,
        )

    evaluation.write_csv(output / "threshold_search.csv", threshold_rows)
    evaluation.write_json(
        output / "selected_thresholds.json",
        {
            method: {
                "threshold": threshold,
                "selection_split": "synthetic_validation",
                "selection_regimes": ["nominal"],
                "criterion": (
                    "lowest threshold within 0.02 absolute of maximum pooled nominal-"
                    "validation micro-F1 and with precision >= 0.80; if no near-optimal "
                    "candidate reaches 0.80 precision, use the lowest threshold within "
                    "0.02 of maximum micro-F1"
                ),
                "selection_details": threshold_details[method],
                "test_statistics_used": False,
            }
            for method, threshold in thresholds.items()
        },
    )

    # This call occurs only after both method thresholds have been frozen.
    test_groups, test_seeds = maybe_generate_test_split(
        validation_only=args.validation_only,
        generator=evaluation.generate_synthetic_split,
        n_per_regime=int(settings["test_per_regime"]),
        regimes=regimes,
        seed=args.seed,
        sample_rate_hz=args.sample_rate_hz,
    )
    split_groups: dict[str, dict[str, list[evaluation.TraceRecord]]] = {
        "validation": validation_groups
    }
    if test_groups is None:
        print("validation-only: no test TraceRecord or test input was generated", flush=True)
    else:
        print("thresholds frozen; generated shared synthetic test TraceRecords", flush=True)
        evaluation.save_synthetic_inputs(output, test_groups)
        split_groups["test"] = test_groups
        outputs["test"] = {method: {} for method in METHODS}
        classical_details["test"] = {}
        for method in METHODS:
            for regime, records in test_groups.items():
                print(f"test inference {method}/{regime}", flush=True)
                method_outputs, details = infer_records(
                    method,
                    records,
                    parameters=parameters,
                    kernel=kernel,
                    classical_config=classical_config,
                    solver_seed_base=args.seed,
                    runtime_repeats=int(settings["runtime_repeats"]),
                )
                outputs["test"][method][regime] = method_outputs
                if details is not None:
                    classical_details["test"][regime] = details

    summary_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    extraction_rows: list[dict[str, Any]] = []
    for split, groups in split_groups.items():
        for method in METHODS:
            all_processed: list[evaluation.ProcessedPrediction] = []
            all_extraction: list[dict[str, Any]] = []
            for regime, records in groups.items():
                method_outputs = outputs[split][method][regime]
                timed_extraction = time_event_extraction(
                    method,
                    records,
                    method_outputs,
                    threshold=thresholds[method],
                    minimum_distance=args.minimum_distance,
                )
                extraction_rows.extend(timed_extraction)
                all_extraction.extend(timed_extraction)
                processed = evaluation.process_group(
                    method,
                    records,
                    method_outputs,
                    thresholds[method],
                    tolerance=args.tolerance,
                    minimum_distance=args.minimum_distance,
                    truth_rows=truth_rows,
                    prediction_rows=prediction_rows,
                    trace_rows=trace_rows,
                )
                all_processed.extend(processed)
                aggregate = evaluation.aggregate_predictions(
                    processed,
                    dataset="synthetic",
                    split=split,
                    regime=regime,
                    method=method,
                    threshold=thresholds[method],
                    tolerance=args.tolerance,
                    minimum_distance=args.minimum_distance,
                )
                _add_extraction_summary(aggregate, timed_extraction)
                summary_rows.append(aggregate)
                evaluation.save_raw_predictions(
                    output / "raw_predictions" / f"synthetic_{split}_{regime}_{method}.npz",
                    processed,
                    method=method,
                    threshold=thresholds[method],
                )
                if method == "classical_sdo":
                    save_classical_state(
                        output / "classical_state" / f"synthetic_{split}_{regime}.npz",
                        records,
                        classical_details[split][regime],
                    )
            overall = evaluation.aggregate_predictions(
                all_processed,
                dataset="synthetic",
                split=split,
                regime="overall",
                method=method,
                threshold=thresholds[method],
                tolerance=args.tolerance,
                minimum_distance=args.minimum_distance,
            )
            _add_extraction_summary(overall, all_extraction)
            summary_rows.append(overall)

    extraction_lookup = {
        (row["trace_id"], row["method"]): row["event_extraction_seconds"]
        for row in extraction_rows
    }
    for row in trace_rows:
        row["event_extraction_seconds"] = extraction_lookup[(row["trace_id"], row["method"])]
    evaluation.write_csv(output / "evaluation_summary.csv", summary_rows)
    evaluation.write_json(
        output / "evaluation_summary.json",
        {"rows": summary_rows, "selected_thresholds": thresholds},
    )
    evaluation.write_csv(output / "trace_metrics.csv", trace_rows)
    evaluation.write_csv(output / "truth_events.csv", truth_rows)
    evaluation.write_csv(output / "predicted_events.csv", prediction_rows)
    evaluation.write_csv(output / "event_extraction_timing.csv", extraction_rows)

    source_hashes_at_end = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in source_paths.items()
    }
    if source_hashes_at_end != source_hashes or sha256_file(model_path) != model_hash:
        raise RuntimeError("source or model changed during the controlled benchmark")
    run_metadata = {
        "command": sys.argv,
        "requested_arguments": requested_arguments,
        "effective_settings": settings,
        "methods": list(METHODS),
        "same_input_policy": (
            "each method receives the same in-memory TraceRecord and raw signal array for a trace"
        ),
        "split_policy": (
            "validation generated first; both stable nominal-validation thresholds frozen before "
            "optional test generation; validation-only bypasses the test generator"
        ),
        "validation_seeds": validation_seeds,
        "test_seeds": test_seeds,
        "test_generated": test_groups is not None,
        "regime_configs": {name: asdict(config) for name, config in regimes.items()},
        "threshold_policy": {
            "selection_split": "validation",
            "selection_regimes": ["nominal"],
            "selected": thresholds,
            "criterion": (
                "lowest threshold within 0.02 absolute of maximum validation micro-F1 "
                "subject to precision >= 0.80, with a predeclared no-precision-floor fallback"
            ),
            "f1_slack": THRESHOLD_F1_SLACK,
            "minimum_precision": THRESHOLD_MINIMUM_PRECISION,
            "selection_details": threshold_details,
            "test_tuning": False,
            "one_threshold_per_method": True,
        },
        "classical_sdo": {
            "config": classical_config.to_dict(),
            "input_units": "scaled signal multiplied by signal_scale_adc before inference",
            "noise": "per-trace first-difference MAD in raw-ADC units",
            "coefficient_conversion": (
                "reference dictionary coefficient times discrete Gamma-kernel sum gives raw-ADC "
                "area; area divided by signal_scale_adc and common L2-kernel sum gives the common "
                "coefficient"
            ),
            "solver_seed": "sha256(trace_id) offset plus base seed, reduced to uint32",
        },
        "metrics": {
            "matcher": "common maximum-cardinality one-to-one matcher",
            "tolerance_samples": args.tolerance,
            "minimum_distance_samples": args.minimum_distance,
            "energy_and_count_implementation": "scripts.evaluate.process_group/aggregate_predictions",
        },
        "timing": {
            "inference": (
                "method core only; classical timer encloses fit_hybrid only and unrolled timer "
                "encloses infer_numpy only"
            ),
            "event_extraction": "same find_events call timed separately once per trace",
            "file_io_metrics_matching": "excluded from both inference timers",
            "warmup": "none",
            "repeats": int(settings["runtime_repeats"]),
        },
        "model": {
            "path": str(model_path),
            "sha256": model_hash,
            "training_metadata": str(training_metadata_path) if training_metadata_path else None,
        },
        "source_code": source_hashes,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "logical_cpu_count": os.cpu_count(),
        },
        "runtime_seconds_total": time.perf_counter() - started,
        "result_policy": "all tables and raw predictions derive from saved shared inputs",
    }
    evaluation.write_json(output / "run_metadata.json", run_metadata)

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
    evaluation.write_json(output / "artifact_manifest.json", {"artifacts": artifact_rows})
    print(f"saved controlled benchmark to {output}", flush=True)


if __name__ == "__main__":
    main()
