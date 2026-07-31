#!/usr/bin/env python3
"""Fail-closed analysis of a completed controlled SDO benchmark directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DEFAULT_PROTOCOL = CODE_ROOT / "results" / "controlled_benchmark_v2" / "CONTROLLED_BENCHMARK_PROTOCOL.md"
METHODS = ("classical_sdo", "full_sdo_unroll")
REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
REGIME_LABELS = {
    "nominal": "nominal",
    "noise": "elevated noise",
    "shape_mismatch": "shape mismatch",
    "pile_up": "severe pile-up",
}
REGIME_ALIASES = {
    "nominal": "nominal",
    "noise": "noise",
    "elevated_noise": "noise",
    "shape": "shape_mismatch",
    "shape_mismatch": "shape_mismatch",
    "pileup": "pile_up",
    "pile_up": "pile_up",
    "severe_pile_up": "pile_up",
}
FROZEN_SOURCE_KEYS = {
    "classical reference sdo": "reference_sdo",
    "unrolled numpy inference": "numpy_inference",
    "synthetic generator": "data_generator",
    "one-to-one matcher": "metrics",
    "shared evaluator": "evaluate",
    "controlled runner": "runner",
    "classical adapter": "classical_adapter",
}


class AnalysisError(RuntimeError):
    """Raised before any report is written when evidence is incomplete."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--deployment-timing-json", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=9_380_000_000)
    parser.add_argument(
        "--report-name",
        default="controlled_benchmark_v2_analysis",
        help="base filename for the JSON and Markdown reports",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise AnalysisError(f"missing required JSON: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot read JSON {path}: {exc}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise AnalysisError(f"missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def normalise_regime(value: str) -> str:
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in REGIME_ALIASES:
        raise AnalysisError(f"unknown regime: {value!r}")
    return REGIME_ALIASES[key]


def required_float(row: dict[str, str], key: str, context: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisError(f"missing/non-numeric {key} in {context}") from exc
    if not math.isfinite(value):
        raise AnalysisError(f"non-finite {key} in {context}")
    return value


def optional_float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise AnalysisError(f"non-numeric optional field {key}") from exc
    return value if math.isfinite(value) else None


def required_int(row: dict[str, str], key: str, context: str) -> int:
    value = required_float(row, key, context)
    rounded = int(round(value))
    if not math.isclose(value, rounded, abs_tol=1e-9):
        raise AnalysisError(f"non-integral {key} in {context}")
    return rounded


def f1_from_counts(tp: np.ndarray | float, fp: np.ndarray | float, fn: np.ndarray | float):
    denominator = 2.0 * tp + fp + fn
    return np.divide(
        2.0 * tp,
        denominator,
        out=np.ones_like(np.asarray(denominator, dtype=np.float64)),
        where=np.asarray(denominator) > 0,
    )


def parse_protocol(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise AnalysisError(f"missing protocol: {path}")
    text = path.read_text(encoding="utf-8")
    frozen: dict[str, str] = {}
    for label, digest in re.findall(r"^-\s*([^:\n]+):\s*`([0-9a-fA-F]{64})`", text, flags=re.MULTILINE):
        frozen[label.strip().lower()] = digest.lower()
    counts = re.search(
        r"(\d+)\s+validation and\s+(\d+)\s+test traces per regime;\s*(\d+)\s+samples per trace",
        text,
        flags=re.IGNORECASE,
    )
    distance = re.search(r"minimum distance\s+(\d+)\s+sample", text, flags=re.IGNORECASE)
    tolerance = re.search(r"maximum absolute\s+distance\s+(\d+)\s+samples", text, flags=re.IGNORECASE)
    repeats = re.search(
        r"one warm-up plus\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+measured inference calls",
        text,
        flags=re.IGNORECASE,
    )
    if not all((counts, distance, tolerance, repeats)):
        raise AnalysisError("protocol settings could not be parsed")
    assert counts is not None and distance is not None and tolerance is not None and repeats is not None
    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    repeat_token = repeats.group(1).lower()
    repeat_count = int(repeat_token) if repeat_token.isdigit() else number_words[repeat_token]
    memory_marker = re.search(
        r"short-trace peak-memory gate:\s*\**(required|not_required)\**",
        text,
        flags=re.IGNORECASE,
    )
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "frozen_hashes": frozen,
        "validation_per_regime": int(counts.group(1)),
        "test_per_regime": int(counts.group(2)),
        "length": int(counts.group(3)),
        "minimum_distance": int(distance.group(1)),
        "tolerance": int(tolerance.group(1)),
        "runtime_repeats": repeat_count,
        "warmup_required": True,
        # Backward-compatible default: the v2 protocol predated the explicit
        # marker and its analyzer treated per-trace peak memory as required.
        "short_trace_peak_memory_required": (
            True if memory_marker is None else memory_marker.group(1).lower() == "required"
        ),
    }


def verify_artifact_manifest(root: Path) -> dict[str, Any]:
    manifest_path = root / "artifact_manifest.json"
    manifest = read_json(manifest_path)
    entries = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise AnalysisError("artifact manifest has no artifacts")
    declared: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise AnalysisError("invalid artifact-manifest entry")
        relative = entry["path"]
        pure = Path(relative)
        if pure.is_absolute() or "\\" in relative or any(part in {"", ".", ".."} for part in pure.parts):
            raise AnalysisError(f"unsafe artifact path: {relative}")
        if relative in declared:
            raise AnalysisError(f"duplicate artifact path: {relative}")
        declared[relative] = entry
    actual: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file() or path == manifest_path:
            continue
        relative_path = path.relative_to(root)
        # Analysis reports are deliberately written only after the frozen run
        # manifest closes.  Permit the analyzer's own JSON/Markdown products on
        # repeat audits without allowing arbitrary unmanifested run artifacts.
        if (
            relative_path.parts
            and relative_path.parts[0].startswith("analysis")
            and path.suffix.lower() in {".json", ".md"}
        ):
            continue
        actual.add(relative_path.as_posix())
    if actual != set(declared):
        missing = sorted(set(declared) - actual)
        extra = sorted(actual - set(declared))
        raise AnalysisError(f"artifact set mismatch; missing={missing}, extra={extra}")
    total_bytes = 0
    for relative, entry in declared.items():
        path = root / relative
        size = path.stat().st_size
        if int(entry.get("bytes", -1)) != size:
            raise AnalysisError(f"artifact size mismatch: {relative}")
        digest = sha256_file(path)
        if str(entry.get("sha256", "")).lower() != digest:
            raise AnalysisError(f"artifact hash mismatch: {relative}")
        total_bytes += size
    return {"verified_files": len(declared), "verified_bytes": total_bytes, "status": "PASS"}


def _resolve_recorded_path(value: str, benchmark_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (benchmark_root / path).resolve()


def verify_source_hashes(
    benchmark_root: Path, metadata: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    sources = metadata.get("source_code")
    if not isinstance(sources, dict) or not sources:
        raise AnalysisError("run metadata has no source_code hash records")
    verified: dict[str, dict[str, str]] = {}
    for name, item in sources.items():
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise AnalysisError(f"invalid source record: {name}")
        path = _resolve_recorded_path(str(item["path"]), benchmark_root)
        if not path.is_file():
            raise AnalysisError(f"recorded source is missing: {name}: {path}")
        digest = sha256_file(path)
        if digest != str(item["sha256"]).lower():
            raise AnalysisError(f"recorded source hash changed: {name}")
        verified[name] = {"path": str(path), "sha256": digest}

    frozen = protocol["frozen_hashes"]
    frozen_checks: dict[str, dict[str, Any]] = {}
    for label, expected in frozen.items():
        actual: str | None = None
        location: str | None = None
        if label == "deployment model json":
            model = metadata.get("model", {})
            if isinstance(model, dict) and model.get("path"):
                path = _resolve_recorded_path(str(model["path"]), benchmark_root)
                if not path.is_file():
                    raise AnalysisError(f"frozen deployment model is missing: {path}")
                actual, location = sha256_file(path), str(path)
                if model.get("sha256") and str(model["sha256"]).lower() != actual:
                    raise AnalysisError("run-metadata model hash does not match model file")
        elif label in FROZEN_SOURCE_KEYS:
            key = FROZEN_SOURCE_KEYS[label]
            if key in verified:
                actual, location = verified[key]["sha256"], verified[key]["path"]
        elif label == "environment lock":
            path = CODE_ROOT / "requirements-lock.txt"
            actual, location = sha256_file(path), str(path)
        elif label == "standalone input generator":
            path = PROJECT_ROOT / "data" / "controlled_benchmark_v2" / "generate_inputs.py"
            actual, location = sha256_file(path), str(path)
        elif label == "analysis source":
            path = Path(__file__).resolve()
            actual, location = sha256_file(path), str(path)
        else:
            # Fixture/custom protocols may name a source key directly.
            key = label.replace(" ", "_")
            if key in verified:
                actual, location = verified[key]["sha256"], verified[key]["path"]
        if actual is None:
            raise AnalysisError(f"cannot resolve frozen file from protocol: {label}")
        passed = actual == expected
        frozen_checks[label] = {
            "path": location,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "pass": passed,
        }
    return {
        "recorded_sources_verified": verified,
        "frozen_checks": frozen_checks,
        "all_frozen_match": all(item["pass"] for item in frozen_checks.values()),
    }


def check_protocol_conformance(metadata: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    effective = metadata.get("effective_settings", {})
    metrics = metadata.get("metrics", {})
    timing = metadata.get("timing", {})
    observed = {
        "validation_per_regime": effective.get("validation_per_regime"),
        "test_per_regime": effective.get("test_per_regime"),
        "length": effective.get("length"),
        "runtime_repeats": effective.get("runtime_repeats", timing.get("repeats")),
        "minimum_distance": metrics.get("minimum_distance_samples"),
        "tolerance": metrics.get("tolerance_samples"),
        "test_generated": metadata.get("test_generated"),
        "warmup": timing.get("warmup"),
    }
    expected = {
        "validation_per_regime": protocol["validation_per_regime"],
        "test_per_regime": protocol["test_per_regime"],
        "length": protocol["length"],
        "runtime_repeats": protocol["runtime_repeats"],
        "minimum_distance": protocol["minimum_distance"],
        "tolerance": protocol["tolerance"],
        "test_generated": True,
    }
    issues = [f"{key}: expected {value!r}, observed {observed.get(key)!r}" for key, value in expected.items() if observed.get(key) != value]
    if protocol["warmup_required"] and "one" not in str(observed.get("warmup", "")).lower():
        issues.append(f"warmup: protocol requires one warm-up, observed {observed.get('warmup')!r}")
    return {"expected": expected, "observed": observed, "issues": issues, "pass": not issues}


def load_and_validate_trace_rows(
    root: Path, protocol: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    raw = read_csv(root / "trace_metrics.csv")
    rows: list[dict[str, Any]] = []
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    required_numeric = (
        "threshold",
        "true_events",
        "predicted_events",
        "tp",
        "fp",
        "fn",
        "n_samples",
        "duration_seconds",
        "inference_seconds",
        "event_extraction_seconds",
        "event_reconstruction_squared_error",
        "raw_reconstruction_squared_error",
        "signal_squared_energy",
        "native_rate_cps",
    )
    for source in raw:
        method, split = source.get("method", ""), source.get("split", "")
        if method not in METHODS or split not in {"validation", "test"}:
            continue
        regime = normalise_regime(source.get("regime", ""))
        trace_id = source.get("trace_id", "")
        if not trace_id:
            raise AnalysisError("trace row has no trace_id")
        context = f"{method}/{split}/{regime}/{trace_id}"
        row: dict[str, Any] = dict(source)
        row["regime_normalised"] = regime
        for key in required_numeric:
            row[key] = required_float(source, key, context)
        for key in ("true_events", "predicted_events", "tp", "fp", "fn", "n_samples"):
            row[key] = required_int(source, key, context)
        row["occurrence_rate_cps"] = optional_float(source, "occurrence_rate_cps")
        memory_bytes = optional_float(source, "peak_memory_bytes")
        if memory_bytes is None:
            memory_bytes = optional_float(source, "inference_peak_memory_bytes")
        if memory_bytes is None:
            memory_mib = optional_float(source, "peak_memory_mib")
            memory_bytes = None if memory_mib is None else memory_mib * 1024.0**2
        row["peak_memory_bytes"] = memory_bytes
        if method == "full_sdo_unroll" and row["occurrence_rate_cps"] is None:
            raise AnalysisError(f"missing raw occurrence rate in {context}")
        if row["tp"] + row["fn"] != row["true_events"]:
            raise AnalysisError(f"truth-count inconsistency in {context}")
        if row["tp"] + row["fp"] != row["predicted_events"]:
            raise AnalysisError(f"prediction-count inconsistency in {context}")
        if row["duration_seconds"] <= 0 or row["inference_seconds"] <= 0 or row["event_extraction_seconds"] < 0:
            raise AnalysisError(f"invalid timing in {context}")
        if row["signal_squared_energy"] < 0:
            raise AnalysisError(f"invalid signal energy in {context}")
        key = (method, split, trace_id)
        if key in index:
            raise AnalysisError(f"duplicate trace row: {key}")
        index[key] = row
        rows.append(row)

    for split, expected_count in (
        ("validation", protocol["validation_per_regime"]),
        ("test", protocol["test_per_regime"]),
    ):
        for regime in REGIMES:
            method_maps: dict[str, dict[str, dict[str, Any]]] = {}
            for method in METHODS:
                selected = {
                    row["trace_id"]: row
                    for row in rows
                    if row["method"] == method
                    and row["split"] == split
                    and row["regime_normalised"] == regime
                }
                if len(selected) != expected_count:
                    raise AnalysisError(
                        f"{method}/{split}/{regime}: expected {expected_count} traces, got {len(selected)}"
                    )
                method_maps[method] = selected
            if set(method_maps[METHODS[0]]) != set(method_maps[METHODS[1]]):
                raise AnalysisError(f"paired trace IDs differ in {split}/{regime}")
            for trace_id in method_maps[METHODS[0]]:
                left, right = method_maps[METHODS[0]][trace_id], method_maps[METHODS[1]][trace_id]
                for key in ("true_events", "n_samples", "duration_seconds"):
                    if left[key] != right[key]:
                        raise AnalysisError(f"shared input differs for {trace_id}: {key}")
                if left["n_samples"] != protocol["length"]:
                    raise AnalysisError(f"wrong trace length for {trace_id}")
    return rows, index


def verify_threshold_policy(
    root: Path, metadata: dict[str, Any], rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    selected = read_json(root / "selected_thresholds.json")
    if not isinstance(selected, dict) or set(selected) != set(METHODS):
        raise AnalysisError("selected_thresholds.json does not contain exactly the two methods")
    thresholds: dict[str, float] = {}
    for method in METHODS:
        item = selected[method]
        if not isinstance(item, dict):
            raise AnalysisError(f"invalid threshold record for {method}")
        try:
            threshold = float(item["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisError(f"invalid threshold value for {method}") from exc
        if not math.isfinite(threshold):
            raise AnalysisError(f"non-finite threshold for {method}")
        split = str(item.get("selection_split", "")).lower()
        regimes = [normalise_regime(str(value)) for value in item.get("selection_regimes", [])]
        test_used = item.get("test_statistics_used", item.get("test_or_cs137_statistics_used"))
        if "validation" not in split or regimes != ["nominal"] or test_used is not False:
            raise AnalysisError(f"threshold policy is not nominal-validation-only for {method}")
        observed = [row["threshold"] for row in rows if row["method"] == method]
        if not observed or any(
            not math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15)
            for value in observed
        ):
            raise AnalysisError(f"saved trace thresholds are inconsistent for {method}")
        thresholds[method] = threshold
    policy = metadata.get("threshold_policy", {})
    if isinstance(policy, dict):
        if policy.get("test_tuning") not in {False, None}:
            raise AnalysisError("run metadata reports test-set threshold tuning")
        recorded_regimes = policy.get("selection_regimes")
        if recorded_regimes is not None and recorded_regimes != ["nominal"]:
            raise AnalysisError("run metadata threshold regimes are not nominal-only")
    stable_rule: dict[str, Any] | None = None
    if isinstance(policy, dict) and "f1_slack" in policy:
        try:
            f1_slack = float(policy["f1_slack"])
            minimum_precision = float(policy["minimum_precision"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisError("invalid stable threshold-policy constants") from exc
        if not (math.isfinite(f1_slack) and f1_slack >= 0):
            raise AnalysisError("invalid stable threshold F1 slack")
        if not (math.isfinite(minimum_precision) and 0 <= minimum_precision <= 1):
            raise AnalysisError("invalid stable threshold precision floor")

        search_rows = read_csv(root / "threshold_search.csv")
        stable_rule = {
            "f1_slack": f1_slack,
            "minimum_precision": minimum_precision,
            "methods": {},
        }
        for method in METHODS:
            candidates = [row for row in search_rows if row.get("method") == method]
            if not candidates:
                raise AnalysisError(f"threshold search has no candidates for {method}")
            parsed: list[dict[str, Any]] = []
            for candidate in candidates:
                context = f"threshold search {method}"
                parsed.append(
                    {
                        "threshold": required_float(candidate, "threshold", context),
                        "precision": required_float(candidate, "precision", context),
                        "recall": required_float(candidate, "recall", context),
                        "f1": required_float(candidate, "f1", context),
                        "candidate_index": required_int(candidate, "candidate_index", context),
                        "selected": required_int(candidate, "selected", context),
                    }
                )
            maximum_f1 = max(candidate["f1"] for candidate in parsed)
            near_optimal = [
                candidate
                for candidate in parsed
                if candidate["f1"] >= maximum_f1 - f1_slack - 1e-15
            ]
            precision_qualified = [
                candidate
                for candidate in near_optimal
                if candidate["precision"] >= minimum_precision - 1e-15
            ]
            pool = precision_qualified if precision_qualified else near_optimal
            expected = min(
                pool,
                key=lambda candidate: (
                    candidate["threshold"],
                    -candidate["recall"],
                    candidate["candidate_index"],
                ),
            )
            marked = [candidate for candidate in parsed if candidate["selected"] == 1]
            if len(marked) != 1:
                raise AnalysisError(f"stable threshold search must mark one candidate for {method}")
            if not math.isclose(
                marked[0]["threshold"], expected["threshold"], rel_tol=1e-12, abs_tol=1e-15
            ):
                raise AnalysisError(f"stable threshold rule was not followed for {method}")
            if not math.isclose(
                thresholds[method], expected["threshold"], rel_tol=1e-12, abs_tol=1e-15
            ):
                raise AnalysisError(f"selected threshold JSON disagrees with stable rule for {method}")
            stable_rule["methods"][method] = {
                "maximum_validation_f1": maximum_f1,
                "selected_threshold": expected["threshold"],
                "selected_validation_f1": expected["f1"],
                "selected_validation_precision": expected["precision"],
                "selected_validation_recall": expected["recall"],
                "precision_floor_fallback_used": not bool(precision_qualified),
            }
    return {"status": "PASS", "thresholds": thresholds, "stable_rule": stable_rule}


def validate_saved_arrays(
    root: Path,
    rows: Sequence[dict[str, Any]],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    checked_inputs = checked_predictions = 0
    for split, expected_count in (
        ("validation", protocol["validation_per_regime"]),
        ("test", protocol["test_per_regime"]),
    ):
        for regime in REGIMES:
            representative = next(
                row for row in rows if row["split"] == split and row["regime_normalised"] == regime
            )
            original_regime = representative["regime"]
            input_path = root / "inputs" / f"synthetic_{split}_{original_regime}.npz"
            if not input_path.is_file():
                raise AnalysisError(f"missing saved input: {input_path}")
            with np.load(input_path, allow_pickle=False) as data:
                required = {"trace_ids", "signal", "truth_count"}
                if not required.issubset(data.files):
                    raise AnalysisError(f"saved input schema incomplete: {input_path}")
                trace_ids = [str(item) for item in data["trace_ids"]]
                signal = np.asarray(data["signal"])
                truth_count = np.asarray(data["truth_count"], dtype=np.int64)
                if len(trace_ids) != expected_count or signal.shape != (expected_count, protocol["length"]):
                    raise AnalysisError(f"saved input shape mismatch: {input_path}")
                if not np.all(np.isfinite(signal)):
                    raise AnalysisError(f"non-finite saved input: {input_path}")
                expected_ids = {
                    row["trace_id"]
                    for row in rows
                    if row["split"] == split and row["regime_normalised"] == regime
                }
                if set(trace_ids) != expected_ids:
                    raise AnalysisError(f"saved input trace IDs differ: {input_path}")
                by_id = {
                    row["trace_id"]: row
                    for row in rows
                    if row["method"] == METHODS[0]
                    and row["split"] == split
                    and row["regime_normalised"] == regime
                }
                for trace_id, count in zip(trace_ids, truth_count, strict=True):
                    if int(count) != by_id[trace_id]["true_events"]:
                        raise AnalysisError(f"saved truth count differs for {trace_id}")
            checked_inputs += 1

            for method in METHODS:
                prediction_path = (
                    root / "raw_predictions" / f"synthetic_{split}_{original_regime}_{method}.npz"
                )
                if not prediction_path.is_file():
                    raise AnalysisError(f"missing saved prediction: {prediction_path}")
                with np.load(prediction_path, allow_pickle=False) as data:
                    required = {"trace_ids", "code", "predicted_count", "runtime_seconds"}
                    if not required.issubset(data.files):
                        raise AnalysisError(f"prediction schema incomplete: {prediction_path}")
                    trace_ids = [str(item) for item in data["trace_ids"]]
                    code = np.asarray(data["code"])
                    counts = np.asarray(data["predicted_count"], dtype=np.int64)
                    runtimes = np.asarray(data["runtime_seconds"], dtype=np.float64)
                    if len(trace_ids) != expected_count or code.shape != (
                        expected_count,
                        protocol["length"],
                    ):
                        raise AnalysisError(f"prediction shape mismatch: {prediction_path}")
                    arrays = [code, runtimes]
                    if "score" in data.files:
                        arrays.append(np.asarray(data["score"]))
                    if not all(np.all(np.isfinite(array)) for array in arrays) or np.any(runtimes <= 0):
                        raise AnalysisError(f"non-finite/invalid prediction: {prediction_path}")
                    by_id = {
                        row["trace_id"]: row
                        for row in rows
                        if row["method"] == method
                        and row["split"] == split
                        and row["regime_normalised"] == regime
                    }
                    if set(trace_ids) != set(by_id):
                        raise AnalysisError(f"prediction trace IDs differ: {prediction_path}")
                    for trace_id, count, runtime in zip(trace_ids, counts, runtimes, strict=True):
                        if int(count) != by_id[trace_id]["predicted_events"]:
                            raise AnalysisError(f"saved prediction count differs for {trace_id}/{method}")
                        if not math.isclose(
                            float(runtime), by_id[trace_id]["inference_seconds"], rel_tol=1e-9, abs_tol=1e-12
                        ):
                            raise AnalysisError(f"saved runtime differs for {trace_id}/{method}")
                checked_predictions += 1
    return {"input_archives_checked": checked_inputs, "prediction_archives_checked": checked_predictions}


def aggregate_counts(rows: Sequence[dict[str, Any]], method: str, regime: str) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["split"] == "test" and row["method"] == method and row["regime_normalised"] == regime
    ]
    tp = sum(row["tp"] for row in selected)
    fp = sum(row["fp"] for row in selected)
    fn = sum(row["fn"] for row in selected)
    true_events = sum(row["true_events"] for row in selected)
    predicted = sum(row["predicted_events"] for row in selected)
    precision = tp / (tp + fp) if tp + fp else (1.0 if true_events == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = float(f1_from_counts(float(tp), float(fp), float(fn)))
    duration = sum(row["duration_seconds"] for row in selected)
    true_rate = true_events / duration
    threshold_rate = predicted / duration
    rate_head = sum(row["native_rate_cps"] * row["duration_seconds"] for row in selected) / duration
    occurrence_values = [row["occurrence_rate_cps"] for row in selected]
    occurrence_rate = None
    if all(value is not None for value in occurrence_values):
        occurrence_rate = sum(
            float(value) * row["duration_seconds"]
            for value, row in zip(occurrence_values, selected, strict=True)
        ) / duration
    def error(value: float | None) -> float | None:
        return None if value is None else 100.0 * abs(value - true_rate) / max(true_rate, np.finfo(float).eps)
    signal_energy = sum(row["signal_squared_energy"] for row in selected)
    return {
        "n_traces": len(selected),
        "true_events": true_events,
        "predicted_events": predicted,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_rate_cps": true_rate,
        "threshold_count_rate_cps": threshold_rate,
        "threshold_count_error_percent": error(threshold_rate),
        "rate_head_or_native_rate_cps": rate_head,
        "rate_head_or_native_error_percent": error(rate_head),
        "raw_occurrence_rate_cps": occurrence_rate,
        "raw_occurrence_error_percent": error(occurrence_rate),
        "event_reconstruction_nmse": sum(
            row["event_reconstruction_squared_error"] for row in selected
        )
        / max(signal_energy, np.finfo(float).eps),
        "raw_output_nmse": sum(row["raw_reconstruction_squared_error"] for row in selected)
        / max(signal_energy, np.finfo(float).eps),
    }


def energy_endpoints(
    truth_rows: Sequence[dict[str, str]], method: str, regime: str, true_events: int
) -> dict[str, Any]:
    matched: list[tuple[float, float]] = []
    seen = 0
    for row in truth_rows:
        if row.get("split") != "test" or row.get("method") != method:
            continue
        if normalise_regime(row.get("regime", "")) != regime:
            continue
        seen += 1
        if row.get("status") == "matched":
            context = f"truth event {method}/{regime}/{row.get('trace_id')}"
            truth = required_float(row, "truth_energy_kev", context)
            error = required_float(row, "energy_error_kev", context)
            if abs(truth) <= np.finfo(float).eps:
                raise AnalysisError(f"zero truth energy in {context}")
            matched.append((truth, error))
    if seen != true_events:
        raise AnalysisError(
            f"truth-event table count differs for {method}/{regime}: {seen} != {true_events}"
        )
    if not matched:
        return {
            "matched_events": 0,
            "coverage": 0.0,
            "bias_kev": None,
            "mae_kev": None,
            "rmse_kev": None,
            "mape_percent": None,
        }
    truth = np.asarray([item[0] for item in matched], dtype=np.float64)
    errors = np.asarray([item[1] for item in matched], dtype=np.float64)
    return {
        "matched_events": int(errors.size),
        "coverage": float(errors.size / max(true_events, 1)),
        "bias_kev": float(errors.mean()),
        "mae_kev": float(np.mean(np.abs(errors))),
        "rmse_kev": float(np.sqrt(np.mean(errors**2))),
        "mape_percent": float(np.mean(100.0 * np.abs(errors) / np.abs(truth))),
    }


def paired_macro_bootstrap(
    rows: Sequence[dict[str, Any]], *, resamples: int, seed: int, batch_size: int = 250
) -> dict[str, Any]:
    if resamples < 100:
        raise AnalysisError("at least 100 bootstrap resamples are required")
    paired: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for regime in REGIMES:
        by_method: dict[str, dict[str, tuple[int, int, int]]] = {}
        for method in METHODS:
            by_method[method] = {
                row["trace_id"]: (row["tp"], row["fp"], row["fn"])
                for row in rows
                if row["split"] == "test"
                and row["method"] == method
                and row["regime_normalised"] == regime
            }
        ids = sorted(by_method[METHODS[0]])
        if ids != sorted(by_method[METHODS[1]]) or not ids:
            raise AnalysisError(f"bootstrap pairing failed for {regime}")
        paired[regime] = tuple(
            np.asarray([by_method[method][trace_id] for trace_id in ids], dtype=np.int64)
            for method in METHODS
        )  # type: ignore[assignment]
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    cursor = 0
    while cursor < resamples:
        count = min(batch_size, resamples - cursor)
        macro = {method: np.zeros(count, dtype=np.float64) for method in METHODS}
        for regime in REGIMES:
            classical, unrolled = paired[regime]
            indices = rng.integers(0, classical.shape[0], size=(count, classical.shape[0]))
            for method, values in zip(METHODS, (classical, unrolled), strict=True):
                sampled = values[indices].sum(axis=1)
                macro[method] += f1_from_counts(sampled[:, 0], sampled[:, 1], sampled[:, 2])
        differences[cursor : cursor + count] = (
            macro["full_sdo_unroll"] - macro["classical_sdo"]
        ) / len(REGIMES)
        cursor += count
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "method": "trace-stratified paired nonparametric bootstrap",
        "resamples": resamples,
        "seed": int(seed),
        "confidence_level": 0.95,
        "difference_definition": "macro-F1(full_sdo_unroll) - macro-F1(classical_sdo)",
        "lower": float(low),
        "upper": float(high),
        "bootstrap_mean": float(differences.mean()),
    }


def timing_endpoints(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for method in METHODS:
        selected = [row for row in rows if row["split"] == "test" and row["method"] == method]
        samples = sum(row["n_samples"] for row in selected)
        inference = sum(row["inference_seconds"] for row in selected)
        extraction = sum(row["event_extraction_seconds"] for row in selected)
        result[method] = {
            "samples": samples,
            "inference_seconds": inference,
            "event_extraction_seconds": extraction,
            "end_to_end_seconds": inference + extraction,
            "inference_throughput_samples_per_second": samples / inference,
            "end_to_end_throughput_samples_per_second": samples / (inference + extraction),
        }
    result["speed_ratios"] = {
        "controlled_inference_classical_over_unrolled": (
            result["classical_sdo"]["inference_seconds"]
            / result["full_sdo_unroll"]["inference_seconds"]
        ),
        "end_to_end_classical_over_unrolled": (
            result["classical_sdo"]["end_to_end_seconds"]
            / result["full_sdo_unroll"]["end_to_end_seconds"]
        ),
    }
    return result


def memory_endpoints(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for method in METHODS:
        values = [
            row["peak_memory_bytes"]
            for row in rows
            if row["split"] == "test"
            and row["method"] == method
            and row["peak_memory_bytes"] is not None
        ]
        result[method] = {
            "recorded_traces": len(values),
            "peak_bytes": max(values) if values else None,
            "median_bytes": float(np.median(values)) if values else None,
        }
    expected = sum(1 for row in rows if row["split"] == "test" and row["method"] in METHODS)
    recorded = sum(result[method]["recorded_traces"] for method in METHODS)
    result["complete"] = recorded == expected
    result["expected_trace_records"] = expected
    result["recorded_trace_records"] = recorded
    return result


def deployment_gate(path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if path is None:
        return (
            {"status": "NOT_EVALUATED", "pass": None, "reason": "no deployment-timing JSON supplied"},
            {"provided": False},
        )
    data = read_json(path.expanduser().resolve())
    if not isinstance(data, dict):
        raise AnalysisError("deployment timing JSON must contain an object")
    aggregate = data.get("aggregate_throughput_samples_per_second")
    if aggregate is None and data.get("aggregate_throughput_msamples_per_second") is not None:
        aggregate = float(data["aggregate_throughput_msamples_per_second"]) * 1e6
    if aggregate is None:
        aggregate = data.get("throughput_samples_per_second")
    slowest = data.get("slowest_trace_throughput_samples_per_second")
    if slowest is None and data.get("slowest_trace_throughput_msamples_per_second") is not None:
        slowest = float(data["slowest_trace_throughput_msamples_per_second"]) * 1e6
    if slowest is None and isinstance(data.get("traces"), list):
        values = [float(row["throughput_samples_per_second"]) for row in data["traces"]]
        slowest = min(values) if values else None
    peak_memory_bytes: float | None = None
    nested_benchmark = data.get("benchmark")
    if isinstance(nested_benchmark, dict):
        nested_aggregate = nested_benchmark.get("aggregate")
        if isinstance(nested_aggregate, dict):
            combined = nested_aggregate.get("combined")
            if isinstance(combined, dict):
                if aggregate is None:
                    aggregate = combined.get("aggregate_throughput_samples_per_second")
                slowest_record = combined.get("slowest_trace")
                if slowest is None and isinstance(slowest_record, dict):
                    slowest = slowest_record.get("throughput_samples_per_second")
            memory_record = nested_aggregate.get("memory")
            if isinstance(memory_record, dict):
                raw_memory = memory_record.get("maximum_peak_python_traced_bytes")
                if raw_memory is not None:
                    peak_memory_bytes = float(raw_memory)
    try:
        aggregate_value, slowest_value = float(aggregate), float(slowest)
    except (TypeError, ValueError) as exc:
        raise AnalysisError("deployment timing JSON lacks aggregate/slowest throughput") from exc
    if not (math.isfinite(aggregate_value) and math.isfinite(slowest_value)):
        raise AnalysisError("deployment throughput is non-finite")
    report_status = str(data.get("status", "PASS")).upper()
    hash_checks = data.get("hash_checks")
    hash_checks_pass = True
    if isinstance(hash_checks, list):
        hash_checks_pass = bool(hash_checks) and all(
            isinstance(item, dict) and item.get("matches") is True for item in hash_checks
        )
    passed = (
        aggregate_value >= 1_000_000.0
        and slowest_value >= 900_000.0
        and report_status == "PASS"
        and hash_checks_pass
    )
    evidence = {
        "provided": True,
        "path": str(path.expanduser().resolve()),
        "sha256": sha256_file(path.expanduser().resolve()),
        "aggregate_throughput_samples_per_second": aggregate_value,
        "slowest_trace_throughput_samples_per_second": slowest_value,
        "peak_python_traced_bytes": peak_memory_bytes,
        "report_status": report_status,
        "hash_checks_pass": hash_checks_pass,
    }
    return ({"status": "PASS" if passed else "FAIL", "pass": passed, "evidence": evidence}, evidence)


def compare_cached_summary(root: Path, computed: dict[str, dict[str, dict[str, Any]]]) -> None:
    payload = read_json(root / "evaluation_summary.json")
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise AnalysisError("evaluation_summary.json has no rows")
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("split") == "test" and row.get("method") in METHODS:
            try:
                regime = normalise_regime(str(row.get("regime", "")))
            except AnalysisError:
                continue
            cached[(row["method"], regime)] = row
    for method in METHODS:
        for regime in REGIMES:
            if (method, regime) not in cached:
                raise AnalysisError(f"cached summary is missing {method}/{regime}")
            for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
                observed = float(cached[(method, regime)][key])
                expected = float(computed[method][regime][key])
                if not math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-12):
                    raise AnalysisError(f"cached summary mismatch: {method}/{regime}/{key}")


def analyze_benchmark(
    benchmark_dir: Path,
    protocol_path: Path,
    *,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 9_380_000_000,
    deployment_timing_json: Path | None = None,
) -> dict[str, Any]:
    root = benchmark_dir.expanduser().resolve()
    if not root.is_dir():
        raise AnalysisError(f"benchmark directory does not exist: {root}")
    protocol = parse_protocol(protocol_path.expanduser().resolve())
    manifest = verify_artifact_manifest(root)
    metadata = read_json(root / "run_metadata.json")
    if not isinstance(metadata, dict):
        raise AnalysisError("run metadata must contain an object")
    sources = verify_source_hashes(root, metadata, protocol)
    conformance = check_protocol_conformance(metadata, protocol)
    trace_rows, _ = load_and_validate_trace_rows(root, protocol)
    threshold_integrity = verify_threshold_policy(root, metadata, trace_rows)
    saved_arrays = validate_saved_arrays(root, trace_rows, protocol)
    truth_rows = read_csv(root / "truth_events.csv")

    methods: dict[str, dict[str, dict[str, Any]]] = {method: {} for method in METHODS}
    for method in METHODS:
        for regime in REGIMES:
            aggregate = aggregate_counts(trace_rows, method, regime)
            aggregate["energy"] = energy_endpoints(
                truth_rows, method, regime, aggregate["true_events"]
            )
            methods[method][regime] = aggregate
    compare_cached_summary(root, methods)
    macro = {
        method: float(np.mean([methods[method][regime]["f1"] for regime in REGIMES]))
        for method in METHODS
    }
    macro_difference = macro["full_sdo_unroll"] - macro["classical_sdo"]
    bootstrap = paired_macro_bootstrap(
        trace_rows, resamples=bootstrap_resamples, seed=bootstrap_seed
    )
    timing = timing_endpoints(trace_rows)
    memory = memory_endpoints(trace_rows)
    if protocol["short_trace_peak_memory_required"] and not memory["complete"]:
        conformance["issues"].append(
            "peak memory: protocol requires every timed trace to record peak memory"
        )
        conformance["pass"] = False
    gate5, deployment = deployment_gate(deployment_timing_json)
    deployment_memory_recorded = (
        deployment.get("peak_python_traced_bytes") is not None
        and float(deployment["peak_python_traced_bytes"]) > 0
    )

    gate1_pass = macro_difference >= 0.10 and bootstrap["lower"] > 0.0
    unrolled = methods["full_sdo_unroll"]
    gate2_checks = {
        "nominal_f1_at_least_0.88": unrolled["nominal"]["f1"] >= 0.88,
        "noise_f1_at_least_0.78": unrolled["noise"]["f1"] >= 0.78,
        "shape_f1_at_least_0.82": unrolled["shape_mismatch"]["f1"] >= 0.82,
        "pile_up_f1_at_least_0.38": unrolled["pile_up"]["f1"] >= 0.38,
        "pile_up_recall_at_least_0.30": unrolled["pile_up"]["recall"] >= 0.30,
    }
    gate3_checks = {
        regime: unrolled[regime]["rate_head_or_native_error_percent"] <= 5.0
        for regime in REGIMES
    }
    gate4_value = timing["speed_ratios"]["controlled_inference_classical_over_unrolled"]
    gate6_checks = {
        "artifact_manifest": manifest["status"] == "PASS",
        "recorded_and_frozen_source_hashes": sources["all_frozen_match"],
        "protocol_conformance": conformance["pass"],
        "paired_finite_trace_rows": True,
        "saved_inputs_and_predictions": (
            saved_arrays["input_archives_checked"] == 8
            and saved_arrays["prediction_archives_checked"] == 16
        ),
        "nominal_validation_thresholds_frozen": threshold_integrity["status"] == "PASS",
        "memory_evidence_recorded": (
            memory["complete"]
            if protocol["short_trace_peak_memory_required"]
            else deployment_memory_recorded
        ),
    }
    gates = {
        "gate_1_macro_f1": {
            "status": "PASS" if gate1_pass else "FAIL",
            "pass": gate1_pass,
            "difference": macro_difference,
            "minimum_difference": 0.10,
            "bootstrap_lower": bootstrap["lower"],
        },
        "gate_2_regime_f1_and_pile_recall": {
            "status": "PASS" if all(gate2_checks.values()) else "FAIL",
            "pass": all(gate2_checks.values()),
            "checks": gate2_checks,
        },
        "gate_3_calibrated_rate_head": {
            "status": "PASS" if all(gate3_checks.values()) else "FAIL",
            "pass": all(gate3_checks.values()),
            "checks": gate3_checks,
            "errors_percent": {
                regime: unrolled[regime]["rate_head_or_native_error_percent"]
                for regime in REGIMES
            },
        },
        "gate_4_controlled_inference_speed": {
            "status": "PASS" if gate4_value >= 20.0 else "FAIL",
            "pass": gate4_value >= 20.0,
            "classical_over_unrolled_ratio": gate4_value,
            "minimum_ratio": 20.0,
        },
        "gate_5_deployment_throughput": gate5,
        "gate_6_integrity_and_frozen_evidence": {
            "status": "PASS" if all(gate6_checks.values()) else "FAIL",
            "pass": all(gate6_checks.values()),
            "checks": gate6_checks,
            "protocol_issues": conformance["issues"],
        },
    }
    evaluated = [gate for gate in gates.values() if gate["pass"] is not None]
    overall = "PASS" if all(gate["pass"] for gate in evaluated) and len(evaluated) == 6 else (
        "INCOMPLETE" if gate5["pass"] is None and all(gate["pass"] for gate in evaluated) else "FAIL"
    )
    return {
        "schema_version": 1,
        "analysis_label": protocol_path.stem,
        "benchmark_directory": str(root),
        "benchmark_manifest": manifest,
        "protocol": protocol,
        "source_integrity": sources,
        "protocol_conformance": conformance,
        "saved_array_checks": saved_arrays,
        "threshold_integrity": threshold_integrity,
        "methods": methods,
        "macro_f1": macro,
        "macro_f1_difference_unrolled_minus_classical": macro_difference,
        "paired_bootstrap": bootstrap,
        "timing": timing,
        "memory": memory,
        "deployment_timing": deployment,
        "gates": gates,
        "overall_verdict": overall,
        "descriptive_endpoint_notice": (
            "energy MAPE, reconstruction NMSE, and end-to-end timing are descriptive, not gates"
        ),
    }


def markdown_report(result: dict[str, Any]) -> str:
    lines = [
        f"# Controlled benchmark analysis — {result.get('analysis_label', 'protocol')}",
        "",
        f"**Verdict: {result['overall_verdict']}**",
        "",
        "## Acceptance gates",
        "",
        "| Gate | Status |",
        "|---|---:|",
    ]
    for key, gate in result["gates"].items():
        lines.append(f"| {key.replace('_', ' ')} | **{gate['status']}** |")
    lines.extend(
        [
            "",
            "## Event recovery and rate endpoints",
            "",
            "| Method | Regime | Precision | Recall | F1 | Count error | Rate-head/native error | Raw-occurrence error | Energy MAPE | Raw NMSE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}%"
    for method in METHODS:
        for regime in REGIMES:
            row = result["methods"][method][regime]
            lines.append(
                f"| {method} | {REGIME_LABELS[regime]} | {row['precision']:.3f} | "
                f"{row['recall']:.3f} | {row['f1']:.3f} | "
                f"{pct(row['threshold_count_error_percent'])} | "
                f"{pct(row['rate_head_or_native_error_percent'])} | "
                f"{pct(row['raw_occurrence_error_percent'])} | "
                f"{pct(row['energy']['mape_percent'])} | {row['raw_output_nmse']:.4g} |"
            )
    bootstrap = result["paired_bootstrap"]
    timing = result["timing"]
    lines.extend(
        [
            "",
            "## Primary comparison",
            "",
            f"- Classical macro-F1: {result['macro_f1']['classical_sdo']:.4f}",
            f"- Unrolled macro-F1: {result['macro_f1']['full_sdo_unroll']:.4f}",
            f"- Difference: {result['macro_f1_difference_unrolled_minus_classical']:.4f}",
            f"- Paired-bootstrap 95% CI: [{bootstrap['lower']:.4f}, {bootstrap['upper']:.4f}] "
            f"({bootstrap['resamples']:,} resamples; seed {bootstrap['seed']})",
            f"- Controlled inference speed ratio: {timing['speed_ratios']['controlled_inference_classical_over_unrolled']:.2f}x",
            f"- Inference plus event-extraction ratio: {timing['speed_ratios']['end_to_end_classical_over_unrolled']:.2f}x",
            f"- Classical peak memory: {result['memory']['classical_sdo']['peak_bytes'] / 1024**2:.2f} MiB"
            if result['memory']['classical_sdo']['peak_bytes'] is not None
            else "- Classical peak memory: not recorded",
            f"- Unrolled peak memory: {result['memory']['full_sdo_unroll']['peak_bytes'] / 1024**2:.2f} MiB"
            if result['memory']['full_sdo_unroll']['peak_bytes'] is not None
            else "- Unrolled peak memory: not recorded",
            "",
            "## Integrity",
            "",
            f"- Manifest: {result['benchmark_manifest']['verified_files']} files verified.",
            f"- Frozen hashes: {'PASS' if result['source_integrity']['all_frozen_match'] else 'FAIL'}.",
            f"- Protocol conformance: {'PASS' if result['protocol_conformance']['pass'] else 'FAIL'}.",
        ]
    )
    for issue in result["protocol_conformance"]["issues"]:
        lines.append(f"  - {issue}")
    lines.extend(
        [
            "",
            "Energy, reconstruction, memory, and non-SDO baseline comparisons are descriptive endpoints, not acceptance gates.",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(
    result: dict[str, Any],
    output_dir: Path,
    report_name: str = "controlled_benchmark_v2_analysis",
) -> tuple[Path, Path]:
    output = output_dir.expanduser().resolve()
    if output.exists():
        raise AnalysisError(f"analysis output path already exists: {output}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", report_name) or report_name in {".", ".."}:
        raise AnalysisError("report name must be a safe filename stem")
    output.mkdir(parents=True, exist_ok=False)
    json_path = output / f"{report_name}.json"
    markdown_path = output / f"{report_name}.md"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(markdown_report(result), encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    args = parse_args()
    result = analyze_benchmark(
        args.benchmark_dir,
        args.protocol,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        deployment_timing_json=args.deployment_timing_json,
    )
    json_path, markdown_path = write_reports(result, args.output_dir, args.report_name)
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
