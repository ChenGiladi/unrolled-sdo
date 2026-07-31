#!/usr/bin/env python3
"""Verify the standalone data package and build a safe synthetic-only archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "MANIFEST.json"
SUMS_PATH = ROOT / "SHA256SUMS.txt"
ALLOWLIST_PATH = ROOT / "RELEASE_ALLOWLIST.txt"
UNTRACKED_IGNORES = {
    "MANIFEST.json",
    "SHA256SUMS.txt",
}
V3_REGIME_TO_RUN = {
    "nominal": "nominal",
    "elevated_noise": "noise",
    "shape_mismatch": "shape_mismatch",
    "pile_up": "pile_up",
}
V3_ARRAY_TO_RUN = {
    "signal": "signal",
    "truth_code": "truth_code",
    "truth_positions": "truth_positions",
    "truth_energies_keV": "truth_energies_kev",
    "truth_count": "truth_count",
}
V3_FROZEN_HASHES = {
    "model_sha256": "3adac93a0bfc72d2b771beb205cb51c815d671f2c76e68d9c24c78b51b4f8ddd",
    "iterative_sdo_source_sha256": "29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1",
    "classical_adapter_source_sha256": "6f199cf51784d13bfa2572499fd93762a841f66cf594e2217afcb6a41abe949f",
    "unrolled_inference_source_sha256": "115d107bb6c286ba5fceb0cd67c66023b36c4a247c1944cb6c1746db288e2e61",
    "preprocessing_source_sha256": "67aabf26166e2ed79d50afece28dc1b167293e1580a60ac34166b7db179416c5",
    "scoring_source_sha256": "d6215e49262bf6ff8ad19dfd470b15c098ff875427db688ddb5cb4f38da5524a",
    "shared_evaluator_source_sha256": "3a16036d768285eb6dc5d567569cc3e04fafb3f243387997fd22c7c5ea4c532f",
    "model_definition_source_sha256": "4a4b3f2938b6bdfb8c4b50e768b5d61b52fcf988684f5acb03df185ff7ded364",
    "baseline_source_sha256": "b22d33912ffd7b0d7e0d04d8259941edce44947a9f2ba9d32fae68377aae9b36",
    "controlled_runner_source_sha256": "343fe48a2a528878a35604f07e3569a296e0d5b0667bbca455dca09046018554",
    "analysis_source_sha256": "55a8e017a32e5fdd3437fdf9284c57b36f2988f248495f9c755bbbbb0ad9ec4f",
    "standalone_input_generator_sha256": "504789b915d0b1ce867b03c03bd52d7d56fb3e1de2da91d1e059285010570249",
    "environment_lock_sha256": "bae2dcd4209c6300055c0e8d1758c1abcacc4a50aa1cf02a411a240bf70b1302",
}
V3_PROTOCOL_SHA256 = (
    "f86fef4334150efcacca8d2aa0f1a3dafc409d647adfaa83d01f6d03ed6a3f6a"
)
V2_DEPLOYMENT_SHA256 = (
    "7124b2e11928243a80304a1e375d1def01b60d0458c8a2513bf1bfd6fca843ae"
)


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
    digest.update(
        json.dumps(array.shape, separators=(",", ":")).encode("ascii")
    )
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def safe_relative(value: str) -> Path:
    if not value or "\\" in value:
        raise ValueError(f"manifest path must use POSIX separators: {value!r}")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe manifest path: {value!r}")
    return relative


def load_manifest() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0":
        raise ValueError("unsupported MANIFEST.json schema_version")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("MANIFEST.json has no files")
    paths = [entry.get("path") for entry in files]
    if len(paths) != len(set(paths)):
        raise ValueError("MANIFEST.json contains duplicate paths")
    return manifest


def parse_sums() -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, line in enumerate(
        SUMS_PATH.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pieces = line.split(maxsplit=1)
        if len(pieces) != 2:
            raise ValueError(f"invalid SHA256SUMS line {line_number}")
        digest, name = pieces
        if len(digest) != 64:
            raise ValueError(f"invalid digest on SHA256SUMS line {line_number}")
        int(digest, 16)
        name = name.lstrip("*")
        safe_relative(name)
        if name in values:
            raise ValueError(f"duplicate SHA256SUMS path: {name}")
        values[name] = digest.lower()
    return values


def package_files() -> set[str]:
    output: set[str] = set()
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        output.add(relative)
    return output


def verify_integrity() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = load_manifest()
    records = {entry["path"]: entry for entry in manifest["files"]}
    sums = parse_sums()
    if set(records) != set(sums):
        missing_sums = sorted(set(records) - set(sums))
        extra_sums = sorted(set(sums) - set(records))
        raise AssertionError(
            f"manifest/checksum path mismatch; missing={missing_sums}, "
            f"extra={extra_sums}"
        )
    for name, record in records.items():
        relative = safe_relative(name)
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"manifest file is missing: {name}")
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        if actual_size != record["bytes"]:
            raise AssertionError(
                f"size mismatch for {name}: {actual_size} != {record['bytes']}"
            )
        if actual_hash != str(record["sha256"]).lower():
            raise AssertionError(f"SHA-256 mismatch for {name}")
        if actual_hash != sums[name]:
            raise AssertionError(f"SHA256SUMS mismatch for {name}")
        classification = record.get("classification")
        if classification not in {
            "synthetic_publication_candidate",
            "documentation_publication_candidate",
            "software_publication_candidate",
            "restricted_local_only",
            "restricted_context",
        }:
            raise AssertionError(f"unknown classification for {name}")

    expected = set(records) | UNTRACKED_IGNORES
    actual = package_files()
    untracked = sorted(actual - expected)
    missing = sorted(expected - actual)
    if untracked or missing:
        raise AssertionError(
            f"package inventory mismatch; untracked={untracked}, missing={missing}"
        )
    return manifest, records


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise AssertionError(f"CSV has no header: {path.name}")
        return list(reader.fieldnames), list(reader)


def verify_cs137() -> dict[str, int]:
    trace_path = ROOT / "cs137" / "cs137_trace_10s.npy"
    trace = np.load(trace_path, mmap_mode="r", allow_pickle=False)
    if trace.dtype != np.dtype("float32") or trace.shape != (10_000_000,):
        raise AssertionError("cs137 trace shape/dtype mismatch")
    if not np.isfinite(trace).all():
        raise AssertionError("cs137 trace contains non-finite values")

    segment_fields, segment = read_csv(
        ROOT / "cs137" / "cs137_annotations_segment.csv"
    )
    expected_segment_fields = [
        "sample_index",
        "energy_keV",
        "annotator_1",
        "annotator_2",
        "consensus",
    ]
    if segment_fields != expected_segment_fields or len(segment) != 47:
        raise AssertionError("segment annotation schema/count mismatch")
    for row in segment:
        position = int(row["sample_index"])
        energy = float(row["energy_keV"])
        if not 250_000 <= position < 750_000 or energy <= 0:
            raise AssertionError("invalid segment annotation value")
        if [row[key] for key in expected_segment_fields[2:]] != ["1", "1", "1"]:
            raise AssertionError("legacy compatibility columns must be constant 1")

    multi_fields, multi = read_csv(
        ROOT / "cs137" / "cs137_annotations_multiwindow.csv"
    )
    expected_multi_fields = [
        "sample_index",
        "energy_keV",
        "window",
        "annotator_1",
        "annotator_2",
        "consensus",
    ]
    if multi_fields != expected_multi_fields or len(multi) != 446:
        raise AssertionError("multiwindow annotation schema/count mismatch")
    expected_counts = {
        1: 37,
        2: 47,
        5: 48,
        6: 53,
        10: 43,
        11: 40,
        14: 44,
        15: 38,
        19: 51,
        20: 45,
    }
    counts = {window: 0 for window in expected_counts}
    for row in multi:
        position = int(row["sample_index"])
        window = int(row["window"])
        energy = float(row["energy_keV"])
        if window not in expected_counts:
            raise AssertionError("unexpected multiwindow ID")
        if not (window - 1) * 500_000 <= position < window * 500_000:
            raise AssertionError("event position is outside its declared window")
        if energy <= 0:
            raise AssertionError("nonpositive simulator energy")
        if [row[key] for key in expected_multi_fields[3:]] != ["1", "1", "1"]:
            raise AssertionError("legacy compatibility columns must be constant 1")
        counts[window] += 1
    if counts != expected_counts:
        raise AssertionError("multiwindow event counts differ from metadata")

    metadata = json.loads(
        (ROOT / "cs137" / "metadata.json").read_text(encoding="utf-8")
    )
    declared = metadata["checksums_sha256"]
    for name, expected_hash in declared.items():
        if sha256_file(ROOT / "cs137" / name) != expected_hash:
            raise AssertionError(f"cs137 metadata checksum mismatch: {name}")
    if metadata["trace"]["n_events_total"] != 859:
        raise AssertionError("cs137 total-event metadata mismatch")
    if metadata["annotations"]["multiwindow"]["n_events_total"] != len(multi):
        raise AssertionError("cs137 multiwindow metadata mismatch")
    return {
        "trace_samples": int(trace.shape[0]),
        "segment_events": len(segment),
        "multiwindow_events": len(multi),
    }


def verify_measured(manifest: dict[str, Any]) -> dict[str, int]:
    npz_path = ROOT / "measured" / "signal_1_cropped.npz"
    index_path = ROOT / "measured" / "signal_1_cropped_index.json"
    if not npz_path.exists() and not index_path.exists():
        if manifest.get("package_mode") != "synthetic_release_candidate":
            raise FileNotFoundError("measured files are absent without release status")
        if manifest.get("measured_arrays_included") is not False:
            raise AssertionError("release manifest lacks measured exclusion flag")
        return {"excluded_from_release": 1}
    if not npz_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("measured NPZ and index must be present together")
    index = json.loads(
        index_path.read_text(encoding="utf-8")
    )
    if index.get("distribution_status") != "restricted_local_only":
        raise AssertionError("measured index must be restricted_local_only")
    if index.get("analysis_scope", {}).get("event_level_truth_available") is not False:
        raise AssertionError("measured index must declare absence of event truth")
    with np.load(
        npz_path,
        allow_pickle=False,
    ) as archive:
        expected = index["arrays_in_npz"]
        if set(archive.files) != set(expected):
            raise AssertionError("measured NPZ array inventory mismatch")
        for name, schema in expected.items():
            value = archive[name]
            if str(value.dtype) != schema["dtype"]:
                raise AssertionError(f"measured dtype mismatch: {name}")
            if list(value.shape) != schema["shape"]:
                raise AssertionError(f"measured shape mismatch: {name}")
        lengths = archive["segment_lengths"]
        starts = archive["segment_orig_starts"]
        ends = archive["segment_orig_ends"]
        if int(lengths.sum()) != archive["segments_concat"].size:
            raise AssertionError("measured segment lengths do not sum to concat size")
        if not np.array_equal(ends - starts, lengths):
            raise AssertionError("measured source intervals disagree with lengths")
        if archive["cal_orig_start"].tolist() != [0]:
            raise AssertionError("unexpected calibration start")
        if archive["cal_orig_end"].tolist() != [2_500_000]:
            raise AssertionError("unexpected calibration end")
        return {
            "segments": int(lengths.size),
            "segment_samples": int(lengths.sum()),
            "preserved_window_samples": int(archive["calibration"].size),
        }


def verify_frozen_inputs_v2(config: dict[str, Any]) -> dict[str, int]:
    benchmark_root = ROOT / "controlled_benchmark_v2"
    inputs_root = benchmark_root / "frozen_inputs"
    manifest_path = inputs_root / "INPUT_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("frozen benchmark input manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_manifest_keys = {
        "schema_version",
        "status",
        "contains_algorithm_outcomes",
        "config_path",
        "config_sha256",
        "generator_sha256",
        "python",
        "numpy",
        "validation_per_regime",
        "test_per_regime",
        "regime_seeds",
        "deployment_trace_seeds",
        "deployment_classical_sdo_comparison_permitted",
        "files",
    }
    if set(manifest) != allowed_manifest_keys:
        raise AssertionError("frozen input manifest has unexpected content")
    if manifest["schema_version"] != "2.0":
        raise AssertionError("frozen input manifest schema mismatch")
    if manifest["status"] != "frozen_benchmark_inputs":
        raise AssertionError("frozen input manifest status mismatch")
    if manifest["contains_algorithm_outcomes"] is not False:
        raise AssertionError("algorithm outcomes leaked into input manifest")
    if manifest["deployment_classical_sdo_comparison_permitted"] is not False:
        raise AssertionError("input manifest permits invalid SDO comparison")
    config_path = benchmark_root / "benchmark_config.json"
    generator_path = benchmark_root / "generate_inputs.py"
    if manifest["config_path"] != config_path.name:
        raise AssertionError("input manifest config path mismatch")
    if manifest["config_sha256"] != sha256_file(config_path):
        raise AssertionError("input manifest config checksum mismatch")
    if manifest["generator_sha256"] != sha256_file(generator_path):
        raise AssertionError("input manifest generator checksum mismatch")

    splits = config["splits"]
    if manifest["validation_per_regime"] != splits["validation_per_regime"]:
        raise AssertionError("frozen validation count mismatch")
    if manifest["test_per_regime"] != splits["test_per_regime"]:
        raise AssertionError("frozen test count mismatch")
    regime_names = [regime["name"] for regime in config["regimes"]]
    expected_regime_seeds: dict[str, dict[str, int]] = {}
    for split in ("validation", "test"):
        base_seed = int(splits[f"{split}_seed"])
        expected_regime_seeds[split] = {
            name: base_seed + 1009 * index
            for index, name in enumerate(regime_names)
        }
    if manifest["regime_seeds"] != expected_regime_seeds:
        raise AssertionError("frozen regime seeds mismatch")
    deployment = config["deployment_timing_corpus"]
    expected_deployment_seeds = [
        int(deployment["seed"])
        + int(deployment["independent_trace_seed_stride"]) * index
        for index in range(int(deployment["n_traces"]))
    ]
    if manifest["deployment_trace_seeds"] != expected_deployment_seeds:
        raise AssertionError("frozen deployment seeds mismatch")

    expected_paths = {
        f"{split}/synthetic_{split}_{regime}.npz"
        for split in ("validation", "test")
        for regime in regime_names
    }
    expected_paths.add("deployment/synthetic_deployment_nominal.npz")
    records = manifest["files"]
    if not isinstance(records, list) or len(records) != len(expected_paths):
        raise AssertionError("frozen input file count mismatch")
    record_paths = [record.get("path") for record in records]
    if len(record_paths) != len(set(record_paths)):
        raise AssertionError("duplicate frozen input path")
    if set(record_paths) != expected_paths:
        raise AssertionError("frozen input path inventory mismatch")
    actual_paths = {
        path.relative_to(inputs_root).as_posix()
        for path in inputs_root.rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths | {"INPUT_MANIFEST.json"}:
        raise AssertionError("unregistered content exists in frozen_inputs")

    required_arrays = {
        "trace_ids",
        "signal",
        "truth_code",
        "truth_positions",
        "truth_energies_keV",
        "truth_count",
    }
    short_traces = 0
    deployment_traces = 0
    for record in records:
        allowed_record_keys = {"path", "bytes", "sha256", "arrays"}
        if record["path"].startswith("deployment/"):
            allowed_record_keys |= {
                "purpose",
                "classical_sdo_comparison_permitted",
            }
            if record.get("classical_sdo_comparison_permitted") is not False:
                raise AssertionError("deployment record permits SDO comparison")
        if set(record) != allowed_record_keys:
            raise AssertionError(
                f"unexpected frozen input record fields: {record['path']}"
            )
        relative = safe_relative(record["path"])
        path = inputs_root / relative
        if path.stat().st_size != record["bytes"]:
            raise AssertionError(f"frozen input size mismatch: {record['path']}")
        if sha256_file(path) != record["sha256"]:
            raise AssertionError(f"frozen input hash mismatch: {record['path']}")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != required_arrays:
                raise AssertionError(
                    f"frozen NPZ schema mismatch: {record['path']}"
                )
            arrays = {name: archive[name] for name in archive.files}
            if set(record["arrays"]) != required_arrays:
                raise AssertionError(
                    f"frozen array manifest mismatch: {record['path']}"
                )
            for name, value in arrays.items():
                declared = record["arrays"][name]
                if declared["dtype"] != str(value.dtype):
                    raise AssertionError(
                        f"frozen array dtype mismatch: {record['path']}:{name}"
                    )
                if declared["shape"] != list(value.shape):
                    raise AssertionError(
                        f"frozen array shape mismatch: {record['path']}:{name}"
                    )
                if declared["sha256"] != sha256_array(value):
                    raise AssertionError(
                        f"frozen array hash mismatch: {record['path']}:{name}"
                    )

            if record["path"].startswith("validation/"):
                expected_count = int(splits["validation_per_regime"])
                expected_length = int(config["simulator"]["length"])
                short_traces += expected_count
            elif record["path"].startswith("test/"):
                expected_count = int(splits["test_per_regime"])
                expected_length = int(config["simulator"]["length"])
                short_traces += expected_count
            else:
                expected_count = int(deployment["n_traces"])
                expected_length = int(deployment["simulator"]["length"])
                deployment_traces += expected_count
            if arrays["trace_ids"].dtype.kind != "U":
                raise AssertionError("frozen trace IDs must be Unicode")
            if arrays["trace_ids"].shape != (expected_count,):
                raise AssertionError("frozen trace-ID count mismatch")
            if arrays["signal"].dtype != np.dtype("float32"):
                raise AssertionError("frozen signals must be float32")
            if arrays["signal"].shape != (expected_count, expected_length):
                raise AssertionError("frozen signal shape mismatch")
            if arrays["truth_code"].dtype != np.dtype("float32"):
                raise AssertionError("frozen truth code must be float32")
            if arrays["truth_code"].shape != arrays["signal"].shape:
                raise AssertionError("frozen truth-code shape mismatch")
            if arrays["truth_positions"].dtype != np.dtype("int64"):
                raise AssertionError("frozen truth positions must be int64")
            if arrays["truth_energies_keV"].dtype != np.dtype("float64"):
                raise AssertionError("frozen truth energies must be float64")
            if (
                arrays["truth_positions"].shape
                != arrays["truth_energies_keV"].shape
            ):
                raise AssertionError("frozen padded truth shapes mismatch")
            if arrays["truth_count"].dtype != np.dtype("int64"):
                raise AssertionError("frozen truth counts must be int64")
            if arrays["truth_count"].shape != (expected_count,):
                raise AssertionError("frozen truth-count shape mismatch")
            if np.any(arrays["truth_count"] < 0):
                raise AssertionError("negative frozen truth count")
            if np.any(
                arrays["truth_count"] > arrays["truth_positions"].shape[1]
            ):
                raise AssertionError("frozen truth count exceeds padded width")
            if not np.isfinite(arrays["signal"]).all():
                raise AssertionError("non-finite frozen input signal")
            if not np.isfinite(arrays["truth_code"]).all():
                raise AssertionError("non-finite frozen truth code")
            if np.any(arrays["truth_code"] < 0):
                raise AssertionError("negative frozen truth coefficient")
            for row, count_value in enumerate(arrays["truth_count"]):
                count = int(count_value)
                valid_positions = arrays["truth_positions"][row, :count]
                if np.any(valid_positions < 0) or np.any(
                    valid_positions >= expected_length
                ):
                    raise AssertionError("frozen truth position out of bounds")
                if np.any(arrays["truth_positions"][row, count:] != -1):
                    raise AssertionError("invalid frozen position padding")
                if not np.isfinite(
                    arrays["truth_energies_keV"][row, :count]
                ).all():
                    raise AssertionError("non-finite valid frozen energy")
                if not np.isnan(
                    arrays["truth_energies_keV"][row, count:]
                ).all():
                    raise AssertionError("invalid frozen energy padding")

    return {
        "input_files": len(records) + 1,
        "short_traces": short_traces,
        "deployment_traces": deployment_traces,
    }


def verify_benchmark_contract_v2() -> dict[str, Any]:
    root = ROOT / "controlled_benchmark_v2"
    config = json.loads(
        (root / "benchmark_config.json").read_text(encoding="utf-8")
    )
    schema = json.loads(
        (root / "config.schema.json").read_text(encoding="utf-8")
    )
    input_schema = json.loads(
        (root / "input_schema.json").read_text(encoding="utf-8")
    )
    if config.get("schema_version") != "2.0":
        raise AssertionError("benchmark config schema version mismatch")
    required = set(schema["required"])
    if not required.issubset(config):
        raise AssertionError("benchmark config lacks schema-required keys")
    if input_schema.get("schema_version") != "2.0":
        raise AssertionError("benchmark input schema version mismatch")
    forbidden = set(input_schema["forbidden_content"])
    if not {"predictions", "runtimes", "scores", "pass_fail_outcomes"}.issubset(
        forbidden
    ):
        raise AssertionError("benchmark schema does not prohibit result leakage")
    status = config["protocol_status"]
    split = config["splits"]
    freeze = config["freeze"]
    deployment = config["deployment_timing_corpus"]
    expected_split_keys = {
        "validation_seed",
        "test_seed",
        "validation_per_regime",
        "test_per_regime",
    }
    if set(split) != expected_split_keys:
        raise AssertionError("benchmark split fields are incomplete or obsolete")
    schema_split_required = set(
        schema["properties"]["splits"]["required"]
    )
    if schema_split_required != expected_split_keys:
        raise AssertionError("benchmark split schema disagrees with config")
    if status == "draft_not_frozen":
        if any(split[key] is not None for key in split):
            raise AssertionError("draft benchmark must not expose split settings")
        if any(value is not None for value in freeze.values()):
            raise AssertionError("draft benchmark freeze block must be empty")
        if deployment.get("seed") is not None:
            raise AssertionError("draft deployment corpus must not expose its seed")
        if deployment.get("status") != "seed_withheld_until_protocol_freeze":
            raise AssertionError("draft deployment corpus status is inconsistent")
    elif status == "frozen":
        if any(split[key] is None for key in split):
            raise AssertionError("frozen benchmark lacks split settings")
        if not isinstance(deployment.get("seed"), int):
            raise AssertionError("frozen deployment corpus lacks its seed")
        if deployment.get("status") != "frozen":
            raise AssertionError("frozen deployment corpus status is inconsistent")
    else:
        raise AssertionError("unknown benchmark protocol_status")
    accuracy_simulator = config["simulator"]
    expected_accuracy = {
        "length": 256,
        "kernel_length": 96,
        "sample_rate_hz": 1_000_000.0,
        "right_guard": 96,
    }
    for key, expected in expected_accuracy.items():
        if accuracy_simulator.get(key) != expected:
            raise AssertionError(f"accuracy corpus config mismatch: {key}")
    accuracy_schema = input_schema.get("accuracy_corpus", {})
    if accuracy_schema.get("samples_per_trace") != 256:
        raise AssertionError("accuracy input schema length mismatch")
    if accuracy_schema.get("kernel_length_samples") != 96:
        raise AssertionError("accuracy input schema kernel mismatch")
    if accuracy_schema.get("right_guard_samples") != 96:
        raise AssertionError("accuracy input schema guard mismatch")
    deployment_simulator = deployment["simulator"]
    expected_deployment = {
        "length": 500_000,
        "kernel_length": 96,
        "sample_rate_hz": 1_000_000.0,
        "mean_events": 42.5,
        "empty_probability": 0.0,
        "noise_sigma_scaled": 0.06,
        "signal_scale_adc": 200.0,
        "kappa_mean": 3.2,
        "kappa_std": 0.3,
        "beta_mean": 0.12,
        "beta_std": 0.02,
        "max_events": 80,
        "right_guard": 96,
        "minimum_spacing": 96,
    }
    for key, expected in expected_deployment.items():
        if deployment_simulator.get(key) != expected:
            raise AssertionError(f"deployment corpus config mismatch: {key}")
    if deployment.get("n_traces") != 8:
        raise AssertionError("deployment corpus must contain 8 traces")
    timing_scope = deployment["timing_scope"]
    if timing_scope.get("classical_sdo_comparison_permitted") is not False:
        raise AssertionError("deployment corpus permits invalid SDO comparison")
    if timing_scope.get("headline_speedup_permitted") is not False:
        raise AssertionError("deployment corpus permits invalid speedup headline")
    result_location = config["evaluation_contract"]["result_location"]
    if result_location != "../../code/results/controlled_benchmark_v2/":
        raise AssertionError("benchmark outcomes are not directed outside data")
    frozen_inputs = verify_frozen_inputs_v2(config)
    summary = {
        "status": status,
        "regimes": len(config["regimes"]),
        "accuracy_samples_per_trace": accuracy_simulator["length"],
        "accuracy_kernel_samples": accuracy_simulator["kernel_length"],
        "deployment_traces": deployment["n_traces"],
        "deployment_samples_per_trace": deployment_simulator["length"],
        "contains_outcomes": False,
    }
    summary.update(frozen_inputs)
    return summary


def verify_frozen_inputs_v3(config: dict[str, Any]) -> dict[str, int]:
    benchmark_root = ROOT / "controlled_benchmark_v3"
    inputs_root = benchmark_root / "frozen_inputs"
    manifest_path = inputs_root / "INPUT_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("v3 frozen input manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_manifest_keys = {
        "schema_version",
        "benchmark_revision",
        "status",
        "contains_algorithm_outcomes",
        "config_path",
        "config_sha256",
        "generator_path_from_data_root",
        "generator_sha256",
        "python",
        "numpy",
        "validation_per_regime",
        "test_per_regime",
        "regime_seeds",
        "shared_deployment_reference",
        "files",
    }
    if set(manifest) != allowed_manifest_keys:
        raise AssertionError("v3 input manifest has unexpected content")
    if manifest["schema_version"] != "3.0":
        raise AssertionError("v3 input manifest schema mismatch")
    if manifest["benchmark_revision"] != "controlled_benchmark_v3":
        raise AssertionError("v3 input manifest revision mismatch")
    if manifest["status"] != "frozen_benchmark_inputs":
        raise AssertionError("v3 frozen input manifest status mismatch")
    if manifest["contains_algorithm_outcomes"] is not False:
        raise AssertionError("algorithm outcomes leaked into v3 inputs")

    config_path = benchmark_root / "benchmark_config.json"
    generator_relative = safe_relative(manifest["generator_path_from_data_root"])
    generator_path = ROOT / generator_relative
    if manifest["config_path"] != config_path.name:
        raise AssertionError("v3 input manifest config path mismatch")
    if manifest["config_sha256"] != sha256_file(config_path):
        raise AssertionError("v3 input manifest config checksum mismatch")
    if not generator_path.is_file():
        raise FileNotFoundError("v3 preserved input generator is missing")
    if manifest["generator_sha256"] != sha256_file(generator_path):
        raise AssertionError("v3 input manifest generator checksum mismatch")
    if manifest["generator_sha256"] != V3_FROZEN_HASHES[
        "standalone_input_generator_sha256"
    ]:
        raise AssertionError("v3 input manifest binds the wrong generator")

    splits = config["splits"]
    if manifest["validation_per_regime"] != splits["validation_per_regime"]:
        raise AssertionError("v3 validation count mismatch")
    if manifest["test_per_regime"] != splits["test_per_regime"]:
        raise AssertionError("v3 test count mismatch")
    regime_names = [regime["name"] for regime in config["regimes"]]
    expected_regime_seeds: dict[str, dict[str, int]] = {}
    for split in ("validation", "test"):
        base_seed = int(splits[f"{split}_seed"])
        expected_regime_seeds[split] = {
            name: base_seed + 1009 * index
            for index, name in enumerate(regime_names)
        }
    if manifest["regime_seeds"] != expected_regime_seeds:
        raise AssertionError("v3 frozen regime seeds mismatch")

    expected_paths = {
        f"{split}/synthetic_{split}_{regime}.npz"
        for split in ("validation", "test")
        for regime in regime_names
    }
    records = manifest["files"]
    if not isinstance(records, list) or len(records) != len(expected_paths):
        raise AssertionError("v3 frozen input file count mismatch")
    record_paths = [record.get("path") for record in records]
    if len(record_paths) != len(set(record_paths)):
        raise AssertionError("duplicate v3 frozen input path")
    if set(record_paths) != expected_paths:
        raise AssertionError("v3 frozen input path inventory mismatch")
    actual_paths = {
        path.relative_to(inputs_root).as_posix()
        for path in inputs_root.rglob("*")
        if path.is_file()
    }
    if actual_paths != expected_paths | {"INPUT_MANIFEST.json"}:
        raise AssertionError("unregistered content exists in v3 frozen_inputs")

    required_arrays = {
        "trace_ids",
        "signal",
        "truth_code",
        "truth_positions",
        "truth_energies_keV",
        "truth_count",
    }
    total_traces = 0
    array_records = 0
    for record in records:
        if set(record) != {"path", "bytes", "sha256", "arrays"}:
            raise AssertionError(
                f"unexpected v3 input record fields: {record['path']}"
            )
        relative = safe_relative(record["path"])
        path = inputs_root / relative
        if path.stat().st_size != record["bytes"]:
            raise AssertionError(f"v3 input size mismatch: {record['path']}")
        if sha256_file(path) != record["sha256"]:
            raise AssertionError(f"v3 input hash mismatch: {record['path']}")
        split, filename = relative.parts
        prefix = f"synthetic_{split}_"
        if not filename.startswith(prefix) or not filename.endswith(".npz"):
            raise AssertionError("v3 frozen input filename is malformed")
        regime = filename[len(prefix) : -4]
        if regime not in regime_names:
            raise AssertionError("v3 frozen input regime is unknown")
        expected_count = int(splits[f"{split}_per_regime"])
        expected_length = int(config["simulator"]["length"])
        total_traces += expected_count

        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != required_arrays:
                raise AssertionError(
                    f"v3 frozen NPZ schema mismatch: {record['path']}"
                )
            arrays = {name: archive[name] for name in archive.files}
        if set(record["arrays"]) != required_arrays:
            raise AssertionError(
                f"v3 frozen array manifest mismatch: {record['path']}"
            )
        for name, value in arrays.items():
            declared = record["arrays"][name]
            if set(declared) != {"dtype", "shape", "sha256"}:
                raise AssertionError("v3 frozen array record has extra fields")
            if declared["dtype"] != str(value.dtype):
                raise AssertionError(
                    f"v3 frozen array dtype mismatch: {record['path']}:{name}"
                )
            if declared["shape"] != list(value.shape):
                raise AssertionError(
                    f"v3 frozen array shape mismatch: {record['path']}:{name}"
                )
            if declared["sha256"] != sha256_array(value):
                raise AssertionError(
                    f"v3 frozen array hash mismatch: {record['path']}:{name}"
                )
            array_records += 1

        expected_ids = np.asarray(
            [
                f"cbv2_{split}_{regime}_{index:05d}"
                for index in range(expected_count)
            ]
        )
        if arrays["trace_ids"].dtype.kind != "U" or not np.array_equal(
            arrays["trace_ids"], expected_ids
        ):
            raise AssertionError("v3 standalone trace IDs or row order mismatch")
        if arrays["signal"].dtype != np.dtype("float32") or arrays[
            "signal"
        ].shape != (expected_count, expected_length):
            raise AssertionError("v3 frozen signal shape/dtype mismatch")
        if arrays["truth_code"].dtype != np.dtype("float32") or arrays[
            "truth_code"
        ].shape != arrays["signal"].shape:
            raise AssertionError("v3 frozen truth-code shape/dtype mismatch")
        if arrays["truth_positions"].dtype != np.dtype("int64"):
            raise AssertionError("v3 frozen truth positions must be int64")
        if arrays["truth_energies_keV"].dtype != np.dtype("float64"):
            raise AssertionError("v3 frozen truth energies must be float64")
        if arrays["truth_positions"].shape != arrays[
            "truth_energies_keV"
        ].shape:
            raise AssertionError("v3 frozen padded truth shapes mismatch")
        if arrays["truth_count"].dtype != np.dtype("int64") or arrays[
            "truth_count"
        ].shape != (expected_count,):
            raise AssertionError("v3 frozen truth-count shape/dtype mismatch")
        if not np.isfinite(arrays["signal"]).all() or not np.isfinite(
            arrays["truth_code"]
        ).all():
            raise AssertionError("non-finite v3 signal or truth code")
        if np.any(arrays["truth_code"] < 0) or np.any(
            arrays["truth_count"] < 0
        ):
            raise AssertionError("negative v3 truth value")
        if np.any(
            arrays["truth_count"] > arrays["truth_positions"].shape[1]
        ):
            raise AssertionError("v3 truth count exceeds padded width")
        for row, count_value in enumerate(arrays["truth_count"]):
            count = int(count_value)
            valid_positions = arrays["truth_positions"][row, :count]
            if np.any(valid_positions < 0) or np.any(
                valid_positions >= expected_length
            ):
                raise AssertionError("v3 truth position out of bounds")
            if np.any(arrays["truth_positions"][row, count:] != -1):
                raise AssertionError("invalid v3 position padding")
            if not np.isfinite(
                arrays["truth_energies_keV"][row, :count]
            ).all():
                raise AssertionError("non-finite valid v3 energy")
            if not np.isnan(
                arrays["truth_energies_keV"][row, count:]
            ).all():
                raise AssertionError("invalid v3 energy padding")

    shared = manifest["shared_deployment_reference"]
    expected_shared_keys = {
        "path_from_data_root",
        "sha256",
        "bytes",
        "trace_seeds",
        "purpose",
        "classical_sdo_comparison_permitted",
        "duplicated_in_v3",
        "arrays",
    }
    if set(shared) != expected_shared_keys:
        raise AssertionError("v3 shared deployment record has unexpected fields")
    if shared["duplicated_in_v3"] is not False:
        raise AssertionError("v3 incorrectly declares a deployment duplicate")
    if shared["classical_sdo_comparison_permitted"] is not False:
        raise AssertionError("v3 shared deployment permits invalid SDO comparison")
    shared_path = ROOT / safe_relative(shared["path_from_data_root"])
    if not shared_path.is_file():
        raise FileNotFoundError("v3 shared deployment input is missing")
    if shared["sha256"] != V2_DEPLOYMENT_SHA256:
        raise AssertionError("v3 shared deployment declaration has the wrong hash")
    if shared_path.stat().st_size != shared["bytes"]:
        raise AssertionError("v3 shared deployment size mismatch")
    if sha256_file(shared_path) != shared["sha256"]:
        raise AssertionError("v3 shared deployment hash mismatch")
    with np.load(shared_path, allow_pickle=False) as archive:
        for name in archive.files:
            declared = shared["arrays"].get(name)
            value = archive[name]
            if declared is None or declared["dtype"] != str(value.dtype):
                raise AssertionError("v3 shared deployment array dtype mismatch")
            if declared["shape"] != list(value.shape):
                raise AssertionError("v3 shared deployment array shape mismatch")
            if declared["sha256"] != sha256_array(value):
                raise AssertionError("v3 shared deployment array hash mismatch")

    return {
        "input_files": len(records) + 1,
        "local_npz_files": len(records),
        "short_traces": total_traces,
        "array_records": array_records,
        "shared_deployment_files": 1,
        "deployment_files_duplicated_in_v3": 0,
    }


def verify_benchmark_contract_v3() -> dict[str, Any]:
    root = ROOT / "controlled_benchmark_v3"
    config = json.loads(
        (root / "benchmark_config.json").read_text(encoding="utf-8")
    )
    schema = json.loads(
        (root / "config.schema.json").read_text(encoding="utf-8")
    )
    input_schema = json.loads(
        (root / "input_schema.json").read_text(encoding="utf-8")
    )
    if config.get("schema_version") != "2.0":
        raise AssertionError("v3 generator-compatibility schema mismatch")
    if config.get("protocol_name") != "controlled_benchmark_v2":
        raise AssertionError("v3 config no longer preserves the frozen generator API")
    if config.get("benchmark_revision") != "controlled_benchmark_v3":
        raise AssertionError("v3 config revision mismatch")
    if config.get("protocol_status") != "frozen":
        raise AssertionError("v3 benchmark config is not frozen")
    required = set(schema["required"])
    if set(config) != required:
        raise AssertionError("v3 config fields disagree with its closed schema")

    protocol_record = config["protocol_record"]
    if protocol_record != {
        "path_from_manuscript_root": (
            "code/results/controlled_benchmark_v3/"
            "CONTROLLED_BENCHMARK_PROTOCOL_V3.md"
        ),
        "sha256": V3_PROTOCOL_SHA256,
        "status": "frozen_before_9680000000_namespace_generation",
    }:
        raise AssertionError("v3 protocol-record binding mismatch")
    freeze = config["freeze"]
    for name, expected in V3_FROZEN_HASHES.items():
        if freeze.get(name) != expected:
            raise AssertionError(f"v3 frozen source hash mismatch: {name}")
    for name in V3_FROZEN_HASHES:
        int(freeze[name], 16)
        if len(freeze[name]) != 64:
            raise AssertionError(f"v3 malformed source hash: {name}")
    generator_path = ROOT / "controlled_benchmark_v2" / "generate_inputs.py"
    if sha256_file(generator_path) != freeze["standalone_input_generator_sha256"]:
        raise AssertionError("v3 preserved generator source changed")

    splits = config["splits"]
    if splits != {
        "validation_seed": 9680010000,
        "test_seed": 9680020000,
        "validation_per_regime": 256,
        "test_per_regime": 512,
    }:
        raise AssertionError("v3 split seeds/counts mismatch")
    if [item["name"] for item in config["regimes"]] != list(
        V3_REGIME_TO_RUN
    ):
        raise AssertionError("v3 regime order mismatch")

    v2_config = json.loads(
        (ROOT / "controlled_benchmark_v2" / "benchmark_config.json").read_text(
            encoding="utf-8"
        )
    )
    if config["simulator"] != v2_config["simulator"]:
        raise AssertionError("v3 simulator contract differs from frozen v2")
    if config["regimes"] != v2_config["regimes"]:
        raise AssertionError("v3 regime contract differs from frozen v2")
    v3_deployment = dict(config["deployment_timing_corpus"])
    shared_config = v3_deployment.pop("shared_input_reference")
    if v3_deployment != v2_config["deployment_timing_corpus"]:
        raise AssertionError("v3 deployment contract differs from frozen v2")
    if shared_config != {
        "path_from_data_root": (
            "controlled_benchmark_v2/frozen_inputs/deployment/"
            "synthetic_deployment_nominal.npz"
        ),
        "sha256": V2_DEPLOYMENT_SHA256,
        "duplicated_in_v3": False,
    }:
        raise AssertionError("v3 shared deployment config mismatch")

    selection = config["evaluation_contract"]["threshold_selection"]
    if selection != {
        "split": "validation",
        "regimes": ["nominal"],
        "candidate_grid_size": 96,
        "one_threshold_per_method": True,
        "f1_slack": 0.02,
        "minimum_precision": 0.8,
        "rule": (
            "retain candidates with pooled nominal-validation micro-F1 at least "
            "maximum F1 minus 0.02 and precision at least 0.80, then choose the "
            "lowest threshold; if none meets the precision floor, choose the "
            "lowest threshold within the F1 slack"
        ),
        "test_tuning": False,
        "selected_thresholds_in_data": False,
    }:
        raise AssertionError("v3 stable threshold rule mismatch")
    evaluation = config["evaluation_contract"]
    if evaluation.get("results_in_data_tree") is not False:
        raise AssertionError("v3 config permits outcomes in the data tree")
    if evaluation.get("result_location") != (
        "../../code/results/controlled_benchmark_v3/"
    ):
        raise AssertionError("v3 outcomes are not directed outside data")

    if input_schema.get("schema_version") != "3.0":
        raise AssertionError("v3 input schema version mismatch")
    mapping = input_schema.get("controlled_run_namespace_mapping", {})
    if mapping.get("regimes") != V3_REGIME_TO_RUN:
        raise AssertionError("v3 run-regime mapping mismatch")
    if mapping.get("array_keys") != V3_ARRAY_TO_RUN:
        raise AssertionError("v3 run-array mapping mismatch")
    if mapping.get("npz_container_byte_identity_claimed") is not False:
        raise AssertionError("v3 input schema overclaims NPZ byte identity")
    if mapping.get("mapped_scientific_array_exact_equality_required") is not True:
        raise AssertionError("v3 input schema does not require exact arrays")
    forbidden = set(input_schema.get("forbidden_content", []))
    required_forbidden = {
        "predictions",
        "selected_thresholds",
        "threshold_sweeps",
        "runtime_measurements",
        "scores",
        "summary_metrics",
        "bootstrap_results",
        "pass_fail_outcomes",
    }
    if not required_forbidden.issubset(forbidden):
        raise AssertionError("v3 input schema does not prohibit result leakage")

    frozen_inputs = verify_frozen_inputs_v3(config)
    summary = {
        "status": "frozen",
        "regimes": len(config["regimes"]),
        "validation_seed": splits["validation_seed"],
        "test_seed": splits["test_seed"],
        "accuracy_samples_per_trace": config["simulator"]["length"],
        "contains_outcomes": False,
        "stable_threshold_rule_bound": True,
        "frozen_source_hashes": len(V3_FROZEN_HASHES) + 1,
    }
    summary.update(frozen_inputs)
    return summary


def verify_v3_run_inputs(run_inputs: Path) -> dict[str, int]:
    """Verify exact scientific-array identity under the declared name mapping."""

    verify_benchmark_contract_v3()
    run_inputs = run_inputs.expanduser().resolve()
    if not run_inputs.is_dir():
        raise FileNotFoundError(f"controlled-run input directory is missing: {run_inputs}")
    package_root = ROOT / "controlled_benchmark_v3" / "frozen_inputs"
    expected_run_names = {
        f"synthetic_{split}_{run_regime}.npz"
        for split in ("validation", "test")
        for run_regime in V3_REGIME_TO_RUN.values()
    }
    actual_run_names = {path.name for path in run_inputs.iterdir() if path.is_file()}
    if actual_run_names != expected_run_names:
        raise AssertionError(
            "controlled-run input inventory mismatch; "
            f"missing={sorted(expected_run_names - actual_run_names)}, "
            f"extra={sorted(actual_run_names - expected_run_names)}"
        )

    matched_files = 0
    matched_arrays = 0
    matched_rows = 0
    for split in ("validation", "test"):
        for standalone_regime, run_regime in V3_REGIME_TO_RUN.items():
            package_path = (
                package_root
                / split
                / f"synthetic_{split}_{standalone_regime}.npz"
            )
            run_path = run_inputs / f"synthetic_{split}_{run_regime}.npz"
            with np.load(package_path, allow_pickle=False) as package_archive:
                package = {name: package_archive[name] for name in package_archive.files}
            with np.load(run_path, allow_pickle=False) as run_archive:
                run = {name: run_archive[name] for name in run_archive.files}
            expected_package_keys = {"trace_ids", *V3_ARRAY_TO_RUN}
            expected_run_keys = {"trace_ids", *V3_ARRAY_TO_RUN.values()}
            if set(package) != expected_package_keys:
                raise AssertionError(f"standalone NPZ key mismatch: {package_path.name}")
            if set(run) != expected_run_keys:
                raise AssertionError(f"controlled-run NPZ key mismatch: {run_path.name}")
            if package["trace_ids"].shape != run["trace_ids"].shape:
                raise AssertionError("mapped trace-ID count mismatch")
            n_rows = int(package["trace_ids"].size)
            expected_package_ids = np.asarray(
                [
                    f"cbv2_{split}_{standalone_regime}_{index:05d}"
                    for index in range(n_rows)
                ]
            )
            expected_run_ids = np.asarray(
                [
                    f"synthetic_{split}_{run_regime}_{index:05d}"
                    for index in range(n_rows)
                ]
            )
            if not np.array_equal(package["trace_ids"], expected_package_ids):
                raise AssertionError("standalone trace-ID/index order mismatch")
            if not np.array_equal(run["trace_ids"], expected_run_ids):
                raise AssertionError("controlled-run trace-ID/index order mismatch")
            for package_key, run_key in V3_ARRAY_TO_RUN.items():
                package_value = package[package_key]
                run_value = run[run_key]
                if package_value.dtype != run_value.dtype:
                    raise AssertionError(
                        f"mapped dtype mismatch: {split}/{standalone_regime}:{package_key}"
                    )
                if package_value.shape != run_value.shape:
                    raise AssertionError(
                        f"mapped shape mismatch: {split}/{standalone_regime}:{package_key}"
                    )
                equal = (
                    np.array_equal(package_value, run_value, equal_nan=True)
                    if np.issubdtype(package_value.dtype, np.floating)
                    else np.array_equal(package_value, run_value)
                )
                if not equal:
                    mismatch = int(
                        np.count_nonzero(
                            ~(
                                (package_value == run_value)
                                | (np.isnan(package_value) & np.isnan(run_value))
                            )
                        )
                    ) if np.issubdtype(package_value.dtype, np.floating) else int(
                        np.count_nonzero(package_value != run_value)
                    )
                    raise AssertionError(
                        "mapped scientific-array mismatch: "
                        f"{split}/{standalone_regime}:{package_key} ({mismatch} values)"
                    )
                matched_arrays += 1
            matched_files += 1
            matched_rows += n_rows
    return {
        "mapped_npz_pairs": matched_files,
        "exact_scientific_arrays": matched_arrays,
        "index_mapped_trace_rows": matched_rows,
    }


def verify_v3_deep_regeneration() -> dict[str, int]:
    """Regenerate v3 inputs independently and compare byte-for-byte."""

    root = ROOT / "controlled_benchmark_v3"
    config_path = root / "benchmark_config.json"
    generator_path = ROOT / "controlled_benchmark_v2" / "generate_inputs.py"
    input_manifest = json.loads(
        (root / "frozen_inputs" / "INPUT_MANIFEST.json").read_text(
            encoding="utf-8"
        )
    )
    with tempfile.TemporaryDirectory(prefix="unrolled_sdo_cbv3_regenerate_") as temp:
        output = Path(temp) / "generated"
        process = subprocess.run(
            [
                sys.executable,
                str(generator_path),
                "--config",
                str(config_path),
                "--output",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            raise RuntimeError(
                "v3 independent regeneration failed: "
                f"stdout={process.stdout!r}, stderr={process.stderr!r}"
            )
        compared = 0
        for record in input_manifest["files"]:
            stored = root / "frozen_inputs" / safe_relative(record["path"])
            regenerated = output / safe_relative(record["path"])
            if sha256_file(regenerated) != record["sha256"]:
                raise AssertionError(
                    f"v3 regenerated NPZ differs byte-for-byte: {record['path']}"
                )
            if regenerated.read_bytes() != stored.read_bytes():
                raise AssertionError(
                    f"v3 regenerated NPZ payload differs: {record['path']}"
                )
            compared += 1
        regenerated_deployment = (
            output / "deployment" / "synthetic_deployment_nominal.npz"
        )
        if sha256_file(regenerated_deployment) != V2_DEPLOYMENT_SHA256:
            raise AssertionError("regenerated shared deployment input differs")
        shared = (
            ROOT
            / "controlled_benchmark_v2"
            / "frozen_inputs"
            / "deployment"
            / "synthetic_deployment_nominal.npz"
        )
        if regenerated_deployment.read_bytes() != shared.read_bytes():
            raise AssertionError("regenerated shared deployment bytes differ")
    return {
        "regenerated_v3_npz_files": compared,
        "byte_identical_v3_npz_files": compared,
        "regenerated_v3_short_traces": 3072,
        "shared_deployment_reproduced": 1,
    }


def verify_deep_regeneration() -> dict[str, int]:
    generator_path = ROOT / "cs137" / "generate_surrogate.py"
    spec = importlib.util.spec_from_file_location(
        "standalone_cs137_generator",
        generator_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not import preserved cs137 generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated, annotations, _ = module.generate_cs137_surrogate()
    stored = np.load(
        ROOT / "cs137" / "cs137_trace_10s.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    generated32 = generated.astype(np.float32)
    if not np.array_equal(generated32, stored):
        mismatch = int(np.count_nonzero(generated32 != stored))
        raise AssertionError(
            f"deep regeneration differs at {mismatch} trace samples"
        )

    _, segment_rows = read_csv(
        ROOT / "cs137" / "cs137_annotations_segment.csv"
    )
    expected_segment = [
        (int(position), f"{float(energy):.2f}")
        for position, energy in annotations
        if 250_000 <= int(position) < 750_000
    ]
    actual_segment = [
        (int(row["sample_index"]), row["energy_keV"])
        for row in segment_rows
    ]
    if actual_segment != expected_segment:
        raise AssertionError("segment CSV differs from regenerated truth")

    _, multi_rows = read_csv(
        ROOT / "cs137" / "cs137_annotations_multiwindow.csv"
    )
    windows = (1, 2, 5, 6, 10, 11, 14, 15, 19, 20)
    expected_multi: list[tuple[int, str, int]] = []
    for position, energy in annotations:
        position = int(position)
        window = position // 500_000 + 1
        if window in windows:
            expected_multi.append((position, f"{float(energy):.2f}", window))
    actual_multi = [
        (
            int(row["sample_index"]),
            row["energy_keV"],
            int(row["window"]),
        )
        for row in multi_rows
    ]
    if actual_multi != expected_multi:
        raise AssertionError("multiwindow CSV differs from regenerated truth")
    return {
        "regenerated_trace_samples": int(generated32.size),
        "regenerated_events": len(annotations),
    }


def load_allowlist() -> list[str]:
    output: list[str] = []
    for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        safe_relative(value)
        if value in output:
            raise ValueError(f"duplicate release allowlist path: {value}")
        output.append(value)
    if not output:
        raise ValueError("release allowlist is empty")
    return output


def deterministic_zip_write(
    archive: zipfile.ZipFile,
    name: str,
    data: bytes,
) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compresslevel=9)


def build_release(output: Path) -> None:
    manifest, records = verify_integrity()
    verify_cs137()
    verify_measured(manifest)
    verify_benchmark_contract_v2()
    verify_benchmark_contract_v3()
    allowlist = load_allowlist()
    missing = sorted(set(allowlist) - set(records))
    if missing:
        raise AssertionError(f"allowlisted files are absent from manifest: {missing}")
    release_records: list[dict[str, Any]] = []
    for name in allowlist:
        record = records[name]
        if record["classification"].startswith("restricted"):
            raise AssertionError(f"restricted file appears in allowlist: {name}")
        if name == "measured" or name.startswith("measured/"):
            raise AssertionError(f"measured material appears in allowlist: {name}")
        release_records.append(record)

    output = output.resolve()
    if ROOT == output or ROOT in output.parents:
        raise ValueError("release archive must be written outside the data directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"release archive already exists: {output}")
    release_manifest = {
        "schema_version": "1.0",
        "package": "unrolled_sdo_synthetic_data_release_candidate",
        "package_mode": "synthetic_release_candidate",
        "author_rights_review_required": True,
        "measured_arrays_included": False,
        "files": release_records,
    }
    filtered_sums = "".join(
        f"{record['sha256']}  {record['path']}\n"
        for record in release_records
    ).encode("utf-8")
    with zipfile.ZipFile(output, mode="x") as archive:
        for record in sorted(release_records, key=lambda item: item["path"]):
            deterministic_zip_write(
                archive,
                f"data/{record['path']}",
                (ROOT / record["path"]).read_bytes(),
            )
        deterministic_zip_write(
            archive,
            "data/MANIFEST.json",
            (
                json.dumps(release_manifest, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8"),
        )
        deterministic_zip_write(
            archive,
            "data/SHA256SUMS.txt",
            filtered_sums,
        )

    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        if any(name.startswith("data/measured/") for name in names):
            raise AssertionError("measured path leaked into release archive")
        for record in release_records:
            payload = archive.read(f"data/{record['path']}")
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise AssertionError(
                    f"post-write archive hash mismatch: {record['path']}"
                )
    print(
        f"release candidate written: {output} "
        f"({len(release_records)} allowlisted files, zero measured arrays)"
    )


def verify(deep: bool) -> None:
    manifest, _ = verify_integrity()
    synthetic = verify_cs137()
    measured = verify_measured(manifest)
    benchmark_v2 = verify_benchmark_contract_v2()
    benchmark_v3 = verify_benchmark_contract_v3()
    summary: dict[str, Any] = {
        "manifest_files": len(manifest["files"]),
        "synthetic": synthetic,
        "measured_local_only": measured,
        "controlled_benchmark_v2": benchmark_v2,
        "controlled_benchmark_v3": benchmark_v3,
    }
    if deep:
        summary["deep_regeneration"] = verify_deep_regeneration()
        summary["controlled_benchmark_v3_deep_regeneration"] = (
            verify_v3_deep_regeneration()
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("DATA_PACKAGE_VERIFICATION: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument(
        "--deep",
        action="store_true",
        help=(
            "regenerate the 10 s trace and all v3 benchmark inputs, then "
            "compare every sample/byte"
        ),
    )
    run_input_parser = subparsers.add_parser("verify-run-inputs")
    run_input_parser.add_argument(
        "run_inputs",
        type=Path,
        help="controlled-benchmark v3 inputs directory to compare by mapping",
    )
    release_parser = subparsers.add_parser("build-release")
    release_parser.add_argument(
        "output",
        type=Path,
        help="new ZIP path outside this data directory",
    )
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.deep)
    elif args.command == "verify-run-inputs":
        summary = verify_v3_run_inputs(args.run_inputs)
        print(json.dumps(summary, indent=2, sort_keys=True))
        print("V3_RUN_INPUT_IDENTITY: PASS")
    elif args.command == "build-release":
        build_release(args.output)
    else:
        raise AssertionError("unreachable")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"DATA_PACKAGE_VERIFICATION: FAIL: {error}", file=sys.stderr)
        raise
