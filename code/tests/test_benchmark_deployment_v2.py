from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = CODE_ROOT / "scripts" / "benchmark_deployment_v2.py"
INPUT_KEY = "deployment/synthetic_deployment_nominal.npz"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _artifact(path: Path, run_dir: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(run_dir).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _build_fixture(root: Path) -> dict[str, Path]:
    model_path = root / "model" / "parameters.json"
    model = {
        "format_version": 1,
        "model": "SDOUnroll",
        "n_layers": 1,
        "initialization_peak_radius": 2,
        "kernel": [0.0, 0.4, 0.8, 0.4, 0.1, 0.0, 0.0, 0.0],
        "steps": [0.05],
        "thresholds": [0.01, 0.001],
    }
    _write_json(model_path, model)
    model_sha = _sha256_file(model_path)

    config_path = root / "benchmark_config.json"
    config = {
        "schema_version": "2.0",
        "protocol_name": "controlled_benchmark_v2",
        "protocol_status": "frozen",
        "freeze": {"model_sha256": model_sha},
        "deployment_timing_corpus": {
            "status": "frozen",
            "n_traces": 2,
            "simulator": {"length": 64},
            "timing_scope": {
                "methods": ["unrolled_sdo_streaming"],
                "classical_sdo_comparison_permitted": False,
                "headline_speedup_permitted": False,
            },
        },
        "evaluation_contract": {
            "runtime_repeats": 5,
            "warmup_runs": 1,
            "cpu_threads": 1,
        },
    }
    _write_json(config_path, config)

    input_root = root / "frozen_inputs"
    input_path = input_root / INPUT_KEY
    input_path.parent.mkdir(parents=True, exist_ok=True)
    signals = np.zeros((2, 64), dtype=np.float32)
    signals[0, [10, 35]] = [1.0, 0.7]
    signals[1, [20, 49]] = [0.8, 1.2]
    trace_ids = np.asarray(["fixture_0", "fixture_1"])
    np.savez_compressed(input_path, signal=signals, trace_ids=trace_ids)
    arrays = {"signal": signals, "trace_ids": trace_ids}
    input_manifest_path = input_root / "INPUT_MANIFEST.json"
    input_manifest = {
        "schema_version": "2.0",
        "config_path": config_path.name,
        "config_sha256": _sha256_file(config_path),
        "files": [
            {
                "path": INPUT_KEY,
                "bytes": input_path.stat().st_size,
                "sha256": _sha256_file(input_path),
                "arrays": {
                    name: {
                        "dtype": str(value.dtype),
                        "shape": list(value.shape),
                        "sha256": _sha256_array(value),
                    }
                    for name, value in sorted(arrays.items())
                },
            }
        ],
    }
    _write_json(input_manifest_path, input_manifest)

    run_dir = root / "completed_validation_run"
    threshold_path = run_dir / "selected_thresholds.json"
    threshold = 0.02
    _write_json(
        threshold_path,
        {
            "full_sdo_unroll": {
                "criterion": "fixture validation micro-F1",
                "selection_regimes": ["nominal"],
                "selection_split": "synthetic_validation",
                "test_statistics_used": False,
                "threshold": threshold,
            }
        },
    )
    metadata_path = run_dir / "run_metadata.json"
    _write_json(
        metadata_path,
        {
            "requested_arguments": {
                "validation_only": False,
                "minimum_distance": 1,
            },
            "model": {"sha256": model_sha},
            "test_generated": True,
            "threshold_policy": {
                "selected": {"full_sdo_unroll": threshold},
                "selection_split": "validation",
                "test_tuning": False,
            },
        },
    )
    summary_path = run_dir / "evaluation_summary.json"
    _write_json(
        summary_path,
        {
            "rows": [{"method": "full_sdo_unroll", "split": "validation"}],
            "selected_thresholds": {"full_sdo_unroll": threshold},
        },
    )
    _write_json(
        run_dir / "artifact_manifest.json",
        {
            "artifacts": [
                _artifact(summary_path, run_dir),
                _artifact(metadata_path, run_dir),
                _artifact(threshold_path, run_dir),
            ]
        },
    )
    return {
        "config": config_path,
        "input_manifest": input_manifest_path,
        "input": input_path,
        "model": model_path,
        "threshold": threshold_path,
    }


def _run(paths: dict[str, Path], output: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(paths["config"]),
            "--input-manifest",
            str(paths["input_manifest"]),
            "--input-key",
            INPUT_KEY,
            "--input-npz",
            str(paths["input"]),
            "--model-json",
            str(paths["model"]),
            "--threshold-json",
            str(paths["threshold"]),
            "--repeats",
            "2",
            "--output",
            str(output),
        ],
        cwd=CODE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _all_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [str(key) for key in value] + [key for child in value.values() for key in _all_keys(child)]
    if isinstance(value, list):
        return [key for child in value for key in _all_keys(child)]
    return []


def test_deployment_benchmark_fixture_passes_and_reports_required_scopes(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path)
    output = tmp_path / "reports" / "deployment.json"
    completed = _run(paths, output)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert all(item["matches"] for item in report["hash_checks"])
    benchmark = report["benchmark"]
    assert benchmark["timing_contract"]["warmup_runs_per_trace"] == 1
    assert benchmark["timing_contract"]["measured_repeats_per_trace"] == 2
    assert benchmark["aggregate"]["trace_count"] == 2
    assert len(benchmark["per_trace"]) == 2
    for trace in benchmark["per_trace"]:
        assert len(trace["measurements"]) == 2
        assert trace["summary"]["inference"]["median_latency_seconds"] > 0.0
        assert trace["summary"]["event_extraction"]["median_latency_seconds"] > 0.0
        assert trace["summary"]["combined"]["throughput_samples_per_second_from_median"] > 0.0
        assert trace["memory_probe"]["included_in_timing"] is False
        assert trace["memory_probe"]["peak_python_traced_bytes"] > 0
    assert "environment" in report and "thread_environment" in report["environment"]
    assert not any("speedup" in key.lower() for key in _all_keys(report))


def test_deployment_benchmark_fails_closed_on_model_hash_mismatch(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path)
    paths["model"].write_text(paths["model"].read_text(encoding="utf-8") + " ", encoding="utf-8")
    output = tmp_path / "failed.json"
    completed = _run(paths, output)
    assert completed.returncode == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "FAIL"
    assert report["error"]["type"] == "BenchmarkValidationError"
    assert "SHA-256 mismatch" in report["error"]["message"]
    assert "benchmark" not in report


def test_deployment_benchmark_fails_closed_on_input_hash_mismatch(tmp_path: Path) -> None:
    paths = _build_fixture(tmp_path)
    with np.load(paths["input"], allow_pickle=False) as archive:
        signals = archive["signal"].copy()
        trace_ids = archive["trace_ids"].copy()
    signals[0, 0] = 99.0
    np.savez_compressed(paths["input"], signal=signals, trace_ids=trace_ids)
    output = tmp_path / "failed_input.json"
    completed = _run(paths, output)
    assert completed.returncode == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "FAIL"
    assert report["error"]["type"] == "BenchmarkValidationError"
    assert "deployment_npz" in report["error"]["message"]
    assert "benchmark" not in report
