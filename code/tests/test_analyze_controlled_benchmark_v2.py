from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_controlled_benchmark_v2 import (
    AnalysisError,
    analyze_benchmark,
    write_reports,
)


REGIMES = ("nominal", "noise", "shape_mismatch", "pile_up")
METHODS = ("classical_sdo", "full_sdo_unroll")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "benchmark"
    (root / "inputs").mkdir(parents=True)
    (root / "raw_predictions").mkdir()
    source = tmp_path / "runner_source.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    model = tmp_path / "model.json"
    model.write_text('{"model":"fixture"}\n', encoding="utf-8")
    protocol = tmp_path / "protocol.md"
    protocol.write_text(
        "\n".join(
            [
                "# Fixture protocol",
                f"- deployment model JSON: `{_hash(model)}`",
                f"- controlled runner: `{_hash(source)}`",
                "- 2 validation and 2 test traces per regime; 8 samples per trace; 3-sample response.",
                "- Event extraction: local maxima, minimum distance 1 sample for every method.",
                "- Matching: minimum-total-distance one-to-one assignment, maximum absolute distance 5 samples.",
                "- Runtime: one warm-up plus 5 measured inference calls, one CPU thread.",
            ]
        ),
        encoding="utf-8",
    )
    metadata = {
        "effective_settings": {
            "validation_per_regime": 2,
            "test_per_regime": 2,
            "length": 8,
            "runtime_repeats": 5,
        },
        "metrics": {"minimum_distance_samples": 1, "tolerance_samples": 5},
        "timing": {"warmup": "one untimed call per method", "repeats": 5},
        "test_generated": True,
        "threshold_policy": {
            "selection_regimes": ["nominal"],
            "test_tuning": False,
        },
        "source_code": {"runner": {"path": str(source), "sha256": _hash(source)}},
        "model": {"path": str(model), "sha256": _hash(model)},
    }
    (root / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    trace_rows: list[dict] = []
    truth_rows: list[dict] = []
    summary_rows: list[dict] = []
    for split in ("validation", "test"):
        for regime in REGIMES:
            trace_ids = [f"synthetic_{split}_{regime}_{index:05d}" for index in range(2)]
            np.savez_compressed(
                root / "inputs" / f"synthetic_{split}_{regime}.npz",
                trace_ids=np.asarray(trace_ids),
                signal=np.ones((2, 8), dtype=np.float32),
                truth_count=np.ones(2, dtype=np.int64),
            )
            for method in METHODS:
                is_unrolled = method == "full_sdo_unroll"
                runtime = 0.0005 if is_unrolled else 0.02
                code = np.zeros((2, 8), dtype=np.float32)
                code[:, 2 if is_unrolled else 6] = 1.0
                np.savez_compressed(
                    root
                    / "raw_predictions"
                    / f"synthetic_{split}_{regime}_{method}.npz",
                    trace_ids=np.asarray(trace_ids),
                    code=code,
                    predicted_count=np.ones(2, dtype=np.int64),
                    runtime_seconds=np.full(2, runtime, dtype=np.float64),
                )
                for trace_id in trace_ids:
                    tp, fp, fn = (1, 0, 0) if is_unrolled else (0, 1, 1)
                    trace_rows.append(
                        {
                            "dataset": "synthetic",
                            "split": split,
                            "regime": regime,
                            "trace_id": trace_id,
                            "method": method,
                            "threshold": 0.5,
                            "n_samples": 8,
                            "duration_seconds": 1.0,
                            "true_events": 1,
                            "predicted_events": 1,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "precision": tp,
                            "recall": tp,
                            "f1": tp,
                            "native_rate_cps": 1.0 if is_unrolled else 0.8,
                            "occurrence_rate_cps": 1.2 if is_unrolled else "",
                            "event_reconstruction_squared_error": 0.1 if is_unrolled else 0.5,
                            "raw_reconstruction_squared_error": 0.08 if is_unrolled else 0.4,
                            "signal_squared_energy": 1.0,
                            "inference_seconds": runtime,
                            "event_extraction_seconds": 0.0001,
                            "peak_memory_bytes": 2_000_000 if is_unrolled else 4_000_000,
                        }
                    )
                    truth_rows.append(
                        {
                            "dataset": "synthetic",
                            "split": split,
                            "regime": regime,
                            "trace_id": trace_id,
                            "method": method,
                            "truth_event_index": 0,
                            "truth_position": 2,
                            "truth_energy_kev": 100.0,
                            "status": "matched" if is_unrolled else "missed",
                            "energy_error_kev": 1.0 if is_unrolled else "",
                        }
                    )
                if split == "test":
                    summary_rows.append(
                        {
                            "split": split,
                            "regime": regime,
                            "method": method,
                            "tp": 2 if is_unrolled else 0,
                            "fp": 0 if is_unrolled else 2,
                            "fn": 0 if is_unrolled else 2,
                            "precision": 1.0 if is_unrolled else 0.0,
                            "recall": 1.0 if is_unrolled else 0.0,
                            "f1": 1.0 if is_unrolled else 0.0,
                        }
                    )
    _write_csv(root / "trace_metrics.csv", trace_rows)
    _write_csv(root / "truth_events.csv", truth_rows)
    (root / "evaluation_summary.json").write_text(
        json.dumps({"rows": summary_rows}), encoding="utf-8"
    )
    (root / "selected_thresholds.json").write_text(
        json.dumps(
            {
                method: {
                    "threshold": 0.5,
                    "selection_split": "synthetic_validation",
                    "selection_regimes": ["nominal"],
                    "test_statistics_used": False,
                }
                for method in METHODS
            }
        ),
        encoding="utf-8",
    )

    artifacts = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == "artifact_manifest.json":
            continue
        artifacts.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _hash(path),
            }
        )
    (root / "artifact_manifest.json").write_text(
        json.dumps({"artifacts": artifacts}), encoding="utf-8"
    )
    deployment = tmp_path / "deployment.json"
    deployment.write_text(
        json.dumps(
            {
                "aggregate_throughput_samples_per_second": 1_200_000.0,
                "slowest_trace_throughput_samples_per_second": 950_000.0,
            }
        ),
        encoding="utf-8",
    )
    return root, protocol, deployment


def test_analyzer_computes_gates_from_synthetic_directory_fixture(tmp_path: Path) -> None:
    root, protocol, deployment = _fixture(tmp_path)
    result = analyze_benchmark(
        root,
        protocol,
        bootstrap_resamples=200,
        bootstrap_seed=123,
        deployment_timing_json=deployment,
    )
    assert result["macro_f1"]["classical_sdo"] == 0.0
    assert result["macro_f1"]["full_sdo_unroll"] == 1.0
    assert result["paired_bootstrap"]["lower"] == 1.0
    assert result["timing"]["speed_ratios"]["controlled_inference_classical_over_unrolled"] == 40.0
    assert result["methods"]["full_sdo_unroll"]["nominal"]["rate_head_or_native_error_percent"] == 0.0
    assert all(gate["pass"] is True for gate in result["gates"].values())
    assert result["overall_verdict"] == "PASS"

    output = tmp_path / "analysis"
    json_path, markdown_path = write_reports(result, output)
    assert json_path.is_file() and markdown_path.is_file()
    assert "Verdict: PASS" in markdown_path.read_text(encoding="utf-8")


def test_analyzer_fails_closed_when_manifested_prediction_changes(tmp_path: Path) -> None:
    root, protocol, _ = _fixture(tmp_path)
    target = root / "raw_predictions" / "synthetic_test_nominal_classical_sdo.npz"
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(AnalysisError, match="artifact (size|hash) mismatch"):
        analyze_benchmark(root, protocol, bootstrap_resamples=200, bootstrap_seed=1)
