#!/usr/bin/env python3
"""Create controlled-benchmark figures exclusively from saved artifacts.

The input directory must be an output of the controlled benchmark runner.
Performance values come from ``evaluation_summary.csv``; gate markers come
from the frozen protocol; valid controlled timing comes from the corrective
one-warm-up, one-thread audit; and deployment timing comes from its hash-bound
JSON report.  No numerical result or gate value is embedded in this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
})
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ("full_sdo_unroll", "classical_sdo")
METHOD_LABELS = {
    "full_sdo_unroll": "Unrolled-SDO",
    "classical_sdo": "Classical SDO",
}
METHOD_COLORS = {
    "full_sdo_unroll": "#176B87",
    "classical_sdo": "#B8B8B8",
}
METHOD_HATCHES = {
    "full_sdo_unroll": "",
    "classical_sdo": "///",
}
REGIME_ORDER = ("nominal", "noise", "shape_mismatch", "pile_up")
REGIME_LABELS = {
    "nominal": "Nominal",
    "noise": "Elevated noise",
    "shape_mismatch": "Shape mismatch",
    "pile_up": "Severe pile-up",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument(
        "--deployment-json",
        type=Path,
        required=True,
        help="independent long-trace deployment timing report",
    )
    parser.add_argument(
        "--protocol-md",
        type=Path,
        default=None,
        help="frozen v3 protocol; defaults to EVALUATION_DIR/../CONTROLLED_BENCHMARK_PROTOCOL_V3.md",
    )
    parser.add_argument(
        "--corrective-timing-json",
        type=Path,
        required=True,
        help="post-confirmation one-warm-up, one-thread controlled timing report",
    )
    parser.add_argument(
        "--corrective-protocol-md",
        type=Path,
        default=None,
        help="corrective timing protocol; defaults to EVALUATION_DIR/../CORRECTIVE_TIMING_PROTOCOL.md",
    )
    parser.add_argument(
        "--corrected-audit-json",
        type=Path,
        default=None,
        help="corrected v3 verdict; defaults to EVALUATION_DIR/../CORRECTED_VERDICT_AUDIT.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="figure destination; defaults to EVALUATION_DIR/figures",
    )
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_summary(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"evaluation summary not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("evaluation summary is empty")
    return rows


def read_deployment(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"deployment report not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or str(payload.get("status", "")).upper() != "PASS":
        raise ValueError("deployment report is absent or did not pass")
    checks = payload.get("hash_checks")
    if not isinstance(checks, list) or not checks or not all(
        isinstance(item, dict) and item.get("matches") is True for item in checks
    ):
        raise ValueError("deployment report hash checks are incomplete")
    try:
        combined = payload["benchmark"]["aggregate"]["combined"]
        timing_boundary = payload["benchmark"]["timing_contract"]["combined"]
        aggregate = float(combined["aggregate_throughput_samples_per_second"])
        slowest = float(combined["slowest_trace"]["throughput_samples_per_second"])
        peak_memory = float(
            payload["benchmark"]["aggregate"]["memory"]["maximum_peak_python_traced_bytes"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("deployment report lacks required throughput or memory fields") from exc
    if "infer_numpy" not in str(timing_boundary) or "find_events" not in str(timing_boundary):
        raise ValueError("deployment throughput is not explicitly inference plus extraction")
    if not all(math.isfinite(value) and value > 0 for value in (aggregate, slowest, peak_memory)):
        raise ValueError("deployment report contains invalid throughput or memory values")
    return {
        "aggregate_throughput_samples_per_second": aggregate,
        "slowest_trace_throughput_samples_per_second": slowest,
        "peak_python_traced_bytes": peak_memory,
        "timing_boundary": str(timing_boundary),
    }


def read_protocol(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"frozen protocol not found: {path}")
    text = path.read_text(encoding="utf-8")
    f1_match = re.search(
        r"Unrolled F1 is at least\s+([0-9.]+) nominal,\s*([0-9.]+) elevated noise,\s*"
        r"([0-9.]+) shape\s+mismatch, and\s*([0-9.]+) severe pile-up",
        text,
        flags=re.IGNORECASE,
    )
    deployment_match = re.search(
        r"aggregate\s+Unrolled throughput is at least\s+([0-9.]+) MSamples/s and the "
        r"slowest trace is\s+at\s+least\s+([0-9.]+) MSamples/s",
        text,
        flags=re.IGNORECASE,
    )
    if f1_match is None or deployment_match is None:
        raise ValueError("could not parse frozen F1/deployment gates from protocol")
    f1_values = [float(value) for value in f1_match.groups()]
    return {
        "f1_by_regime": dict(zip(REGIME_ORDER, f1_values, strict=True)),
        "deployment_aggregate_minimum_samples_per_second": (
            float(deployment_match.group(1)) * 1e6
        ),
        "deployment_slowest_trace_minimum_samples_per_second": (
            float(deployment_match.group(2)) * 1e6
        ),
    }


def read_corrective_timing(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"corrective timing report not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "corrective_controlled_timing_v1.0":
        raise ValueError("unexpected corrective timing schema")
    contract = payload.get("contract", {})
    if (
        int(contract.get("warmup_runs_per_method_trace", -1)) != 1
        or int(contract.get("measured_repeats_per_method_trace", -1)) != 5
        or int(contract.get("native_threads", -1)) != 1
    ):
        raise ValueError("corrective timing does not satisfy the frozen 1/5/1 contract")
    if payload.get("frozen_equivalence", {}).get("status") != "PASS":
        raise ValueError("corrective timing did not verify frozen output equivalence")
    aggregate = payload.get("aggregate", {})
    throughputs: dict[str, float] = {}
    for method in METHOD_ORDER:
        try:
            value = float(aggregate[method]["throughput_samples_per_second"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"corrective timing lacks throughput for {method}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid corrective throughput for {method}")
        throughputs[method] = value
    ratio = throughputs["full_sdo_unroll"] / throughputs["classical_sdo"]
    reported_ratio = float(payload.get("gate", {}).get("classical_over_unrolled_ratio", math.nan))
    if not math.isclose(ratio, reported_ratio, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("corrective timing ratio disagrees with aggregate throughputs")
    return {
        "throughput_by_method": throughputs,
        "classical_over_unrolled_ratio": reported_ratio,
        "minimum_ratio": float(payload.get("gate", {}).get("minimum_ratio", math.nan)),
        "gate_pass": bool(payload.get("gate", {}).get("pass")),
        "timing_boundary": str(contract.get("timing_boundary", "")),
    }


def read_corrected_audit(path: Path, corrective: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"corrected verdict audit not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_gates = {
        "gate_1_macro_f1",
        "gate_2_regime_f1_and_pile_recall",
        "gate_3_calibrated_rate_head",
        "gate_4_controlled_inference_speed",
        "gate_5_deployment_throughput",
        "gate_6_integrity_and_frozen_evidence",
    }
    gates = payload.get("gates")
    if not isinstance(gates, dict) or set(gates) != required_gates:
        raise ValueError("corrected audit does not contain the exact six-gate schema")
    if payload.get("overall_status") != "FAIL" or int(payload.get("gates_total", -1)) != 6:
        raise ValueError("corrected audit must preserve the failed six-gate v3 verdict")
    gate4 = gates["gate_4_controlled_inference_speed"]
    gate6 = gates["gate_6_integrity_and_frozen_evidence"]
    required_gate4 = {
        "classical_over_unrolled_ratio",
        "minimum_ratio",
        "pass",
        "status",
        "evidence",
    }
    required_gate6 = {"pass", "status", "protocol_issues"}
    if not required_gate4.issubset(gate4) or not required_gate6.issubset(gate6):
        raise ValueError("corrected audit omits required gate-4 or gate-6 fields")
    if not gate4.get("evidence"):
        raise ValueError("corrected audit gate 4 lacks evidence")
    if gate6.get("pass") is not False or str(gate6.get("status", "")).upper() != "FAIL":
        raise ValueError("corrected audit must mark the integrity gate failed")
    protocol_issues = gate6.get("protocol_issues", [])
    if isinstance(protocol_issues, str):
        protocol_issues = [protocol_issues]
    if not protocol_issues:
        raise ValueError("corrected audit gate 6 lacks protocol issues")
    issues = " ".join(str(item) for item in protocol_issues)
    defect = str(payload.get("audit_defect", ""))
    defect_text = f"{defect} {issues}".lower()
    if not all(token in defect_text for token in ("warm", "thread", "none", "one")):
        raise ValueError("corrected audit does not disclose warm-up/thread and none/one defects")
    audit_ratio = float(gate4.get("classical_over_unrolled_ratio", math.nan))
    if not math.isclose(
        audit_ratio,
        float(corrective["classical_over_unrolled_ratio"]),
        rel_tol=1e-9,
        abs_tol=0.0,
    ):
        raise ValueError("corrected-audit gate-4 ratio disagrees with corrective timing")
    if bool(gate4.get("pass")) != bool(corrective["gate_pass"]):
        raise ValueError("corrected-audit gate-4 status disagrees with corrective timing")
    expected_gate4_status = "PASS" if bool(gate4.get("pass")) else "FAIL"
    if str(gate4.get("status", "")).upper() != expected_gate4_status:
        raise ValueError("corrected-audit gate-4 status label disagrees with its boolean")
    if not math.isclose(
        float(gate4.get("minimum_ratio", math.nan)),
        float(corrective["minimum_ratio"]),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ValueError("corrected-audit gate-4 minimum disagrees with corrective timing")
    computed_passes = sum(gate.get("pass") is True for gate in gates.values())
    if int(payload.get("gates_passed", -1)) != computed_passes:
        raise ValueError("corrected-audit pass count disagrees with its gate records")
    return payload


def verify_evaluation_manifest(evaluation: Path) -> Path:
    manifest_path = evaluation / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"evaluation artifact manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts")
    if not isinstance(entries, list) or not entries:
        raise ValueError("evaluation artifact manifest is empty or invalid")
    for entry in entries:
        path = evaluation / entry["path"]
        if not path.is_file() or path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"evaluation artifact missing or size changed: {path}")
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"evaluation artifact checksum changed: {path}")
    return manifest_path


def number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def ordered_methods(rows: Sequence[dict[str, str]]) -> list[str]:
    available = {row["method"] for row in rows}
    preferred = [method for method in METHOD_ORDER if method in available]
    return preferred + sorted(available.difference(preferred))


def save_figure(fig: plt.Figure, stem: Path, dpi: int) -> list[Path]:
    outputs: list[Path] = []
    for suffix in (".png", ".pdf"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(fig)
    return outputs


def plot_performance_by_regime(
    rows: Sequence[dict[str, str]],
    output: Path,
    dpi: int,
    f1_gates: dict[str, float],
) -> tuple[list[Path], list[dict[str, Any]]]:
    selected = [
        row
        for row in rows
        if row.get("dataset") == "synthetic"
        and row.get("split") == "test"
        and row.get("regime") in REGIME_ORDER
    ]
    if not selected:
        raise ValueError("no synthetic test-regime rows in evaluation_summary.csv")
    methods = ordered_methods(selected)
    lookup = {(row["regime"], row["method"]): row for row in selected}
    metrics = (
        ("f1", "Event F1", (0.0, 1.03)),
        (
            "energy_mape_percent",
            "Matched-event energy MAPE (%)\n(conditional; log scale)",
            None,
        ),
        ("rate_error_percent", "Event-count error (%)", None),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    x = np.arange(len(REGIME_ORDER), dtype=np.float64)
    width = 0.78 / max(len(methods), 1)
    figure_data: list[dict[str, Any]] = []
    for axis, (metric, ylabel, limits) in zip(axes, metrics, strict=True):
        for method_index, method in enumerate(methods):
            values = np.asarray(
                [number(lookup.get((regime, method), {}), metric) for regime in REGIME_ORDER],
                dtype=np.float64,
            )
            offset = (method_index - (len(methods) - 1) / 2.0) * width
            axis.bar(
                x + offset,
                values,
                width=width,
                color=METHOD_COLORS.get(method, "#777777"),
                label=METHOD_LABELS.get(method, method),
                edgecolor="#333333",
                linewidth=0.5,
                hatch=METHOD_HATCHES.get(method, ""),
            )
            for regime, value in zip(REGIME_ORDER, values, strict=True):
                figure_data.append(
                    {
                        "panel_metric": metric,
                        "regime": regime,
                        "method": method,
                        "value": value,
                        "value_source": "evaluation_summary.csv",
                        "energy_match_coverage": number(
                            lookup.get((regime, method), {}), "energy_match_coverage"
                        ),
                    }
                )
        axis.set_xticks(x, [REGIME_LABELS[item] for item in REGIME_ORDER], rotation=24, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)
        if metric == "energy_mape_percent":
            axis.set_yscale("log")
            axis.set_ylim(top=1000.0)
        if limits is not None:
            axis.set_ylim(*limits)
        if metric == "f1":
            gate_values = np.asarray(
                [f1_gates[regime] for regime in REGIME_ORDER], dtype=np.float64
            )
            axis.scatter(
                x,
                gate_values,
                marker="_",
                s=145,
                linewidths=2.0,
                color="#A61B1B",
                label="Predeclared Unrolled gate",
                zorder=5,
            )
            for regime, value in zip(REGIME_ORDER, gate_values, strict=True):
                figure_data.append(
                    {
                        "panel_metric": "f1_gate",
                        "regime": regime,
                        "method": "full_sdo_unroll",
                        "value": value,
                        "value_source": "CONTROLLED_BENCHMARK_PROTOCOL_V3.md",
                        "energy_match_coverage": float("nan"),
                    }
                )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Frozen v3 comparison on independent synthetic test traces", fontsize=15, y=0.99)
    fig.legend(handles, labels, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=11,
               loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=len(labels))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    return save_figure(fig, output / "performance_by_regime", dpi), figure_data


def plot_runtime_accuracy(
    rows: Sequence[dict[str, str]],
    output: Path,
    dpi: int,
    corrective_timing: dict[str, Any],
    deployment: dict[str, Any],
    deployment_boundary_samples_per_second: float,
) -> tuple[list[Path], list[dict[str, Any]]]:
    selected = [
        row
        for row in rows
        if row.get("dataset") == "synthetic"
        and row.get("split") == "test"
        and row.get("regime") == "overall"
    ]
    if not selected:
        raise ValueError("no synthetic test-overall rows in evaluation_summary.csv")
    if deployment is None:
        fig, axis = plt.subplots(figsize=(5.8, 4.4), constrained_layout=True)
        axes = [axis]
    else:
        fig, axes_array = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
        axes = list(axes_array)
        axis = axes[0]
    figure_data: list[dict[str, Any]] = []
    regime_rows = [
        row
        for row in rows
        if row.get("dataset") == "synthetic"
        and row.get("split") == "test"
        and row.get("regime") in REGIME_ORDER
    ]
    for row in selected:
        method = row["method"]
        if method not in corrective_timing["throughput_by_method"]:
            raise ValueError(f"corrective timing lacks method {method}")
        throughput = float(corrective_timing["throughput_by_method"][method])
        method_f1 = [number(item, "f1") for item in regime_rows if item.get("method") == method]
        if len(method_f1) != len(REGIME_ORDER) or not all(math.isfinite(value) for value in method_f1):
            raise ValueError(f"cannot compute four-regime macro-F1 for {method}")
        f1 = float(np.mean(method_f1))
        axis.scatter(
            throughput,
            f1,
            s=85,
            color=METHOD_COLORS.get(method, "#777777"),
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axis.annotate(
            METHOD_LABELS.get(method, method),
            (throughput, f1),
            xytext=(-8, 5) if method == "full_sdo_unroll" else (6, 5),
            textcoords="offset points",
            fontsize=10.5,
            ha="right" if method == "full_sdo_unroll" else "left",
        )
        figure_data.append(
            {
                "method": method,
                "throughput_samples_per_second": throughput,
                "f1": f1,
                "f1_source": "evaluation_summary.csv",
                "timing_source": "corrective_controlled_timing_one_warmup_one_thread",
                "timing_boundary": corrective_timing["timing_boundary"],
            }
        )
    axis.set_xscale("log")
    axis.set_xlim(left=max(min(item["throughput_samples_per_second"] for item in figure_data) * 0.65, 1.0))
    axis.set_ylim(0.0, 1.03)
    axis.set_xlim(right=max(item["throughput_samples_per_second"] for item in figure_data) * 3.0)
    axis.set_xlabel("Method-core inference throughput\n(samples s$^{-1}$, log scale)")
    axis.set_ylabel("Four-regime macro event F1")
    axis.grid(color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    axis.set_title("Corrective controlled timing")
    if deployment is not None:
        deployment_axis = axes[1]
        aggregate = float(deployment["aggregate_throughput_samples_per_second"]) / 1e6
        slowest = float(deployment["slowest_trace_throughput_samples_per_second"]) / 1e6
        boundary = float(deployment_boundary_samples_per_second) / 1e6
        deployment_axis.barh(
            ["Aggregate", "Slowest trace median"],
            [aggregate, slowest],
            color=[METHOD_COLORS["full_sdo_unroll"], "#7AA6B5"],
            edgecolor="#333333",
            linewidth=0.6,
        )
        deployment_axis.axvline(
            boundary,
            color="#A61B1B",
            linestyle="--",
            linewidth=1.4,
            label=f"{boundary:g}-MSample/s boundary",
        )
        deployment_axis.set_xlabel("Inference + extraction throughput\n(MSamples s$^{-1}$)")
        deployment_axis.set_title("Eight 500,000-sample traces")
        deployment_axis.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.8)
        deployment_axis.set_axisbelow(True)
        deployment_axis.set_ylim(-0.62, 1.62)
        deployment_axis.text(
            boundary,
            1.50,
            f"{boundary:g}-MSample/s boundary",
            ha="center",
            va="bottom",
            color="#A61B1B",
            fontsize=9.5,
        )
        right = max(aggregate, slowest, boundary) * 1.22
        deployment_axis.set_xlim(0.0, right)
        for index, value in enumerate((aggregate, slowest)):
            deployment_axis.text(value + right * 0.015, index, f"{value:.3f}", va="center")
        figure_data.extend(
            [
            {
                "method": "deployment_aggregate_gate",
                "throughput_samples_per_second": boundary * 1e6,
                "f1": float("nan"),
                "timing_source": "CONTROLLED_BENCHMARK_PROTOCOL_V3.md",
                "timing_boundary": "predeclared aggregate deployment gate",
            },
            {
                "method": "full_sdo_unroll_deployment_aggregate",
                    "throughput_samples_per_second": aggregate * 1e6,
                    "f1": float("nan"),
                    "timing_source": "deployment_combined_inference_plus_extraction",
                    "timing_boundary": deployment["timing_boundary"],
                },
                {
                    "method": "full_sdo_unroll_deployment_slowest_trace_median",
                    "throughput_samples_per_second": slowest * 1e6,
                    "f1": float("nan"),
                    "timing_source": "deployment_combined_inference_plus_extraction",
                    "timing_boundary": deployment["timing_boundary"],
                },
            ]
        )
    return save_figure(fig, output / "runtime_accuracy", dpi), figure_data


def _load_raw_score(path: Path) -> tuple[np.lib.npyio.NpzFile, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    score = data["code"] if bool(data["score_equals_code"]) else data["score"]
    return data, score


def plot_example_trace(
    evaluation: Path,
    output: Path,
    dpi: int,
) -> tuple[list[Path], list[dict[str, Any]], list[Path]]:
    input_path = evaluation / "inputs" / "synthetic_test_nominal.npz"
    if not input_path.is_file():
        raise FileNotFoundError(f"nominal test inputs not found: {input_path}")
    inputs = np.load(input_path, allow_pickle=False)
    counts = np.asarray(inputs["truth_count"], dtype=np.int64)
    candidates = np.flatnonzero(counts > 0)
    trace_index = int(candidates[0]) if candidates.size else 0
    trace_id = str(inputs["trace_ids"][trace_index])
    signal = np.asarray(inputs["signal"][trace_index], dtype=np.float64)
    truth_positions = np.asarray(
        inputs["truth_positions"][trace_index, : counts[trace_index]], dtype=np.int64
    )

    raw_paths = {
        method: evaluation / "raw_predictions" / f"synthetic_test_nominal_{method}.npz"
        for method in METHOD_ORDER
    }
    missing = [path for path in raw_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"raw prediction file not found: {missing[0]}")
    fig, axes = plt.subplots(
        1 + len(METHOD_ORDER),
        1,
        figsize=(10.5, 5.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.25] + [1.0] * len(METHOD_ORDER)},
    )
    axes[0].plot(signal, color="#303030", linewidth=0.8)
    for position in truth_positions:
        axes[0].axvline(position, color="#0B3C49", linestyle="--", linewidth=1.4, alpha=0.95)
    axes[0].set_ylabel("Scaled trace")
    axes[0].set_title("First nonempty nominal v3 test trace in saved order")
    figure_data: list[dict[str, Any]] = [
        {"trace_id": trace_id, "trace_index": trace_index, "truth_events": int(counts[trace_index])}
    ]
    source_paths = [input_path]
    for axis, method in zip(axes[1:], METHOD_ORDER, strict=True):
        raw, scores = _load_raw_score(raw_paths[method])
        source_paths.append(raw_paths[method])
        trace_ids = [str(item) for item in raw["trace_ids"]]
        if trace_id not in trace_ids:
            raise ValueError(f"trace {trace_id} absent from {raw_paths[method]}")
        raw_index = trace_ids.index(trace_id)
        score = np.asarray(scores[raw_index], dtype=np.float64)
        maximum = float(np.max(score))
        normalised = score / maximum if maximum > 0 else score
        predicted_count = int(raw["predicted_count"][raw_index])
        predicted = np.asarray(
            raw["predicted_positions"][raw_index, :predicted_count], dtype=np.int64
        )
        axis.plot(normalised, color=METHOD_COLORS[method], linewidth=0.8)
        if predicted.size:
            axis.scatter(
                predicted,
                normalised[predicted],
                color="#C1121F",
                marker="v",
                s=22,
                zorder=3,
                label="Frozen-threshold detections",
            )
        for position in truth_positions:
            axis.axvline(position, color="#0B3C49", linestyle="--", linewidth=1.1, alpha=0.7)
        axis.set_ylabel(METHOD_LABELS[method] + "\nscore / max")
        figure_data.append(
            {"trace_id": trace_id, "method": method, "predicted_events": predicted_count}
        )
        raw.close()
    axes[-1].set_xlabel("Sample index")
    for axis in axes:
        axis.grid(color="#E3E3E3", linewidth=0.6, alpha=0.75)
        axis.set_axisbelow(True)
    inputs.close()
    return save_figure(fig, output / "example_trace_recovery", dpi), figure_data, source_paths


def write_figure_data(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    evaluation = args.evaluation_dir.expanduser().resolve()
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else evaluation / "figures"
    )
    output.mkdir(parents=True, exist_ok=True)
    evaluation_manifest = verify_evaluation_manifest(evaluation)
    summary_path = evaluation / "evaluation_summary.csv"
    rows = read_summary(summary_path)
    protocol_path = (
        args.protocol_md.expanduser().resolve()
        if args.protocol_md is not None
        else evaluation.parent / "CONTROLLED_BENCHMARK_PROTOCOL_V3.md"
    )
    corrective_protocol_path = (
        args.corrective_protocol_md.expanduser().resolve()
        if args.corrective_protocol_md is not None
        else evaluation.parent / "CORRECTIVE_TIMING_PROTOCOL.md"
    )
    corrected_audit_path = (
        args.corrected_audit_json.expanduser().resolve()
        if args.corrected_audit_json is not None
        else evaluation.parent / "CORRECTED_VERDICT_AUDIT.json"
    )
    corrective_timing_path = args.corrective_timing_json.expanduser().resolve()
    deployment_path = args.deployment_json.expanduser().resolve()
    protocol = read_protocol(protocol_path)
    corrective_timing = read_corrective_timing(corrective_timing_path)
    corrected_audit = read_corrected_audit(corrected_audit_path, corrective_timing)
    deployment = read_deployment(deployment_path)
    if not corrective_protocol_path.is_file():
        raise FileNotFoundError(f"corrective timing protocol not found: {corrective_protocol_path}")

    produced: list[Path] = []
    source_paths: list[Path] = [
        evaluation_manifest,
        summary_path,
        protocol_path,
        corrective_protocol_path,
        corrective_timing_path,
        corrected_audit_path,
        deployment_path,
    ]
    figure_data: list[dict[str, Any]] = []
    paths, data = plot_performance_by_regime(
        rows, output, args.dpi, protocol["f1_by_regime"]
    )
    produced.extend(paths)
    figure_data.extend({"figure": "performance_by_regime", **row} for row in data)
    paths, data = plot_runtime_accuracy(
        rows,
        output,
        args.dpi,
        corrective_timing,
        deployment,
        protocol["deployment_aggregate_minimum_samples_per_second"],
    )
    produced.extend(paths)
    figure_data.extend({"figure": "runtime_accuracy", **row} for row in data)
    paths, data, sources = plot_example_trace(evaluation, output, args.dpi)
    produced.extend(paths)
    source_paths.extend(sources)
    figure_data.extend({"figure": "example_trace_recovery", **row} for row in data)

    data_path = output / "figure_data.csv"
    write_figure_data(data_path, figure_data)
    produced.append(data_path)
    manifest = {
        "result_values_embedded_in_script": False,
        "protocol_gate_values_embedded_in_script": False,
        "corrected_verdict": {
            "overall_status": corrected_audit["overall_status"],
            "gates_passed": corrected_audit["gates_passed"],
            "gates_total": corrected_audit["gates_total"],
            "integrity_gate": corrected_audit["gates"][
                "gate_6_integrity_and_frozen_evidence"
            ]["status"],
        },
        "figure_semantics": {
            "performance_by_regime": (
                "bars are evaluation_summary.csv values; red F1 markers are parsed from "
                "the frozen v3 protocol"
            ),
            "runtime_accuracy_left": (
                "macro-F1 is recomputed from evaluation_summary.csv; throughput is from the "
                "separate corrective one-warm-up, five-repeat, one-thread method-core audit; "
                "the classical and Unrolled timers retain method-specific boundaries"
            ),
            "runtime_accuracy_right": (
                "deployment bars are combined infer_numpy plus find_events throughput; "
                "the lower bar is the slowest per-trace median, not the slowest repeat"
            ),
        },
        "source_artifacts": [
            {"path": str(path), "sha256": sha256_file(path)} for path in sorted(set(source_paths))
        ],
        "generated_artifacts": [
            {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in produced
        ],
    }
    manifest_path = output / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"saved figures derived from controlled benchmark artifacts to {output}")


if __name__ == "__main__":
    main()
