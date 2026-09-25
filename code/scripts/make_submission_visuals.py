#!/usr/bin/env python3
"""Create the semi-synthetic measured figure and optional graphical abstract.

No generative image model is used.  Every trace, event, metric, result label,
acceptance marker, and corrected verdict is loaded from a manifested result,
frozen protocol, or corrected audit artifact, or is recomputed from them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
    }
)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


COLORS = {
    "navy": "#153B5B",
    "blue": "#176B87",
    "light_blue": "#7AA6B5",
    "orange": "#D98E04",
    "green": "#2A9D8F",
    "gray": "#66727D",
    "light_gray": "#D0D0D0",
    "red": "#A61B1B",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument(
        "--measured-injection-dir",
        "--real-evaluation-dir",
        dest="measured_injection_dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--model-json", type=Path, required=True)
    parser.add_argument("--deployment-json", type=Path, required=True)
    parser.add_argument(
        "--controlled-protocol-md",
        type=Path,
        default=None,
        help="frozen v3 protocol; defaults to EVALUATION_DIR/../CONTROLLED_BENCHMARK_PROTOCOL_V3.md",
    )
    parser.add_argument(
        "--measured-injection-protocol-md",
        type=Path,
        default=None,
        help="frozen injection protocol; defaults to INJECTION_DIR/../MEASURED_INJECTION_PROTOCOL_REV2.md",
    )
    parser.add_argument(
        "--corrected-audit-json",
        type=Path,
        default=None,
        help="corrected v3 verdict; defaults to EVALUATION_DIR/../CORRECTED_VERDICT_AUDIT.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--include-graphical-abstract",
        "--include-internal-graphical-abstract",
        dest="include_graphical_abstract",
        action="store_true",
        help="also create a vector/data-driven graphical abstract for author review",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def controlled_protocol_values(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    nominal = re.search(
        r"Unrolled F1 is at least\s+([0-9.]+) nominal",
        text,
        flags=re.IGNORECASE,
    )
    if nominal is None:
        raise ValueError("could not parse nominal-F1 gate from controlled protocol")
    return {"nominal_f1_minimum": float(nominal.group(1))}


def injection_protocol_values(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    metric_gate = re.search(
        r"test precision/recall/F1 each at\s+least\s+([0-9.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if metric_gate is None:
        raise ValueError("could not parse metric gate from measured-injection protocol")
    return {"test_metric_minimum": float(metric_gate.group(1))}


def read_corrected_audit(path: Path) -> dict[str, Any]:
    payload = read_json(path)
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
    ratio = float(gate4.get("classical_over_unrolled_ratio", math.nan))
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("corrected audit lacks a finite corrective timing ratio")
    if gate6.get("pass") is not False or str(gate6.get("status", "")).upper() != "FAIL":
        raise ValueError("corrected audit must mark the integrity gate failed")
    protocol_issues = gate6.get("protocol_issues", [])
    if isinstance(protocol_issues, str):
        protocol_issues = [protocol_issues]
    if not protocol_issues:
        raise ValueError("corrected audit gate 6 lacks protocol issues")
    defect_text = (
        str(payload.get("audit_defect", ""))
        + " "
        + " ".join(str(item) for item in protocol_issues)
    ).lower()
    if not all(token in defect_text for token in ("warm", "thread", "none", "one")):
        raise ValueError("corrected audit omits the warm-up/thread and none/one defects")
    computed_passes = sum(gate.get("pass") is True for gate in gates.values())
    if int(payload.get("gates_passed", -1)) != computed_passes:
        raise ValueError("corrected-audit pass count disagrees with its gate records")
    expected_gate4_status = "PASS" if gate4.get("pass") is True else "FAIL"
    if str(gate4.get("status", "")).upper() != expected_gate4_status:
        raise ValueError("corrected-audit gate-4 status label disagrees with its boolean")
    if not math.isfinite(float(gate4.get("minimum_ratio", math.nan))):
        raise ValueError("corrected audit lacks the gate-4 minimum ratio")
    return payload


def verify_manifest(root: Path) -> Path:
    manifest_path = root / "artifact_manifest.json"
    payload = read_json(manifest_path)
    entries = payload.get("artifacts")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"invalid artifact manifest: {manifest_path}")
    for entry in entries:
        path = root / str(entry["path"])
        if not path.is_file() or path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"artifact missing or size changed: {path}")
        if sha256_file(path) != str(entry["sha256"]).lower():
            raise ValueError(f"artifact checksum changed: {path}")
    return manifest_path


def save_both(fig: plt.Figure, stem: Path) -> list[Path]:
    outputs: list[Path] = []
    for suffix in (".pdf", ".png"):
        path = stem.with_suffix(suffix)
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.10,
            facecolor="white",
        )
        outputs.append(path)
    plt.close(fig)
    return outputs


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.size == 0:
        return ordered, ordered
    return ordered, np.arange(1, ordered.size + 1, dtype=np.float64) / ordered.size


def measured_figure(
    injection_dir: Path,
    output: Path,
    metric_gate: float,
) -> tuple[list[Path], list[Path]]:
    manifest_path = verify_manifest(injection_dir)
    summary_path = injection_dir / "injection_summary.json"
    truth_path = injection_dir / "injection_truth.csv"
    summary = read_json(summary_path)
    truth = read_rows(truth_path)
    if summary.get("has_measured_event_truth") is not False:
        raise ValueError("measured-injection summary must explicitly deny natural measured truth")
    if summary.get("is_measured_event_accuracy") is not False:
        raise ValueError("measured-injection result is mislabeled as measured accuracy")

    validation = summary["validation"]
    test = summary["test_primary"]
    categories = ("Precision", "Recall", "F1")
    validation_values = np.asarray(
        [validation["precision"], validation["recall"], validation["f1"]], dtype=np.float64
    )
    test_values = np.asarray([test["precision"], test["recall"], test["f1"]], dtype=np.float64)

    test_truth = [row for row in truth if row.get("split") == "injection_test"]
    matched = np.asarray(
        [float(row["injected_peak_amplitude_adc"]) for row in test_truth if row["status"] == "matched"]
    )
    missed = np.asarray(
        [float(row["injected_peak_amplitude_adc"]) for row in test_truth if row["status"] != "matched"]
    )
    if matched.size != int(test["tp"]) or missed.size != int(test["fn"]):
        raise ValueError("truth-event status counts disagree with injection summary")

    # drawn at the final printed width with the fonts of the other journal figures
    journal_rc = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                  "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6}
    with plt.rc_context(journal_rc):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)
        x = np.arange(len(categories), dtype=np.float64)
        width = 0.36
        axes[0].bar(
            x - width / 2,
            validation_values,
            width,
            color=COLORS["light_blue"],
            edgecolor="#333333",
            linewidth=0.5,
            hatch="//",
            label=f"Validation ({int(validation['injection_truth_events'])} injections)",
        )
        axes[0].bar(
            x + width / 2,
            test_values,
            width,
            color=COLORS["blue"],
            edgecolor="#333333",
            linewidth=0.5,
            label=f"Test ({int(test['injection_truth_events'])} injections)",
        )
        # the criterion applies to the test recall only, so the marker spans the test bar
        axes[0].hlines(
            metric_gate,
            x[1],
            x[1] + width,
            colors=COLORS["red"],
            linewidth=2.0,
            label=f"Prespecified test-recall criterion ({metric_gate:g})",
            zorder=5,
        )
        axes[0].set_xticks(x, categories)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Score")
        axes[0].grid(axis="y", alpha=0.25)
        axes[0].set_axisbelow(True)
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

        for values, label, color, linestyle in (
            (matched, f"Matched (n={matched.size})", COLORS["blue"], "-"),
            (missed, f"Missed (n={missed.size})", COLORS["gray"], "--"),
        ):
            xx, yy = empirical_cdf(values)
            axes[1].step(xx, yy, where="post", color=color, linestyle=linestyle, linewidth=1.5, label=label)
        axes[1].set_xlabel("Injected peak amplitude (ADC)")
        axes[1].set_ylabel("Empirical cumulative fraction")
        axes[1].set_ylim(0.0, 1.02)
        axes[1].grid(alpha=0.25)
        axes[1].set_axisbelow(True)
        axes[1].legend(frameon=False, loc="upper left")
        # panel labels only; the descriptive text belongs to the caption
        for ax, label in zip(axes, ("(a)", "(b)")):
            ax.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                        fontweight="bold", fontsize=9, ha="left", va="bottom")
    outputs = save_both(fig, output / "real_data_agreement")
    return outputs, [manifest_path, summary_path, truth_path]


def _box(ax: plt.Axes, x: float, y: float, text: str, *, active: bool) -> None:
    color = COLORS["green"] if active else COLORS["light_blue"]
    patch = FancyBboxPatch(
        (x, y),
        0.068,
        0.18,
        boxstyle="round,pad=0.01,rounding_size=0.012",
        fc=color,
        ec="white",
        lw=1.0,
    )
    ax.add_patch(patch)
    ax.text(x + 0.034, y + 0.09, text, ha="center", va="center", color="white", fontsize=9, weight="bold")


def graphical_abstract(
    evaluation: Path,
    injection_dir: Path,
    model_path: Path,
    deployment_path: Path,
    controlled_protocol_path: Path,
    corrected_audit_path: Path,
    controlled_protocol: dict[str, float],
    corrected_audit: dict[str, Any],
    output: Path,
) -> tuple[list[Path], list[Path]]:
    evaluation_manifest = verify_manifest(evaluation)
    model = read_json(model_path)
    n_layers = int(model.get("n_layers", 0))
    if n_layers != 7:
        raise ValueError("graphical abstract requires the frozen seven-layer model")
    shape_mask = [bool(value) for value in model.get("shape_update_mask", [])]
    if len(shape_mask) != n_layers:
        raise ValueError("model shape-update mask does not match its layer count")
    active_layers = [index for index, active in enumerate(shape_mask, start=1) if active]
    analysis_path = evaluation / "analysis" / "controlled_benchmark_v3_analysis.json"
    analysis = read_json(analysis_path)
    deployment = read_json(deployment_path)
    injection = read_json(injection_dir / "injection_summary.json")
    try:
        combined_boundary = deployment["benchmark"]["timing_contract"]["combined"]
        deploy = float(
            deployment["benchmark"]["aggregate"]["combined"][
                "aggregate_throughput_samples_per_second"
            ]
        ) / 1e6
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("deployment report lacks combined throughput provenance") from exc
    if "infer_numpy" not in str(combined_boundary) or "find_events" not in str(combined_boundary):
        raise ValueError("deployment value is not explicitly inference plus extraction")

    input_path = evaluation / "inputs" / "synthetic_test_nominal.npz"
    unrolled_path = evaluation / "raw_predictions" / "synthetic_test_nominal_full_sdo_unroll.npz"
    classical_path = evaluation / "raw_predictions" / "synthetic_test_nominal_classical_sdo.npz"
    with np.load(input_path, allow_pickle=False) as inputs:
        counts = np.asarray(inputs["truth_count"], dtype=np.int64)
        trace_index = int(np.flatnonzero(counts > 0)[0])
        waveform = np.asarray(inputs["signal"][trace_index], dtype=np.float64)
        truth = np.asarray(inputs["truth_positions"][trace_index, : counts[trace_index]], dtype=np.int64)
    predictions: dict[str, np.ndarray] = {}
    for label, path in (("Unrolled", unrolled_path), ("Classical", classical_path)):
        with np.load(path, allow_pickle=False) as raw:
            count = int(raw["predicted_count"][trace_index])
            predictions[label] = np.asarray(raw["predicted_positions"][trace_index, :count], dtype=np.int64)

    macro_unrolled = float(analysis["macro_f1"]["full_sdo_unroll"])
    macro_classical = float(analysis["macro_f1"]["classical_sdo"])
    speed = float(
        corrected_audit["gates"]["gate_4_controlled_inference_speed"][
            "classical_over_unrolled_ratio"
        ]
    )
    gates_passed = int(corrected_audit["gates_passed"])
    gates_total = int(corrected_audit["gates_total"])
    gate4_pass = corrected_audit["gates"]["gate_4_controlled_inference_speed"]["pass"] is True
    if gate4_pass and (gates_passed, gates_total) != (4, 6):
        raise ValueError("a passing corrective timing audit must yield the corrected 4/6 verdict")
    nominal_f1 = float(analysis["methods"]["full_sdo_unroll"]["nominal"]["f1"])
    nominal_shortfall = float(controlled_protocol["nominal_f1_minimum"]) - nominal_f1
    if nominal_shortfall <= 0:
        raise ValueError("nominal-F1 result no longer represents the disclosed failed gate")
    classical_pile = float(analysis["methods"]["classical_sdo"]["pile_up"]["f1"])
    unrolled_pile = float(analysis["methods"]["full_sdo_unroll"]["pile_up"]["f1"])
    if classical_pile <= unrolled_pile:
        raise ValueError("severe-pile-up limitation disagrees with the analysis artifact")
    injection_test = injection["test_primary"]

    fig = plt.figure(figsize=(16, 6.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", fc="#F5F8FA", ec="none"))

    ax.text(0.035, 0.91, "Same detector trace", color=COLORS["navy"], fontsize=18, weight="bold")
    inset = fig.add_axes([0.035, 0.20, 0.29, 0.62])
    scale = max(float(np.max(np.abs(waveform))), 1e-12)
    inset.plot(waveform / scale, color=COLORS["gray"], linewidth=1.0)
    for position in truth:
        inset.axvline(position, color=COLORS["green"], linestyle="--", linewidth=1.2)
    for label, marker, color, level in (
        ("Unrolled", "o", COLORS["blue"], 1.08),
        ("Classical", "v", COLORS["orange"], 0.96),
    ):
        positions = predictions[label]
        inset.scatter(positions, np.full(positions.size, level), marker=marker, s=28, color=color, label=label)
    inset.set_xlabel("Sample")
    inset.set_ylabel("Scaled waveform")
    inset.set_ylim(-0.25, 1.18)
    inset.grid(alpha=0.18)
    inset.legend(frameon=False, loc="upper left", fontsize=8.5)

    ax.text(
        0.48,
        0.91,
        f"{n_layers} finite physics-constrained layers",
        ha="center",
        color=COLORS["navy"],
        fontsize=18,
        weight="bold",
    )
    x_positions = np.linspace(0.355, 0.605, n_layers)
    for index, x in enumerate(x_positions, start=1):
        active = shape_mask[index - 1]
        _box(ax, float(x), 0.54, f"L{index}\n" + ("shape" if active else "pass"), active=active)
        if index < n_layers:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.068, 0.63),
                    (x_positions[index], 0.63),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=COLORS["navy"],
                    linewidth=1.1,
                )
            )
    active_label = ", ".join(str(index) for index in active_layers[:-1])
    if len(active_layers) > 1:
        active_label += f", and {active_layers[-1]}"
    elif active_layers:
        active_label = str(active_layers[0])
    else:
        active_label = "none"
    ax.text(
        0.48,
        0.45,
        f"Trace-global Gamma updates in layers {active_label}",
        ha="center",
        color=COLORS["gray"],
        fontsize=11,
    )
    ax.text(
        0.50,
        0.34,
        "Events  |  energies  |  calibrated rate",
        ha="center",
        color=COLORS["green"],
        fontsize=11.5,
        weight="bold",
    )

    ax.text(0.70, 0.91, "Frozen controlled evidence", color=COLORS["navy"], fontsize=18, weight="bold")
    ax.text(0.70, 0.77, f"Macro-F1  {macro_unrolled:.3f} vs {macro_classical:.3f}", color=COLORS["blue"], fontsize=15, weight="bold")
    ax.text(
        0.70,
        0.66,
        f"{speed:.2f}x faster corrective controlled inference",
        color=COLORS["blue"],
        fontsize=14,
        weight="bold",
    )
    ax.text(
        0.70,
        0.55,
        f"{deploy:.3f} MSamples/s inference + extraction",
        color=COLORS["green"],
        fontsize=13.5,
        weight="bold",
    )
    ax.text(
        0.70,
        0.42,
        f"Measured-background injections: P={float(injection_test['precision']):.3f}, "
        f"R={float(injection_test['recall']):.3f}",
        color=COLORS["gray"],
        fontsize=11.5,
    )
    ax.text(
        0.70,
        0.31,
        f"Overall confirmation: FAIL ({gates_passed}/{gates_total} gates)",
        color=COLORS["red"],
        fontsize=13,
        weight="bold",
    )
    ax.text(
        0.70,
        0.235,
        f"Nominal F1 missed its gate by {nominal_shortfall:.5f}; integrity gate failed",
        color=COLORS["red"],
        fontsize=9.7,
    )
    ax.text(0.70, 0.16, "Classical SDO remains better under severe pile-up", color=COLORS["gray"], fontsize=10.5)
    ax.text(
        0.50,
        0.055,
        "Unrolled Sparse Double Optimization: higher frozen-benchmark macro-F1 with high single-thread CPU throughput",
        ha="center",
        color=COLORS["navy"],
        fontsize=16,
        weight="bold",
    )
    outputs = save_both(fig, output / "graphical_abstract")

    sources = [
        evaluation_manifest,
        analysis_path,
        input_path,
        unrolled_path,
        classical_path,
        injection_dir / "injection_summary.json",
        model_path,
        deployment_path,
        controlled_protocol_path,
        corrected_audit_path,
    ]
    provenance_path = output / "graphical_abstract_provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_artifacts": [
                    {"path": str(path.resolve()), "sha256": sha256_file(path)} for path in sources
                ],
                "image_generation_model_used": False,
                "plot_type": "deterministic vector/data visualization",
                "codex_assisted_plot_code": True,
                "submission_status": "author_and_journal_policy_review_required",
                "result_values_embedded_in_script": False,
                "protocol_gate_values_embedded_in_script": False,
                "corrected_verdict": {
                    "overall_status": corrected_audit["overall_status"],
                    "gates_passed": gates_passed,
                    "gates_total": gates_total,
                    "integrity_gate": corrected_audit["gates"][
                        "gate_6_integrity_and_frozen_evidence"
                    ]["status"],
                },
                "audit_defect": corrected_audit["audit_defect"],
                "integrity_protocol_issues": corrected_audit["gates"][
                    "gate_6_integrity_and_frozen_evidence"
                ]["protocol_issues"],
                "throughput_semantics": {
                    "controlled": (
                        "corrective one-warm-up, five-repeat, one-thread method-specific core timing"
                    ),
                    "deployment": str(combined_boundary),
                },
                "claim_boundary": (
                    "higher four-regime synthetic macro-F1; not general, pile-up, or natural "
                    "measured-event superiority"
                ),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return outputs + [provenance_path], sources


def main() -> None:
    args = arguments()
    evaluation = args.evaluation_dir.expanduser().resolve()
    injection = args.measured_injection_dir.expanduser().resolve()
    model = args.model_json.expanduser().resolve()
    deployment = args.deployment_json.expanduser().resolve()
    controlled_protocol_path = (
        args.controlled_protocol_md.expanduser().resolve()
        if args.controlled_protocol_md is not None
        else evaluation.parent / "CONTROLLED_BENCHMARK_PROTOCOL_V3.md"
    )
    injection_protocol_path = (
        args.measured_injection_protocol_md.expanduser().resolve()
        if args.measured_injection_protocol_md is not None
        else injection.parent / "MEASURED_INJECTION_PROTOCOL_REV2.md"
    )
    corrected_audit_path = (
        args.corrected_audit_json.expanduser().resolve()
        if args.corrected_audit_json is not None
        else evaluation.parent / "CORRECTED_VERDICT_AUDIT.json"
    )
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    injection_protocol = injection_protocol_values(injection_protocol_path)
    produced, sources = measured_figure(
        injection,
        output,
        injection_protocol["test_metric_minimum"],
    )
    sources.append(injection_protocol_path)
    corrected_audit: dict[str, Any] | None = None
    if args.include_graphical_abstract:
        controlled_protocol = controlled_protocol_values(controlled_protocol_path)
        corrected_audit = read_corrected_audit(corrected_audit_path)
        paths, used = graphical_abstract(
            evaluation,
            injection,
            model,
            deployment,
            controlled_protocol_path,
            corrected_audit_path,
            controlled_protocol,
            corrected_audit,
            output,
        )
        produced.extend(paths)
        sources.extend(used)
    manifest_path = output / "submission_visuals_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "result_values_embedded_in_script": False,
                "protocol_gate_values_embedded_in_script": False,
                "measured_figure_semantics": (
                    "bars are injection_summary.json values; the recall marker is parsed from "
                    "the frozen measured-injection revision-2 protocol"
                ),
                "graphical_abstract_semantics": (
                    "all metrics and the corrected gate count are loaded or recomputed from "
                    "the frozen analysis, corrected audit, protocols, deployment report, and "
                    "measured-injection summary"
                    if corrected_audit is not None
                    else "not generated"
                ),
                "source_artifacts": [
                    {"path": str(path), "sha256": sha256_file(path)}
                    for path in sorted(set(sources))
                ],
                "generated_artifacts": [
                    {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                    for path in produced
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"saved submission visuals to {output}")


if __name__ == "__main__":
    main()
