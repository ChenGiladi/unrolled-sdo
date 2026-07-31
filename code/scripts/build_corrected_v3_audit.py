#!/usr/bin/env python3
"""Build the non-destructive corrected v3 verdict from frozen evidence."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    CODE_ROOT / "results" / "controlled_benchmark_v3" / "confirmation_seed_9680000000"
)


class AuditError(RuntimeError):
    """Raised when a required frozen fact is absent or inconsistent."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-analysis",
        type=Path,
        default=DEFAULT_RUN / "analysis" / "controlled_benchmark_v3_analysis.json",
    )
    parser.add_argument(
        "--run-metadata", type=Path, default=DEFAULT_RUN / "run_metadata.json"
    )
    parser.add_argument(
        "--corrective-timing",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "corrective_timing"
        / "corrective_timing_v1.json",
    )
    parser.add_argument(
        "--corrective-protocol",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "CORRECTIVE_TIMING_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "CORRECTED_VERDICT_AUDIT.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=CODE_ROOT
        / "results"
        / "controlled_benchmark_v3"
        / "CORRECTED_VERDICT_AUDIT.md",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AuditError(f"JSON root is not an object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def source(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": sha256_file(path.resolve())}


def render_markdown(audit: dict[str, Any]) -> str:
    gate_rows = []
    for number, (name, gate) in enumerate(audit["gates"].items(), start=1):
        evidence = ""
        if number == 1:
            evidence = (
                f"difference {gate['difference']:.6f}; bootstrap lower "
                f"{gate['bootstrap_lower']:.6f}"
            )
        elif number == 2:
            evidence = "nominal F1 requirement failed; other regime checks passed"
        elif number == 3:
            evidence = "all four calibrated-rate errors were at most 5%"
        elif number == 4:
            evidence = (
                f"corrective one-thread ratio {gate['classical_over_unrolled_ratio']:.6f}x"
            )
        elif number == 5:
            ev = gate["evidence"]
            evidence = (
                f"aggregate {ev['aggregate_throughput_samples_per_second'] / 1e6:.6f} "
                f"MSamples/s; slowest trace median "
                f"{ev['slowest_trace_throughput_samples_per_second'] / 1e6:.6f} MSamples/s"
            )
        elif number == 6:
            evidence = "original run violated warm-up/thread contract; analyzer accepted `none` as `one`"
        gate_rows.append(f"| {number} | `{name}` | **{gate['status']}** | {evidence} |")

    issues = "\n".join(f"- {issue}" for issue in audit["protocol_issues"])
    return (
        "# Corrected v3 confirmation verdict\n\n"
        f"**Overall: {audit['overall_status']} - {audit['gates_passed']}/"
        f"{audit['gates_total']} gates passed.**\n\n"
        "This derived audit supersedes only the erroneous gate-4 timing evidence and "
        "gate-6 verdict in the original analyzer output. It does not modify the frozen "
        "run, its inputs, predictions, thresholds, or accuracy statistics.\n\n"
        "## Defect found\n\n"
        f"{audit['audit_defect']}\n\n"
        f"{issues}\n\n"
        "## Gate disposition\n\n"
        "| Gate | Key | Corrected status | Evidence |\n"
        "|---:|---|---|---|\n"
        + "\n".join(gate_rows)
        + "\n\n"
        "The corrective timing can establish gate 4, but it cannot retroactively repair "
        "the frozen confirmation's integrity gate. The defensible paper-level statement "
        "is therefore four of six gates passed, with the nominal-F1 and "
        "protocol-integrity gates failed.\n\n"
        "## Timing boundary\n\n"
        f"{audit['timing_boundary']}\n\n"
        "## Source hashes\n\n"
        + "\n".join(
            f"- `{name}`: `{item['sha256']}` - `{item['path']}`"
            for name, item in audit["sources"].items()
        )
        + "\n"
    )


def main() -> None:
    args = parse_args()
    paths = {
        "original_analysis": args.original_analysis.resolve(),
        "original_run_metadata": args.run_metadata.resolve(),
        "corrective_timing": args.corrective_timing.resolve(),
        "corrective_protocol": args.corrective_protocol.resolve(),
        "original_analyzer": CODE_ROOT / "scripts" / "analyze_controlled_benchmark_v2.py",
        "audit_builder": Path(__file__).resolve(),
    }
    for path in paths.values():
        require(path.is_file(), f"missing audit input: {path}")

    original = read_json(paths["original_analysis"])
    metadata = read_json(paths["original_run_metadata"])
    timing = read_json(paths["corrective_timing"])
    analyzer_text = paths["original_analyzer"].read_text(encoding="utf-8")

    require(metadata.get("timing", {}).get("warmup") == "none", "original warm-up is not none")
    require(
        "one" not in metadata.get("timing", {}) and "threads" not in metadata.get("timing", {}),
        "unexpected original timing thread field",
    )
    require(
        '"one" not in str(observed.get("warmup", "")).lower()' in analyzer_text,
        "expected analyzer substring defect not found",
    )
    require(original.get("gates", {}).get("gate_6_integrity_and_frozen_evidence", {}).get("pass") is True,
            "original analysis no longer contains the erroneous gate-6 PASS")
    contract = timing.get("contract", {})
    require(contract.get("traces_per_regime") == 128, "corrective trace count changed")
    require(contract.get("stride") == 4, "corrective stride changed")
    require(contract.get("warmup_runs_per_method_trace") == 1, "corrective warm-up changed")
    require(contract.get("measured_repeats_per_method_trace") == 5, "corrective repeats changed")
    require(contract.get("native_threads") == 1, "corrective thread count changed")
    require(timing.get("frozen_equivalence", {}).get("status") == "PASS", "output equivalence failed")

    gates = deepcopy(original["gates"])
    ratio = float(timing["gate"]["classical_over_unrolled_ratio"])
    speed_pass = bool(timing["gate"]["pass"])
    gates["gate_4_controlled_inference_speed"] = {
        "classical_over_unrolled_ratio": ratio,
        "minimum_ratio": float(timing["gate"]["minimum_ratio"]),
        "pass": speed_pass,
        "status": "PASS" if speed_pass else "FAIL",
        "evidence": "post-confirmation corrective timing under the frozen corrective protocol",
        "original_timing_evidence_valid": False,
    }
    gates["gate_6_integrity_and_frozen_evidence"] = {
        "checks": {
            **gates["gate_6_integrity_and_frozen_evidence"].get("checks", {}),
            "protocol_conformance": False,
            "original_short_trace_timing_contract": False,
        },
        "pass": False,
        "status": "FAIL",
        "protocol_issues": [
            "the frozen run recorded no warm-up although one was required",
            "one-thread execution was neither enforced nor recorded for the frozen run",
            "the analyzer's substring test treated `none` as satisfying the required `one` warm-up",
        ],
    }
    gates_passed = sum(int(bool(gate.get("pass"))) for gate in gates.values())
    require(len(gates) == 6, "expected six gates")
    overall = "PASS" if gates_passed == len(gates) else "FAIL"

    audit = {
        "schema_version": "corrected_v3_verdict_audit_v1.0",
        "overall_status": overall,
        "gates_passed": gates_passed,
        "gates_total": len(gates),
        "audit_defect": (
            "The original analyzer used a substring test for the required warm-up; "
            "because `none` contains the letters `one`, it incorrectly marked the "
            "nonconforming run as protocol-conformant. The run also lacked enforced "
            "or recorded one-thread control."
        ),
        "protocol_issues": gates["gate_6_integrity_and_frozen_evidence"]["protocol_issues"],
        "original_reported_verdict": {
            "overall_verdict": original.get("overall_verdict"),
            "gate_4": original["gates"]["gate_4_controlled_inference_speed"],
            "gate_6": original["gates"]["gate_6_integrity_and_frozen_evidence"],
        },
        "gates": gates,
        "timing_boundary": contract.get("timing_boundary"),
        "corrective_timing_status": timing.get("status"),
        "frozen_evidence_unchanged": True,
        "sources": {name: source(path) for name, path in paths.items()},
    }

    output_json = args.output_json.resolve()
    output_md = args.output_md.resolve()
    if output_json.exists() or output_md.exists():
        raise FileExistsError("refusing to overwrite an existing corrected audit")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    output_md.write_text(render_markdown(audit), encoding="utf-8")
    print(f"{output_json}\n{output_md}\n{overall}: {gates_passed}/{len(gates)} gates passed")


if __name__ == "__main__":
    main()
