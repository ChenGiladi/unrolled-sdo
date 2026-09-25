#!/usr/bin/env python3
"""Freeze the selected deployment-only settings around a trained model export."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from sdo_unroll.data import CS137_MEANS_KEV, CS137_WEIGHTS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signal-scale-adc", type=float, default=200.0)
    parser.add_argument("--energy-kev-per-adc", type=float, default=0.089)
    parser.add_argument(
        "--final-refit",
        choices=("none", "occurrence"),
        default="none",
        help="per-atom networks only: NNLS refit of the amplitudes of atoms with occurrence > 0.5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    parameters = json.loads(args.source.read_text(encoding="utf-8"))
    per_atom = parameters.get("model") == "PerAtomSDOUnroll"
    if parameters.get("model") not in {"FullSDOUnroll", "PerAtomSDOUnroll"} or parameters.get("n_layers") != 7:
        raise ValueError("the selected candidate must be a seven-layer FullSDOUnroll or PerAtomSDOUnroll")
    if args.signal_scale_adc <= 0.0 or args.energy_kev_per_adc <= 0.0:
        raise ValueError("calibration scales must be positive")

    # Selected on development validation only.  Layers are numbered from one:
    # pulse-shape refinement is retained at layers 1, 3, and 7.
    # The per-atom estimator learns its shape step in every layer, so no layer
    # mask is selected for it.
    if not per_atom:
        parameters["shape_update_mask"] = [True, False, True, False, False, False, True]
    mean_energy_kev = float(np.dot(CS137_WEIGHTS, CS137_MEANS_KEV))
    mean_event_area_scaled = mean_energy_kev / (
        args.energy_kev_per_adc * args.signal_scale_adc
    )
    if args.final_refit == "occurrence":
        if not per_atom:
            raise ValueError("the final refit is defined for the per-atom network only")
        parameters["final_refit"] = {
            "support": "occurrence",
            "occurrence_threshold": 0.5,
            "method": "nnls",
            "selection": "fixed a priori (occupied atoms); no fit to validation or test data",
        }
    parameters["rate_calibration"] = {
        "method": "waveform_integral_expected_event_area",
        "mean_event_area_scaled": mean_event_area_scaled,
        "mean_training_energy_kev": mean_energy_kev,
        "selection_data": "training distribution constants only",
        "assumptions": [
            "baseline-subtracted waveform",
            "zero-mean additive noise",
            "training energy-mixture mean applies",
        ],
    }
    parameters["deployment_revision"] = {
        "name": "controlled_benchmark_v2_candidate",
        "source_model_path": args.source.as_posix(),
        "source_model_sha256": sha256_file(args.source),
        "shape_mask_selection": (
            "not applicable: shape steps are learned in every layer"
            if per_atom
            else "development validation only; test not generated"
        ),
        "rate_calibration_selection": "analytical training-mixture expectation; no fit to test data",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
