from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = CODE_ROOT / "scripts"
for root in (SCRIPTS, CODE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import evaluate_measured_injection as injection  # noqa: E402


def _output(code: np.ndarray) -> dict[str, object]:
    values = np.asarray(code, dtype=np.float64)
    return {
        "alpha": np.clip(values, 0.0, 1.0),
        "energy": values.copy(),
        "code": values.copy(),
        "reconstruction": values.copy(),
        "lambda_delta": 0.01,
    }


def _pair(background_code: np.ndarray, injected_code: np.ndarray, truth: list[int]) -> injection.PairInference:
    n = background_code.size
    pair = injection.InjectionPair(
        trace_id="validation_0000",
        split="injection_validation",
        segment_index=1,
        original_start=1000,
        original_end=1000 + n,
        background_adc=np.zeros(n),
        injected_adc=np.zeros(n),
        injection_component_adc=np.zeros(n),
        truth_positions=np.asarray(truth, dtype=np.int64),
        truth_areas_adc=np.ones(len(truth)),
        truth_peak_amplitudes_adc=np.ones(len(truth)),
    )
    return injection.PairInference(pair, _output(background_code), _output(injected_code), 0.0, 0.0)


def test_loader_excludes_segments_overlapping_calibration(tmp_path: Path) -> None:
    lengths = np.asarray([10, 20, 30], dtype=np.int64)
    starts = np.asarray([50, 200, 400], dtype=np.int64)
    ends = starts + lengths
    path = tmp_path / "measured.npz"
    np.savez_compressed(
        path,
        segments_concat=np.arange(int(lengths.sum()), dtype=np.uint16),
        segment_lengths=lengths,
        segment_orig_starts=starts,
        segment_orig_ends=ends,
        calibration=np.arange(100, dtype=np.uint16),
        cal_orig_start=np.asarray([0], dtype=np.int64),
        cal_orig_end=np.asarray([100], dtype=np.int64),
    )
    dataset = injection.load_measured_dataset(path)
    assert dataset.eligible_background_indices.tolist() == [1, 2]
    assert len(dataset.segments) == 3


def test_calibration_template_uses_only_calibration_coordinates() -> None:
    raw = np.full(5000, 1000.0)
    pulse = np.asarray([0, 5, 20, 80, 180, 300, 180, 80, 30, 10, 2], dtype=float)
    for start in (300, 1300, 2600, 4100):
        raw[start : start + pulse.size] += pulse
    template, matrix, provenance, areas = injection.extract_calibration_template(
        raw,
        calibration_start=20_000,
        sigma_adc=2.0,
        median_window=51,
        template_length=32,
        prepeak_samples=5,
        target=4,
        threshold_sigma=5.0,
        chunk_length=1024,
        reset_threshold_adc=-2000.0,
        reset_guard_samples=50,
    )
    assert matrix.shape == (4, 32)
    assert areas.size == 4
    assert np.isclose(template.sum(), 1.0)
    assert all(row["source_is_calibration_array"] for row in provenance)
    assert all(row["source_sample_peak"] >= 20_000 for row in provenance)


def test_injection_positions_are_deterministic_guarded_and_spaced() -> None:
    background = np.zeros(1200)
    background[600] = 20.0
    kwargs = dict(
        count=3,
        template_length=32,
        sigma_adc=1.0,
        exclusion_sigma=3.0,
        exclusion_radius=64,
        edge_guard=64,
        minimum_spacing=128,
    )
    first = injection.choose_injection_positions(
        background, rng=np.random.default_rng(123), **kwargs
    )
    second = injection.choose_injection_positions(
        background, rng=np.random.default_rng(123), **kwargs
    )
    assert np.array_equal(first, second)
    assert np.all(np.diff(first) >= 128)
    assert np.all(np.abs(first - 600) > 64)
    assert first.min() >= 64 and first.max() < background.size - 32 - 64


def test_paired_cancellation_removes_endogenous_detection() -> None:
    background = np.zeros(500)
    injected = np.zeros(500)
    background[100] = 0.8
    injected[101] = 0.9  # persistent endogenous detection, shifted by one sample
    injected[300] = 0.7  # injected truth
    injected[400] = 0.6  # injection-induced false positive
    record = _pair(background, injected, [300])
    paired = injection.paired_incremental_events(
        record, 0.5, minimum_distance=5, cancellation_tolerance=5
    )
    assert np.asarray(paired["incremental_positions"]).tolist() == [300, 400]
    counts = injection.micro_counts(
        [record],
        0.5,
        tolerance=5,
        minimum_distance=5,
        cancellation_tolerance=5,
    )
    assert counts[:3] == (1, 1, 0)


def test_threshold_selection_uses_only_supplied_validation_pairs() -> None:
    background = np.zeros(500)
    injected = np.zeros(500)
    background[50] = 0.4
    injected[50] = 0.45
    injected[200] = 0.8
    injected[350] = 0.2
    validation = _pair(background, injected, [200])
    threshold, rows = injection.tune_threshold(
        [validation],
        tolerance=5,
        minimum_distance=5,
        cancellation_tolerance=5,
        grid_size=12,
    )
    selected = [row for row in rows if row["selected"] == 1]
    assert len(selected) == 1
    assert selected[0]["split"] == "injection_validation"
    assert selected[0]["threshold_source"] == "semi_synthetic_injection_validation_only"
    assert selected[0]["f1"] == 1.0
    assert threshold > 0.2


def _write_minimal_model(path: Path, length: int = 32) -> None:
    kappa, beta = 2.0, 0.2
    t = np.arange(length, dtype=np.float64)
    kernel = np.zeros(length)
    kernel[1:] = np.exp(kappa * np.log(t[1:]) - beta * t[1:])
    kernel /= np.linalg.norm(kernel)
    path.write_text(
        json.dumps(
            {
                "model": "FullSDOUnroll",
                "variant": "alpha_energy_poisson",
                "n_layers": 1,
                "kernel_length": length,
                "kernel": kernel.tolist(),
                "steps_alpha": [0.004],
                "steps_energy": [0.025],
                "sparsity_scales": [0.08],
                "steps_theta": [0.01],
                "shape_update_mask": [True],
                "detection_level": 0.12,
                "temperature": 0.04,
                "kappa": kappa,
                "beta": beta,
                "kernel_bounds": {
                    "kappa_min": 1.0,
                    "kappa_max": 3.0,
                    "beta_min": 0.1,
                    "beta_max": 0.3,
                },
                "initialization_peak_radius": 3,
            }
        ),
        encoding="utf-8",
    )


def test_smoke_run_writes_labeled_auditable_outputs(tmp_path: Path) -> None:
    calibration = np.full(6000, 1000.0)
    pulse = np.asarray([0, 5, 20, 80, 180, 300, 180, 80, 30, 10, 2], dtype=float)
    for start in (300, 1300, 2600, 4700):
        calibration[start : start + pulse.size] += pulse
    rng = np.random.default_rng(4)
    segments = [1000.0 + rng.normal(0, 0.3, 1024) for _ in range(4)]
    lengths = np.asarray([segment.size for segment in segments], dtype=np.int64)
    starts = np.asarray([10_000, 12_000, 14_000, 16_000], dtype=np.int64)
    data_path = tmp_path / "measured.npz"
    np.savez_compressed(
        data_path,
        segments_concat=np.concatenate(segments).astype(np.float64),
        segment_lengths=lengths,
        segment_orig_starts=starts,
        segment_orig_ends=starts + lengths,
        calibration=calibration,
        cal_orig_start=np.asarray([0], dtype=np.int64),
        cal_orig_end=np.asarray([calibration.size], dtype=np.int64),
    )
    model_path = tmp_path / "model.json"
    _write_minimal_model(model_path)
    output = tmp_path / "output"
    args = injection.parse_args(
        [
            "--model-json",
            str(model_path),
            "--data-npz",
            str(data_path),
            "--output-dir",
            str(output),
            "--validation-segments",
            "1",
            "--test-segments",
            "1",
            "--template-target",
            "4",
            "--template-length",
            "32",
            "--sigma-adc",
            "2",
            "--edge-guard",
            "64",
            "--background-exclusion-radius",
            "32",
            "--injection-spacing",
            "64",
            "--threshold-grid-size",
            "8",
            "--smoke",
        ]
    )
    summary = injection.run(args)
    assert summary["dataset"] == injection.DATASET_LABEL
    assert summary["has_injection_truth"] is True
    assert summary["has_measured_event_truth"] is False
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["protocol"]["threshold_frozen_before_test_generation"] is True
    assert metadata["measured_data"]["selected_backgrounds_disjoint_from_calibration"] is True
    assert (output / "injection_raw_predictions.npz").is_file()
    assert (output / "artifact_manifest.json").is_file()
