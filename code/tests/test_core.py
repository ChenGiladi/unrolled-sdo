from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import sdo_unroll.inference as inference_module
from sdo_unroll.data import SyntheticConfig, simulate_example
from sdo_unroll.inference import infer_numpy
from sdo_unroll.metrics import event_metrics
from sdo_unroll.model import (
    FullSDOUnroll,
    SDOUnroll,
    adjoint_convolution,
    causal_convolution,
    full_sdo_training_loss,
    gamma_kernel,
)
from scripts.evaluate import (
    energy_stratified_recall,
    generate_synthetic_split,
    infer_method,
    pad_ragged,
    regime_definitions,
)


def test_operator_adjoint() -> None:
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(2, 1, 96)), dtype=torch.float64)
    y = torch.tensor(rng.normal(size=(2, 1, 96)), dtype=torch.float64)
    h = torch.tensor(gamma_kernel(24), dtype=torch.float64)
    lhs = torch.sum(causal_convolution(x, h) * y)
    rhs = torch.sum(x * adjoint_convolution(y, h))
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


def test_numpy_matches_torch() -> None:
    torch.manual_seed(2)
    model = SDOUnroll(n_layers=3, kernel_length=32)
    y = torch.randn(1, 128)
    with torch.no_grad():
        out = model(y)
    params = model.export_parameters()
    fast = infer_numpy(y.numpy().ravel(), params)
    assert np.allclose(out["code"].numpy().ravel(), fast["code"], atol=2e-5, rtol=2e-5)
    assert np.allclose(out["reconstruction"].numpy().ravel(), fast["reconstruction"], atol=2e-5, rtol=2e-5)


def test_event_matching_is_one_to_one() -> None:
    metrics = event_metrics(np.asarray([10, 20]), np.asarray([9, 11, 20]), tolerance=2)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0


def test_full_numpy_matches_torch() -> None:
    torch.manual_seed(3)
    model = FullSDOUnroll(n_layers=3, kernel_length=32)
    y = torch.randn(1, 128)
    with torch.no_grad():
        out = model(y)
    fast = infer_numpy(y.numpy().ravel(), model.export_parameters())
    for key in ("alpha", "energy", "code", "reconstruction"):
        assert np.allclose(out[key].numpy().ravel(), fast[key], atol=3e-5, rtol=3e-5)


def test_deployment_rate_calibration_is_integral_based_and_preserves_raw_state() -> None:
    model = FullSDOUnroll(n_layers=2, kernel_length=32)
    parameters = model.export_parameters()
    parameters["rate_calibration"] = {
        "method": "waveform_integral_expected_event_area",
        "mean_event_area_scaled": 4.0,
    }
    signal = np.zeros(64, dtype=np.float64)
    signal[8:12] = 2.0  # integrated area 8 -> two expected events
    output = infer_numpy(signal, parameters)
    expected_occupancy = 2.0 / signal.size
    assert np.isclose(output["lambda_delta"], -np.log1p(-expected_occupancy))
    assert np.isfinite(output["occurrence_lambda_delta"])
    assert output["occurrence_lambda_delta"] >= 0.0


def test_shape_update_mask_is_validated() -> None:
    model = FullSDOUnroll(n_layers=3, kernel_length=32)
    parameters = model.export_parameters()
    parameters["shape_update_mask"] = [True, False]
    with np.testing.assert_raises_regex(ValueError, "one entry per unrolled layer"):
        infer_numpy(np.zeros(64), parameters)


def test_adaptive_direct_convolution_matches_legacy_fft(monkeypatch) -> None:
    """Protect the CPU optimization with a tighter-than-model tolerance."""

    torch.manual_seed(313)
    model = FullSDOUnroll(n_layers=4, kernel_length=96)
    signal = np.random.default_rng(313).normal(size=16_384)
    optimized = infer_numpy(signal, model.export_parameters())

    monkeypatch.setattr(
        inference_module,
        "choose_conv_method",
        lambda *args, **kwargs: "fft",
    )
    legacy_fft = infer_numpy(signal, model.export_parameters())

    equivalence_atol = 1e-12
    for key in ("alpha", "energy", "code", "reconstruction", "kernel"):
        np.testing.assert_allclose(
            optimized[key],
            legacy_fft[key],
            atol=equivalence_atol,
            rtol=0.0,
        )
    for key in ("lambda_delta", "kappa", "beta"):
        assert np.isclose(
            float(optimized[key]),
            float(legacy_fft[key]),
            atol=equivalence_atol,
            rtol=0.0,
        )


def test_full_sdo_detection_score_is_sparse_code() -> None:
    torch.manual_seed(31)
    model = FullSDOUnroll(n_layers=2, kernel_length=32)
    signal = np.random.default_rng(31).normal(0.0, 0.08, size=128)
    output = infer_method(
        "full_sdo_unroll",
        signal,
        model.export_parameters(),
        np.asarray(model.export_parameters()["kernel"]),
        ista_iterations=2,
        ista_lambda_factor=1.0,
        ista_step_safety=0.98,
    )
    np.testing.assert_allclose(output["score"], output["code"], atol=0.0, rtol=0.0)


def test_synthetic_generator_enforces_declared_floors() -> None:
    rng = np.random.default_rng(77)
    config = SyntheticConfig(
        length=160,
        kernel_length=32,
        mean_events=4.0,
        empty_probability=0.0,
        max_events=4,
        minimum_spacing=1,
        kappa_mean=-10.0,
        kappa_std=0.1,
        beta_mean=-10.0,
        beta_std=0.1,
    )
    for _ in range(32):
        _, _, metadata = simulate_example(rng, config)
        assert np.all(metadata["energies_keV"] >= 10.0)
        assert np.all(metadata["kappas"] >= 0.5)
        assert np.all(metadata["betas"] >= 0.01)


def test_count_and_transport_losses_distinguish_close_events() -> None:
    truth = torch.zeros((1, 1, 32), dtype=torch.float32)
    truth[..., 14] = 1.0
    truth[..., 16] = 1.0
    y = torch.zeros_like(truth)

    def loss_parts(alpha: torch.Tensor) -> dict[str, float]:
        output = {
            "alpha": alpha,
            "code": alpha,
            "reconstruction": torch.zeros_like(alpha),
            "lambda_delta": -torch.log1p(-alpha.mean(dim=-1, keepdim=True)),
            "kappa": torch.tensor([3.2]),
            "beta": torch.tensor([0.12]),
        }
        _, parts = full_sdo_training_loss(
            output,
            y,
            truth,
            count_weight=1.0,
            transport_weight=1.0,
        )
        return parts

    separated = torch.zeros_like(truth)
    separated[..., 14] = 1.0
    separated[..., 16] = 1.0
    collapsed = torch.zeros_like(truth)
    collapsed[..., 15] = 1.0
    separated_parts = loss_parts(separated)
    collapsed_parts = loss_parts(collapsed)
    assert separated_parts["count"] < collapsed_parts["count"]
    assert separated_parts["transport"] < collapsed_parts["transport"]


def test_energy_stratified_recall_uses_disjoint_declared_bands() -> None:
    rows = [
        {
            "dataset": "synthetic",
            "split": "test",
            "regime": "noise",
            "method": "full_sdo_unroll",
            "truth_energy_kev": energy,
            "status": status,
        }
        for energy, status in (
            (199.9, "matched"),
            (200.0, "missed"),
            (900.0, "matched"),
            (900.1, "missed"),
        )
    ]
    result = {row["energy_band"]: row for row in energy_stratified_recall(rows)}
    assert result["low_lt_200_keV"]["truth_events"] == 1
    assert result["low_lt_200_keV"]["recall"] == 1.0
    assert result["mid_200_to_900_keV"]["truth_events"] == 2
    assert result["mid_200_to_900_keV"]["recall"] == 0.5
    assert result["high_gt_900_keV"]["truth_events"] == 1
    assert result["high_gt_900_keV"]["recall"] == 0.0


def _assert_export_matches(actual: object, expected: object, *, field: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_export_matches(actual[key], expected[key], field=key)
    elif isinstance(expected, list):
        np.testing.assert_allclose(
            np.asarray(actual, dtype=np.float64),
            np.asarray(expected, dtype=np.float64),
            atol=5e-8,
            # export_parameters recomputes the normalized Gamma kernel through
            # float32 transcendental functions. CPU PyTorch builds can differ
            # at ~1e-7 absolute (observed 9.69e-8 on Linux CI). This tolerance
            # applies only to that derived kernel, never to learned parameters.
            rtol=8 * np.finfo(np.float32).eps if field == "kernel" else 0.0,
        )
    elif isinstance(expected, float):
        assert np.isclose(float(actual), expected, atol=5e-8, rtol=0.0)
    else:
        assert actual == expected


def test_export_tolerance_does_not_hide_changed_learned_parameters() -> None:
    import pytest

    _assert_export_matches({"kernel": [0.1000001]}, {"kernel": [0.1]})
    with pytest.raises(AssertionError):
        _assert_export_matches({"steps_alpha": [0.1000001]}, {"steps_alpha": [0.1]})
    with pytest.raises(AssertionError):
        _assert_export_matches({"kernel": [0.101]}, {"kernel": [0.1]})


def test_packaged_checkpoints_roundtrip_and_numpy_equivalence() -> None:
    root = Path(__file__).resolve().parents[1]
    checkpoint_root = root / "results" / "training_full" / "layers4"
    for offset, seed in enumerate((20260710, 20260711, 20260712)):
        run = checkpoint_root / f"seed_{seed}"
        checkpoint = torch.load(run / "sdo_unroll.pt", map_location="cpu", weights_only=True)
        model = FullSDOUnroll(**checkpoint["model_arguments"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        expected = json.loads((run / "sdo_unroll_parameters.json").read_text(encoding="utf-8"))
        _assert_export_matches(model.export_parameters(), expected)

        rng = np.random.default_rng(100 + offset)
        y = rng.normal(size=(1, 256)).astype(np.float32)
        with torch.no_grad():
            torch_output = model(torch.from_numpy(y))
        numpy_output = infer_numpy(y.ravel(), expected)
        for key in ("alpha", "energy", "code", "reconstruction", "lambda_delta"):
            np.testing.assert_allclose(
                torch_output[key].numpy().ravel(),
                numpy_output[key],
                atol=3e-5,
                rtol=3e-5,
            )


def test_primary_evaluation_inputs_regenerate_exactly() -> None:
    root = Path(__file__).resolve().parents[1]
    registry = json.loads(
        (root / "results" / "CANONICAL_RUN_REGISTRY.json").read_text(encoding="utf-8")
    )
    primary = next(
        entry for entry in registry["synthetic_runs"] if entry["id"] == "primary_code_candidate"
    )
    run = root / primary["model_json"]
    training_metadata = json.loads(
        (run.parent / "run_metadata.json").read_text(encoding="utf-8")
    )
    evaluation_root = root / primary["evaluation_dir"]
    evaluation_metadata = json.loads(
        (evaluation_root / "run_metadata.json").read_text(encoding="utf-8")
    )
    settings = evaluation_metadata["effective_settings"]
    regimes = regime_definitions(
        length=int(settings["length"]),
        kernel_length=int(evaluation_metadata["model"]["kernel_length"]),
        signal_scale_adc=float(settings["signal_scale_adc"]),
        energy_kev_per_adc=float(settings["energy_kev_per_adc"]),
        nominal_training_config=training_metadata["synthetic_config"],
    )
    input_root = evaluation_root / "inputs"
    for split, count in (
        ("validation", int(primary["validation_traces_per_regime"])),
        ("test", int(primary["test_traces_per_regime"])),
    ):
        generated, _ = generate_synthetic_split(
            split,
            count,
            regimes,
            seed=int(evaluation_metadata["effective_arguments"]["seed"]),
            sample_rate_hz=1_000_000.0,
        )
        for regime, records in generated.items():
            with np.load(input_root / f"synthetic_{split}_{regime}.npz") as saved:
                np.testing.assert_array_equal(
                    np.asarray([record.trace_id for record in records]), saved["trace_ids"]
                )
                np.testing.assert_array_equal(
                    np.stack([record.signal for record in records]).astype(np.float32), saved["signal"]
                )
                np.testing.assert_array_equal(
                    np.stack([record.truth_code for record in records]).astype(np.float32),
                    saved["truth_code"],
                )
                positions = pad_ragged(
                    [record.truth_positions for record in records], fill=-1, dtype=np.int64
                )
                energies = pad_ragged(
                    [record.truth_energies_kev for record in records],
                    fill=np.nan,
                    dtype=np.float64,
                )
                np.testing.assert_array_equal(positions, saved["truth_positions"])
                np.testing.assert_allclose(
                    energies, saved["truth_energies_kev"], atol=0.0, rtol=0.0, equal_nan=True
                )
                np.testing.assert_array_equal(
                    np.asarray([record.truth_positions.size for record in records], dtype=np.int64),
                    saved["truth_count"],
                )
