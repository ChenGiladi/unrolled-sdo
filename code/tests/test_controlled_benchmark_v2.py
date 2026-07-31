from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.controlled_benchmark_v2 import maybe_generate_test_split
from sdo_unroll.classical_sdo import (
    ClassicalSDOConfig,
    run_classical_sdo,
    solver_seed_for_trace,
)


class _FakePrior:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _FakeOptimizer:
    constructor_kwargs: dict | None = None
    fit_kwargs: dict | None = None
    fit_signal: np.ndarray | None = None

    def __init__(self, **kwargs) -> None:
        type(self).constructor_kwargs = kwargs
        self.length = int(kwargs["N"])

    def fit_hybrid(self, signal: np.ndarray, **kwargs):
        type(self).fit_signal = np.asarray(signal).copy()
        type(self).fit_kwargs = kwargs
        # Exercise the adapter's RNG isolation.
        np.random.random()
        coefficients = np.zeros(self.length, dtype=np.float64)
        coefficients[1] = 10.0
        theta = np.tile([3.2, 0.12], (self.length, 1))
        return {
            "x": coefficients,
            "y_hat": 0.5 * np.asarray(signal),
            "theta": theta,
            "lambda": np.asarray(4000.0),
        }


def _fake_reference():
    def gamma_pulse(t: np.ndarray, kappa: float, beta: float) -> np.ndarray:
        del kappa, beta
        pulse = np.zeros_like(t, dtype=np.float64)
        pulse[1:] = 1.0 / max(t.size - 1, 1)
        return pulse

    return SimpleNamespace(
        GaussianMixture1D=_FakePrior,
        ThetaGaussianPrior=_FakePrior,
        SpectroscopySDO=_FakeOptimizer,
        gamma_pulse=gamma_pulse,
    )


def test_classical_adapter_uses_frozen_solver_and_common_energy_units() -> None:
    signal = np.asarray([0.00, 0.02, -0.01, 0.03, -0.02, 0.01], dtype=np.float64)
    kernel = np.asarray([0.0, 0.6, 0.8], dtype=np.float64)
    np.random.seed(12345)
    state_before = np.random.get_state()
    result = run_classical_sdo(
        signal,
        kernel,
        sample_rate_hz=1_000_000.0,
        signal_scale_adc=200.0,
        energy_kev_per_adc=0.089,
        solver_seed=77,
        config=ClassicalSDOConfig(),
        reference_module=_fake_reference(),
    )
    state_after = np.random.get_state()

    assert _FakeOptimizer.fit_signal is not None
    np.testing.assert_allclose(_FakeOptimizer.fit_signal, signal * 200.0)
    assert _FakeOptimizer.constructor_kwargs is not None
    assert _FakeOptimizer.constructor_kwargs["sparsity_scale"] == 30.0
    assert _FakeOptimizer.constructor_kwargs["theta_bounds"] == ((1.5, 5.5), (0.06, 0.22))
    assert _FakeOptimizer.fit_kwargs is not None
    assert _FakeOptimizer.fit_kwargs["n_iterations_fast"] == 300
    assert _FakeOptimizer.fit_kwargs["n_outer_refine"] == 5
    assert _FakeOptimizer.fit_kwargs["n_inner_refine"] == 10
    assert _FakeOptimizer.fit_kwargs["lam_init"] == 4000.0

    expected_coefficient = 10.0 / (200.0 * kernel.sum())
    assert np.isclose(result.code[1], expected_coefficient)
    recovered_energy = result.code[1] * 200.0 * 0.089 * result.kernel.sum()
    assert np.isclose(recovered_energy, 10.0 * 0.089)
    np.testing.assert_allclose(result.reconstruction, 0.5 * signal)
    assert np.isclose(result.native_lambda_delta, 0.004)
    assert result.raw_adc_sigma > 0
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_validation_only_never_calls_test_generator() -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("test generator must not be called")

    groups, seeds = maybe_generate_test_split(
        validation_only=True,
        generator=forbidden,
        n_per_regime=99,
        regimes={},
        seed=123,
        sample_rate_hz=1_000_000.0,
    )
    assert groups is None
    assert seeds == {}


def test_solver_seed_is_stable_and_trace_specific() -> None:
    first = solver_seed_for_trace("synthetic_validation_nominal_00000", 9_170_000_000)
    second = solver_seed_for_trace("synthetic_validation_nominal_00000", 9_170_000_000)
    other = solver_seed_for_trace("synthetic_validation_nominal_00001", 9_170_000_000)
    assert first == second
    assert first != other
    assert 0 <= first < 2**32
