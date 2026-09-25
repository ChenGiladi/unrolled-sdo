"""Controlled adapter for the preserved classical SDO implementation.

The current synthetic generator stores signals after division by
``signal_scale_adc`` and represents events as coefficients of an L2-normalised
kernel.  The historical SDO solver instead operates in raw-ADC units with a
Gamma dictionary whose coefficients are pulse areas.  This module makes both
unit conversions explicit and leaves event extraction to the common evaluator.

Only the call to ``SpectroscopySDO.fit_hybrid`` is included in
``runtime_seconds``.  Raw-ADC conversion, robust noise estimation, solver
construction, coefficient conversion, and event extraction are outside that
boundary.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from .baselines import robust_noise_sigma
from .data import CS137_MEANS_KEV, CS137_STDS_KEV, CS137_WEIGHTS


@dataclass(frozen=True)
class ClassicalSDOConfig:
    """Frozen settings for the controlled reference-SDO arm."""

    n_iterations_fast: int = 300
    n_outer_refine: int = 5
    n_inner_refine: int = 10
    step_alpha: float = 0.01
    step_energy: float = 200.0
    step_theta: float = 0.001
    theta_learning_rate: float = 0.01
    lam_init_per_second: float = 4000.0
    alpha_threshold: float = 0.05
    sparsity_scale: float = 30.0
    energy_prior_scale: float = 1.0
    theta_prior_scale: float = 1.0
    init_kappa: float = 3.2
    init_beta: float = 0.12
    kappa_prior_variance: float = 0.09
    beta_prior_variance: float = 0.0004
    kappa_bounds: tuple[float, float] = (1.5, 5.5)
    beta_bounds: tuple[float, float] = (0.06, 0.22)
    sigma_floor_raw_adc: float = 1e-6
    # "per_atom" is the preserved solver.  "shared" keeps Phase 1 and the NNLS
    # amplitude refit but refines one (kappa, beta) shared by every active atom;
    # "support_only" stops after Phase 1 (fixed shared template, no refit).
    shape_mode: str = "per_atom"

    def validate(self) -> None:
        if self.shape_mode not in {"per_atom", "shared", "support_only"}:
            raise ValueError("shape_mode must be per_atom, shared, or support_only")
        if self.n_iterations_fast != 300:
            raise ValueError("controlled classical SDO requires 300 fast iterations")
        if (self.n_outer_refine, self.n_inner_refine) != (5, 10):
            raise ValueError("controlled classical SDO requires 5 x 10 refinement")
        if not np.isclose(self.lam_init_per_second, 4000.0):
            raise ValueError("controlled classical SDO requires lam_init=4000/s")
        if not np.isclose(self.sparsity_scale, 30.0):
            raise ValueError("controlled classical SDO requires sparsity_scale=30")
        if self.step_alpha <= 0 or self.step_energy <= 0 or self.theta_learning_rate <= 0:
            raise ValueError("classical SDO step sizes must be positive")
        if self.kappa_bounds[0] >= self.kappa_bounds[1]:
            raise ValueError("invalid kappa bounds")
        if self.beta_bounds[0] >= self.beta_bounds[1]:
            raise ValueError("invalid beta bounds")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassicalSDOResult:
    """Reference-SDO output expressed in the common evaluation convention."""

    score: np.ndarray
    code: np.ndarray
    reconstruction: np.ndarray
    kernel: np.ndarray
    runtime_seconds: float
    native_lambda_delta: float
    raw_adc_sigma: float
    solver_seed: int
    dictionary_coefficients_raw_adc: np.ndarray
    area_amplitudes_raw_adc: np.ndarray
    theta: np.ndarray
    reference_lambda_per_second: float

    def inference_payload(self) -> dict[str, Any]:
        """Return the scalar/array fields expected by the common evaluator."""

        active = self.area_amplitudes_raw_adc > 0
        if np.any(active):
            mean_kappa = float(np.mean(self.theta[active, 0]))
            mean_beta = float(np.mean(self.theta[active, 1]))
        else:
            mean_kappa = float(np.mean(self.theta[:, 0]))
            mean_beta = float(np.mean(self.theta[:, 1]))
        return {
            "score": self.score,
            "code": self.code,
            "reconstruction": self.reconstruction,
            "kernel": self.kernel,
            "lambda_delta": self.native_lambda_delta,
            "lambda": self.reference_lambda_per_second,
            "noise_sigma": self.raw_adc_sigma,
            "kappa": mean_kappa,
            "beta": mean_beta,
        }


_REFERENCE_MODULE: ModuleType | None = None


def reference_source_path() -> Path:
    """Return the project-local, byte-preserved reference implementation."""

    return Path(__file__).resolve().parents[1] / "reference_sdo" / "sdo.py"


def _load_reference_module() -> ModuleType:
    global _REFERENCE_MODULE
    if _REFERENCE_MODULE is not None:
        return _REFERENCE_MODULE
    path = reference_source_path()
    if not path.is_file():
        raise FileNotFoundError(f"reference SDO source is missing: {path}")
    module_name = "_sdo_unroll_preserved_reference"
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot load reference SDO source: {path}")
    module = importlib.util.module_from_spec(specification)
    # The preserved source globally suppresses warnings at import.  Preserve the
    # caller's warning policy while leaving the source itself byte-unchanged.
    filters = list(warnings.filters)
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        warnings.filters[:] = filters
    _REFERENCE_MODULE = module
    return module


def solver_seed_for_trace(trace_id: str, base_seed: int) -> int:
    """Derive a stable uint32 seed for the reference solver's power method."""

    digest = hashlib.sha256(trace_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little", signed=False)
    return int((int(base_seed) + offset) % (2**32))


def _make_optimizer(
    reference: ModuleType,
    *,
    length: int,
    sample_interval_seconds: float,
    sigma_raw_adc: float,
    kernel_length: int,
    energy_kev_per_adc: float,
    config: ClassicalSDOConfig,
) -> Any:
    energy_prior = reference.GaussianMixture1D(
        weights=CS137_WEIGHTS.copy(),
        means=CS137_MEANS_KEV / energy_kev_per_adc,
        stds=CS137_STDS_KEV / energy_kev_per_adc,
    )
    theta_prior = reference.ThetaGaussianPrior(
        mean=np.asarray([config.init_kappa, config.init_beta], dtype=np.float64),
        var=np.asarray(
            [config.kappa_prior_variance, config.beta_prior_variance], dtype=np.float64
        ),
    )
    return reference.SpectroscopySDO(
        N=length,
        M=length,
        delta=sample_interval_seconds,
        sigma=sigma_raw_adc,
        max_pulse_len=kernel_length,
        energy_prior=energy_prior,
        theta_prior=theta_prior,
        sparsity_scale=config.sparsity_scale,
        energy_prior_scale=config.energy_prior_scale,
        theta_prior_scale=config.theta_prior_scale,
        clamp_lambda_to_log2=True,
        theta_bounds=(config.kappa_bounds, config.beta_bounds),
    )


def _dictionary_areas(
    reference: ModuleType,
    coefficients: np.ndarray,
    theta: np.ndarray,
    kernel_length: int,
) -> np.ndarray:
    """Convert dictionary coefficients to discrete raw-ADC pulse areas."""

    areas = np.zeros_like(coefficients, dtype=np.float64)
    active = np.flatnonzero(coefficients > 0)
    t = np.arange(kernel_length, dtype=np.float64)
    for position in active:
        kappa, beta = theta[position]
        pulse = np.asarray(reference.gamma_pulse(t, float(kappa), float(beta)), dtype=np.float64)
        areas[position] = coefficients[position] * float(pulse.sum())
    return areas


def _fit_hybrid_shared_shape(optimizer: Any, y: np.ndarray, cfg: ClassicalSDOConfig) -> dict[str, Any]:
    """Preserved ``fit_hybrid`` with Phase 2 restricted to one shape per trace.

    Phase 1 (support identification) and the NNLS amplitude step are the
    preserved implementation's.  The per-atom shape gradient of the original is
    replaced by its mean over the active atoms, applied to a single (kappa,
    beta) shared by all of them, with the same prior term, step, and bounds.
    """

    from scipy.optimize import nnls
    from scipy.special import digamma

    reference = _load_reference_module()
    fast = optimizer.fit_fast(
        y,
        n_iterations=cfg.n_iterations_fast,
        step_alpha=cfg.step_alpha,
        step_e=cfg.step_energy,
        lam_init=cfg.lam_init_per_second,
        verbose=False,
    )
    support = np.where(fast["alpha"] > cfg.alpha_threshold)[0]
    if support.size == 0:
        return fast
    samples, length = int(optimizer.N), int(optimizer.max_pulse_len)
    prior_kappa, prior_beta = (float(v) for v in optimizer.theta_prior.mean)
    var_kappa, var_beta = (float(v) for v in optimizer.theta_prior.var)
    kappa, beta = prior_kappa, prior_beta
    x_reduced = np.asarray(fast["e"], dtype=float)[support].copy()
    best_cost, best_x, best_theta = np.inf, x_reduced.copy(), (kappa, beta)
    t_pulse = np.arange(length, dtype=float)
    for _ in range(cfg.n_outer_refine):
        dictionary = np.zeros((samples, support.size), dtype=float)
        pulse = reference.gamma_pulse(t_pulse, kappa, beta)
        for j, m in enumerate(support):
            end = min(m + length, samples)
            dictionary[m:end, j] = pulse[: end - m]
        x_reduced, _ = nnls(dictionary, y)
        for _ in range(cfg.n_inner_refine):
            residual = y - dictionary @ x_reduced
            grad_kappa = grad_beta = 0.0
            used = 0
            for j, m in enumerate(support):
                if x_reduced[j] < 1e-8:
                    continue
                end = min(m + length, samples)
                t_local = np.arange(end - m, dtype=float)
                pulse_j = reference.gamma_pulse(t_local, kappa, beta)
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_bt = np.log(np.maximum(beta * t_local, 1e-16))
                d_kappa = pulse_j * (log_bt - digamma(kappa + 1.0))
                d_beta = pulse_j * ((kappa + 1.0) / max(beta, 1e-12) - t_local)
                d_kappa[0] = 0.0
                d_beta[0] = 0.0
                segment = residual[m:end]
                grad_kappa += -x_reduced[j] * np.sum(d_kappa * segment) / optimizer.sigma**2
                grad_beta += -x_reduced[j] * np.sum(d_beta * segment) / optimizer.sigma**2
                used += 1
            if used == 0:
                break
            grad_kappa = grad_kappa / used + 0.1 * (kappa - prior_kappa) / var_kappa
            grad_beta = grad_beta / used + 0.1 * (beta - prior_beta) / var_beta
            kappa = float(np.clip(kappa - cfg.theta_learning_rate * grad_kappa, *optimizer.kappa_bounds))
            beta = float(np.clip(beta - cfg.theta_learning_rate * grad_beta, *optimizer.beta_bounds))
        cost = 0.5 * np.sum((y - dictionary @ x_reduced) ** 2) / optimizer.sigma**2
        if cost < best_cost:
            best_cost, best_x, best_theta = cost, x_reduced.copy(), (kappa, beta)
    alpha_full = np.zeros(optimizer.M, dtype=float)
    e_full = np.zeros(optimizer.M, dtype=float)
    x_full = np.zeros(optimizer.M, dtype=float)
    theta_full = np.tile(np.asarray(optimizer.theta_prior.mean, dtype=float).reshape(1, 2), (optimizer.M, 1))
    for j, m in enumerate(support):
        if best_x[j] > 1e-8:
            alpha_full[m] = 1.0
            e_full[m] = best_x[j]
            x_full[m] = best_x[j]
            theta_full[m] = best_theta
    final = reference.build_dictionary_gamma(samples, theta_full, max_pulse_len=length)
    return {
        "x": x_full,
        "alpha": alpha_full,
        "e": e_full,
        "theta": theta_full,
        "lambda": np.array(optimizer.update_lambda_closed_form(alpha_full)),
        "y_hat": final @ x_full,
    }


def run_classical_sdo(
    signal: np.ndarray,
    common_l2_kernel: np.ndarray,
    *,
    sample_rate_hz: float,
    signal_scale_adc: float,
    energy_kev_per_adc: float,
    solver_seed: int,
    config: ClassicalSDOConfig | None = None,
    runtime_repeats: int = 1,
    reference_module: ModuleType | None = None,
) -> ClassicalSDOResult:
    """Run the controlled historical hybrid solver on one scaled trace.

    ``common_l2_kernel`` defines the coefficient convention used by every arm:
    a raw-ADC pulse area ``A`` is represented as
    ``A / (signal_scale_adc * sum(common_l2_kernel))``.  Consequently the
    evaluator's shared conversion
    ``coefficient * signal_scale_adc * energy_kev_per_adc * kernel.sum()``
    recovers ``A * energy_kev_per_adc`` for both methods.
    """

    cfg = config or ClassicalSDOConfig()
    cfg.validate()
    if sample_rate_hz <= 0 or signal_scale_adc <= 0 or energy_kev_per_adc <= 0:
        raise ValueError("sampling rate and unit scales must be positive")
    if runtime_repeats < 1:
        raise ValueError("runtime_repeats must be positive")
    y_scaled = np.asarray(signal, dtype=np.float64).reshape(-1)
    if y_scaled.size < 2 or not np.all(np.isfinite(y_scaled)):
        raise ValueError("signal must contain at least two finite samples")
    kernel = np.asarray(common_l2_kernel, dtype=np.float64).reshape(-1)
    kernel_norm = float(np.linalg.norm(kernel))
    if kernel.size < 2 or not np.isfinite(kernel_norm) or kernel_norm <= np.finfo(float).eps:
        raise ValueError("common kernel must be finite and nonzero")
    kernel = kernel / kernel_norm
    kernel_sum = float(kernel.sum())
    if not np.isfinite(kernel_sum) or kernel_sum <= np.finfo(float).eps:
        raise ValueError("common kernel must have a positive sum")
    if y_scaled.size < kernel.size:
        raise ValueError("signal must not be shorter than the common kernel")

    raw_adc = y_scaled * float(signal_scale_adc)
    sigma_raw_adc = max(
        robust_noise_sigma(raw_adc),
        float(cfg.sigma_floor_raw_adc),
    )
    sample_interval = 1.0 / float(sample_rate_hz)
    reference = reference_module or _load_reference_module()
    elapsed: list[float] = []
    result: dict[str, Any] | None = None
    for _ in range(runtime_repeats):
        optimizer = _make_optimizer(
            reference,
            length=y_scaled.size,
            sample_interval_seconds=sample_interval,
            sigma_raw_adc=sigma_raw_adc,
            kernel_length=kernel.size,
            energy_kev_per_adc=energy_kev_per_adc,
            config=cfg,
        )
        state = np.random.get_state()
        np.random.seed(int(solver_seed) % (2**32))
        try:
            started = time.perf_counter_ns()
            if cfg.shape_mode == "shared":
                result = _fit_hybrid_shared_shape(optimizer, raw_adc, cfg)
            elif cfg.shape_mode == "support_only":
                result = optimizer.fit_fast(
                    raw_adc,
                    n_iterations=cfg.n_iterations_fast,
                    step_alpha=cfg.step_alpha,
                    step_e=cfg.step_energy,
                    lam_init=cfg.lam_init_per_second,
                    verbose=False,
                )
            else:
                result = optimizer.fit_hybrid(
                    raw_adc,
                    n_iterations_fast=cfg.n_iterations_fast,
                    n_outer_refine=cfg.n_outer_refine,
                    n_inner_refine=cfg.n_inner_refine,
                    step_alpha=cfg.step_alpha,
                    step_e=cfg.step_energy,
                    step_theta=cfg.step_theta,
                    lam_init=cfg.lam_init_per_second,
                    alpha_threshold=cfg.alpha_threshold,
                    theta_lr=cfg.theta_learning_rate,
                    verbose=False,
                )
            elapsed.append((time.perf_counter_ns() - started) * 1e-9)
        finally:
            np.random.set_state(state)
    if result is None:
        raise RuntimeError("reference SDO produced no result")

    coefficients = np.maximum(np.asarray(result["x"], dtype=np.float64).reshape(-1), 0.0)
    reconstruction = np.asarray(result["y_hat"], dtype=np.float64).reshape(-1)
    theta = np.asarray(result["theta"], dtype=np.float64)
    if coefficients.size != y_scaled.size or reconstruction.size != y_scaled.size:
        raise ValueError("reference SDO returned an array with the wrong length")
    if theta.shape != (y_scaled.size, 2):
        raise ValueError("reference SDO returned theta with the wrong shape")
    if not (
        np.all(np.isfinite(coefficients))
        and np.all(np.isfinite(reconstruction))
        and np.all(np.isfinite(theta))
    ):
        raise FloatingPointError("reference SDO returned non-finite values")

    area_amplitudes = _dictionary_areas(reference, coefficients, theta, kernel.size)
    common_code = area_amplitudes / (float(signal_scale_adc) * kernel_sum)
    lambda_per_second = float(np.asarray(result["lambda"]).reshape(-1)[0])
    return ClassicalSDOResult(
        score=common_code.copy(),
        code=common_code,
        reconstruction=reconstruction / float(signal_scale_adc),
        kernel=kernel,
        runtime_seconds=float(np.median(np.asarray(elapsed, dtype=np.float64))),
        native_lambda_delta=lambda_per_second * sample_interval,
        raw_adc_sigma=float(sigma_raw_adc),
        solver_seed=int(solver_seed) % (2**32),
        dictionary_coefficients_raw_adc=coefficients,
        area_amplitudes_raw_adc=area_amplitudes,
        theta=theta,
        reference_lambda_per_second=lambda_per_second,
    )
