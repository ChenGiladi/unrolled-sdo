"""Fast NumPy/SciPy inference and event extraction for SDO-Unroll."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import maximum_filter1d
from scipy.signal import choose_conv_method, fftconvolve, find_peaks


def _causal_fft(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Causal convolution using SciPy's shape-aware method selection.

    The learned kernels are short (96 samples in the packaged model).  For a
    500,000-sample trace, direct convolution is substantially faster than
    padding both operands to a full-trace FFT.  SciPy's deterministic method
    heuristic retains the FFT path when the kernel is long enough to benefit.
    """

    method = choose_conv_method(x, h, mode="full")
    if method == "direct":
        return np.convolve(x, h, mode="full")[: x.size]
    return fftconvolve(x, h, mode="full")[: x.size]


def _adjoint_fft(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    reversed_h = h[::-1]
    method = choose_conv_method(y, reversed_h, mode="full")
    if method == "direct":
        full = np.convolve(y, reversed_h, mode="full")
    else:
        full = fftconvolve(y, reversed_h, mode="full")
    start = h.size - 1
    return full[start : start + y.size]


def _convolve_kernel_bank(x: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Apply a kernel bank using direct convolution or one shared input FFT."""

    kernels = np.atleast_2d(np.asarray(kernels, dtype=np.float64))
    full_length = x.size + kernels.shape[1] - 1
    method = choose_conv_method(x, kernels[0], mode="full")
    if method == "direct":
        return np.stack([np.convolve(x, kernel, mode="full") for kernel in kernels])
    nfft = next_fast_len(full_length)
    spectrum_x = rfft(x, n=nfft)
    spectrum_h = rfft(kernels, n=nfft, axis=1)
    return irfft(spectrum_h * spectrum_x[None, :], n=nfft, axis=1)[:, :full_length]


def _adjoint_kernel_bank(y: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    kernels = np.atleast_2d(np.asarray(kernels, dtype=np.float64))
    full = _convolve_kernel_bank(y, kernels[:, ::-1])
    start = kernels.shape[1] - 1
    return full[:, start : start + y.size]


def _maximum_adjoint_kernel_bank(y: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Return the maximum bank correlation without a bank-sized output buffer."""

    kernels = np.atleast_2d(np.asarray(kernels, dtype=np.float64))
    method = choose_conv_method(y, kernels[0], mode="full")
    if method != "direct":
        return np.max(_adjoint_kernel_bank(y, kernels), axis=0)
    correlation = _adjoint_fft(y, kernels[0])
    for kernel in kernels[1:]:
        np.maximum(correlation, _adjoint_fft(y, kernel), out=correlation)
    return correlation


def infer_numpy(
    y: np.ndarray,
    parameters: dict[str, Any],
    *,
    kernel_override: np.ndarray | None = None,
    return_history: bool = False,
) -> dict[str, Any]:
    """Run learned finite-depth updates with adaptive direct/FFT convolutions.

    This implementation is mathematically equivalent to the tied PyTorch
    network but is intended for long one-dimensional traces on a CPU.
    """

    if parameters.get("variant") == "alpha_energy_poisson":
        return infer_full_numpy(
            y,
            parameters,
            kernel_override=kernel_override,
            return_history=return_history,
        )
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    h = np.asarray(parameters["kernel"] if kernel_override is None else kernel_override, dtype=np.float64)
    h = h / max(np.linalg.norm(h), np.finfo(float).eps)
    steps = np.asarray(parameters["steps"], dtype=np.float64)
    thresholds = np.asarray(parameters["thresholds"], dtype=np.float64)
    if thresholds.size != steps.size + 1:
        raise ValueError("expected one initialization threshold plus one threshold per layer")

    if kernel_override is None and "initialization_bank" in parameters:
        bank = np.asarray(parameters["initialization_bank"], dtype=np.float64)
        bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), np.finfo(float).eps)
    else:
        bank = h[None, :]
    correlation = _maximum_adjoint_kernel_bank(y, bank)
    radius = int(parameters.get("initialization_peak_radius", 3))
    pooled = maximum_filter1d(correlation, size=2 * radius + 1, mode="constant", cval=-np.inf)
    x = np.maximum(correlation - thresholds[0], 0.0) * (correlation >= pooled - 1e-7)
    history = [x.copy()] if return_history else None
    for step, threshold in zip(steps, thresholds[1:]):
        residual = y - _causal_fft(x, h)
        x = np.maximum(x + step * _adjoint_fft(residual, h) - threshold, 0.0)
        if history is not None:
            history.append(x.copy())
    reconstruction = _causal_fft(x, h)
    result: dict[str, Any] = {"code": x, "reconstruction": reconstruction, "kernel": h}
    if history is not None:
        result["history"] = history
    return result


def _lambda_and_penalty_numpy(alpha: np.ndarray) -> tuple[float, float]:
    occupancy = float(np.clip(np.mean(alpha), 1e-7, 1.0 - 1e-5))
    lambda_delta = float(-np.log1p(-occupancy))
    penalty = float(np.clip(-np.log(max(np.expm1(lambda_delta), 1e-7)), 0.0, 12.0))
    return lambda_delta, penalty


def _gamma_kernel_derivatives_numpy(
    length: int, kappa: float, beta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(length, dtype=np.float64)
    log_t = np.log(np.maximum(t, 1.0))
    raw = np.exp(kappa * log_t - beta * t)
    raw[0] = 0.0
    norm = max(float(np.linalg.norm(raw)), np.finfo(float).eps)
    h = raw / norm
    draw_kappa = raw * log_t
    draw_beta = -raw * t
    dh_kappa = (draw_kappa - h * np.sum(h * draw_kappa)) / norm
    dh_beta = (draw_beta - h * np.sum(h * draw_beta)) / norm
    return h, dh_kappa, dh_beta


def infer_full_numpy(
    y: np.ndarray,
    parameters: dict[str, Any],
    *,
    kernel_override: np.ndarray | None = None,
    return_history: bool = False,
) -> dict[str, Any]:
    """CPU implementation of the occurrence-energy-rate SDO unrolling."""

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    h = np.asarray(parameters["kernel"] if kernel_override is None else kernel_override, dtype=np.float64)
    h = h / max(np.linalg.norm(h), np.finfo(float).eps)
    step_alpha = np.asarray(parameters["steps_alpha"], dtype=np.float64)
    step_energy = np.asarray(parameters["steps_energy"], dtype=np.float64)
    sparsity = np.asarray(parameters["sparsity_scales"], dtype=np.float64)
    step_theta = np.asarray(parameters.get("steps_theta", np.zeros_like(step_alpha)), dtype=np.float64)
    shape_update_mask = np.asarray(
        parameters.get("shape_update_mask", np.ones_like(step_alpha, dtype=bool)),
        dtype=bool,
    )
    if shape_update_mask.shape != step_alpha.shape:
        raise ValueError("shape_update_mask must contain one entry per unrolled layer")
    detection_level = float(np.asarray(parameters["detection_level"]).reshape(-1)[0])
    temperature = float(np.asarray(parameters["temperature"]).reshape(-1)[0])
    kappa = float(parameters.get("kappa", 3.2))
    beta = float(parameters.get("beta", 0.12))
    bounds = parameters.get(
        "kernel_bounds",
        {"kappa_min": 1.5, "kappa_max": 5.5, "beta_min": 0.06, "beta_max": 0.22},
    )
    if kernel_override is None:
        h, dh_kappa, dh_beta = _gamma_kernel_derivatives_numpy(h.size, kappa, beta)
    else:
        dh_kappa = np.zeros_like(h)
        dh_beta = np.zeros_like(h)
    if kernel_override is None and "initialization_bank" in parameters:
        bank = np.asarray(parameters["initialization_bank"], dtype=np.float64)
        bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), np.finfo(float).eps)
    else:
        bank = h[None, :]
    correlation = _maximum_adjoint_kernel_bank(y, bank)
    radius = int(parameters.get("initialization_peak_radius", 3))
    pooled = maximum_filter1d(correlation, size=2 * radius + 1, mode="constant", cval=-np.inf)
    peak_mask = correlation >= pooled - 1e-7
    logits = np.clip((correlation - detection_level) / max(temperature, 1e-6), -50.0, 50.0)
    alpha = (1.0 / (1.0 + np.exp(-logits))) * peak_mask
    energy = np.maximum(correlation, 0.0)
    history = []
    if return_history:
        ld, _ = _lambda_and_penalty_numpy(alpha)
        history.append({"alpha": alpha.copy(), "energy": energy.copy(), "lambda_delta": ld})

    for sa, se, rho, st, update_shape in zip(
        step_alpha, step_energy, sparsity, step_theta, shape_update_mask
    ):
        code = alpha * energy
        grad = _adjoint_fft(_causal_fft(code, h) - y, h)
        _, penalty = _lambda_and_penalty_numpy(alpha)
        alpha = np.clip(alpha - sa * energy * grad - sa * rho * penalty, 0.0, 1.0)
        code = alpha * energy
        grad = _adjoint_fft(_causal_fft(code, h) - y, h)
        energy = np.maximum(energy - se * alpha * grad, 0.0)
        if kernel_override is None and update_shape:
            code = alpha * energy
            shape_terms = _convolve_kernel_bank(code, np.stack([h, dh_kappa, dh_beta]))[:, : y.size]
            residual = shape_terms[0] - y
            grad_kappa = float(np.mean(residual * shape_terms[1]))
            grad_beta = float(np.mean(residual * shape_terms[2]))
            kappa = float(np.clip(kappa - st * grad_kappa, bounds["kappa_min"], bounds["kappa_max"]))
            beta = float(np.clip(beta - st * grad_beta, bounds["beta_min"], bounds["beta_max"]))
            h, dh_kappa, dh_beta = _gamma_kernel_derivatives_numpy(h.size, kappa, beta)
        if return_history:
            ld, _ = _lambda_and_penalty_numpy(alpha)
            history.append({"alpha": alpha.copy(), "energy": energy.copy(), "lambda_delta": ld})
    code = alpha * energy
    occurrence_lambda_delta, _ = _lambda_and_penalty_numpy(alpha)
    lambda_delta = occurrence_lambda_delta
    rate_calibration = parameters.get("rate_calibration")
    if rate_calibration is not None:
        if rate_calibration.get("method") != "waveform_integral_expected_event_area":
            raise ValueError("unsupported rate_calibration method")
        mean_event_area = float(rate_calibration["mean_event_area_scaled"])
        if not np.isfinite(mean_event_area) or mean_event_area <= 0.0:
            raise ValueError("mean_event_area_scaled must be finite and positive")
        expected_events = max(float(np.sum(y)) / mean_event_area, 0.0)
        calibrated_occupancy = float(
            np.clip(expected_events / y.size, 1e-7, 1.0 - 1e-5)
        )
        lambda_delta = float(-np.log1p(-calibrated_occupancy))
    result: dict[str, Any] = {
        "alpha": alpha,
        "energy": energy,
        "code": code,
        "lambda_delta": lambda_delta,
        "occurrence_lambda_delta": occurrence_lambda_delta,
        "reconstruction": _causal_fft(code, h),
        "kernel": h,
        "kappa": kappa,
        "beta": beta,
    }
    if return_history:
        result["history"] = history
    return result


def find_events(
    code: np.ndarray,
    threshold: float,
    *,
    minimum_distance: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a nonnegative relaxed code into one event per local maximum."""

    code = np.asarray(code, dtype=np.float64).reshape(-1)
    positions, properties = find_peaks(
        code,
        height=float(threshold),
        distance=max(1, int(minimum_distance)),
    )
    return positions.astype(np.int64), properties["peak_heights"].astype(np.float64)


def merge_events(
    positions: Iterable[int],
    amplitudes: Iterable[float],
    *,
    window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily merge close detections, retaining the strongest location."""

    p = np.asarray(list(positions), dtype=np.int64)
    a = np.asarray(list(amplitudes), dtype=np.float64)
    if p.size == 0:
        return p, a
    order = np.argsort(p)
    p, a = p[order], a[order]
    out_p: list[int] = []
    out_a: list[float] = []
    start = 0
    while start < p.size:
        stop = start + 1
        while stop < p.size and p[stop] - p[start] <= window:
            stop += 1
        best = start + int(np.argmax(a[start:stop]))
        out_p.append(int(p[best]))
        out_a.append(float(a[start:stop].sum()))
        start = stop
    return np.asarray(out_p, dtype=np.int64), np.asarray(out_a, dtype=np.float64)
