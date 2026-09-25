"""Deterministic fixed-template baselines for sparse pulse recovery.

Both baselines use exactly the same truncated causal convolution operator as
the unrolled model.  The ISTA implementation solves

    min_{x >= 0} 0.5 * ||H x - y||_2^2 + lambda * ||x||_1

with a safe spectral step.  In particular, the nonnegative proximal update
subtracts ``step * lambda`` (not an unscaled lambda), which is a common source
of incorrectly implemented ISTA comparisons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import maximum_filter1d


def _normalise_kernel(kernel: np.ndarray) -> np.ndarray:
    h = np.asarray(kernel, dtype=np.float64).reshape(-1)
    if h.size < 2 or not np.all(np.isfinite(h)):
        raise ValueError("kernel must contain at least two finite samples")
    norm = float(np.linalg.norm(h))
    if norm <= np.finfo(float).eps:
        raise ValueError("kernel norm must be positive")
    return h / norm


class _FFTLinearConvolution:
    """Exact FFT implementation of the finite, truncated operator and adjoint."""

    def __init__(self, length: int, kernel: np.ndarray) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self.length = int(length)
        self.kernel = _normalise_kernel(kernel)
        self.kernel_length = int(self.kernel.size)
        self.fft_length = int(next_fast_len(self.length + self.kernel_length - 1))
        self._kernel_fft = rfft(self.kernel, self.fft_length)
        self._reversed_kernel_fft = rfft(self.kernel[::-1], self.fft_length)

    def forward(self, code: np.ndarray) -> np.ndarray:
        x = np.asarray(code, dtype=np.float64).reshape(-1)
        if x.size != self.length:
            raise ValueError("code length does not match operator length")
        full = irfft(rfft(x, self.fft_length) * self._kernel_fft, self.fft_length)
        return full[: self.length].copy()

    def adjoint(self, residual: np.ndarray) -> np.ndarray:
        y = np.asarray(residual, dtype=np.float64).reshape(-1)
        if y.size != self.length:
            raise ValueError("residual length does not match operator length")
        full = irfft(
            rfft(y, self.fft_length) * self._reversed_kernel_fft,
            self.fft_length,
        )
        start = self.kernel_length - 1
        return full[start : start + self.length].copy()

    @property
    def lipschitz_upper_bound(self) -> float:
        # The zero-padded circular embedding contains the finite convolution
        # matrix as a submatrix, so this is a safe bound on ||H||_2^2.
        value = float(np.max(np.abs(self._kernel_fft) ** 2))
        return max(value, np.finfo(float).eps)


def causal_convolution_numpy(code: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply the same finite causal convolution used by ``FullSDOUnroll``."""

    x = np.asarray(code, dtype=np.float64).reshape(-1)
    return _FFTLinearConvolution(x.size, kernel).forward(x)


def adjoint_convolution_numpy(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply the exact adjoint of :func:`causal_convolution_numpy`."""

    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    return _FFTLinearConvolution(y.size, kernel).adjoint(y)


def robust_noise_sigma(signal: np.ndarray) -> float:
    """Estimate white-noise sigma from first differences using a robust MAD."""

    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    if y.size < 2:
        return 0.0
    differences = np.diff(y)
    centred = differences - np.median(differences)
    sigma = float(np.median(np.abs(centred)) / (0.6744897501960817 * np.sqrt(2.0)))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        sigma = float(np.std(differences, ddof=0) / np.sqrt(2.0))
    return max(sigma, 0.0)


def connected_component_amplitudes(
    code: np.ndarray,
    positions: np.ndarray,
    *,
    maximum_radius: int | None = None,
) -> np.ndarray:
    """Sum each detected peak's contiguous positive support component.

    Finite-iteration convolutional ISTA often represents one physical pulse
    by a short contiguous cluster of nonnegative shifted coefficients.  Its
    physically relevant amplitude is the cluster sum, not the largest entry.
    Midpoints partition a component if it contains multiple detected peaks,
    preventing double counting.  Sparse one-sample codes are unchanged.
    """

    values = np.asarray(code, dtype=np.float64).reshape(-1)
    peaks = np.asarray(positions, dtype=np.int64).reshape(-1)
    if peaks.size == 0:
        return np.empty(0, dtype=np.float64)
    if np.any(peaks < 0) or np.any(peaks >= values.size) or np.any(np.diff(peaks) <= 0):
        raise ValueError("positions must be strictly increasing valid code indices")
    radius = values.size if maximum_radius is None else int(maximum_radius)
    if radius < 0:
        raise ValueError("maximum_radius must be nonnegative")
    positive_floor = max(np.finfo(float).eps, float(np.max(values)) * 1e-12)
    amplitudes = np.empty(peaks.size, dtype=np.float64)
    for index, peak in enumerate(peaks):
        left_partition = 0 if index == 0 else (int(peaks[index - 1]) + int(peak)) // 2 + 1
        right_partition = (
            values.size
            if index + 1 == peaks.size
            else (int(peak) + int(peaks[index + 1])) // 2 + 1
        )
        left_limit = max(left_partition, int(peak) - radius)
        right_limit = min(right_partition, int(peak) + radius + 1)
        left = int(peak)
        while left > left_limit and values[left - 1] > positive_floor:
            left -= 1
        right = int(peak) + 1
        while right < right_limit and values[right] > positive_floor:
            right += 1
        amplitudes[index] = float(values[left:right].sum())
    return amplitudes


def matched_filter(
    signal: np.ndarray,
    kernel: np.ndarray,
    *,
    peak_radius: int = 3,
) -> dict[str, Any]:
    """Return a nonnegative, locally suppressed matched-filter estimate.

    Because the kernel is L2-normalised, the adjoint response is also the
    isolated-pulse coefficient estimate.  Only local maxima are retained;
    the final detection threshold is deliberately left to a validation set.
    """

    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    operator = _FFTLinearConvolution(y.size, kernel)
    correlation = operator.adjoint(y)
    radius = max(0, int(peak_radius))
    if radius:
        local_maximum = maximum_filter1d(
            correlation,
            size=2 * radius + 1,
            mode="constant",
            cval=-np.inf,
        )
        keep = correlation >= local_maximum - 1e-12
    else:
        keep = np.ones_like(correlation, dtype=bool)
    code = np.where(keep, np.maximum(correlation, 0.0), 0.0)
    return {
        "score": code,
        "code": code,
        "reconstruction": operator.forward(code),
        "kernel": operator.kernel,
    }


def nonnegative_ista(
    signal: np.ndarray,
    kernel: np.ndarray,
    *,
    n_iterations: int = 80,
    lambda_value: float | None = None,
    lambda_factor: float = 1.0,
    step_safety: float = 0.98,
    initial_code: np.ndarray | None = None,
    return_objective: bool = False,
) -> dict[str, Any]:
    """Run fixed-iteration, nonnegative ISTA with a safe spectral step.

    If ``lambda_value`` is omitted, a deterministic universal threshold is
    formed from a robust per-trace noise estimate.  This rule is fixed before
    evaluation; only the downstream event threshold should be tuned on the
    validation split.
    """

    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    if n_iterations < 1:
        raise ValueError("n_iterations must be positive")
    if lambda_factor < 0:
        raise ValueError("lambda_factor must be nonnegative")
    if not 0.0 < step_safety < 1.0:
        raise ValueError("step_safety must lie strictly between zero and one")

    operator = _FFTLinearConvolution(y.size, kernel)
    noise_sigma = robust_noise_sigma(y)
    if lambda_value is None:
        regularisation = float(
            lambda_factor * noise_sigma * np.sqrt(2.0 * np.log(max(y.size, 2)))
        )
    else:
        regularisation = float(lambda_value)
    if not np.isfinite(regularisation) or regularisation < 0:
        raise ValueError("lambda must be finite and nonnegative")

    step = float(step_safety / operator.lipschitz_upper_bound)
    if initial_code is None:
        code = np.zeros(y.size, dtype=np.float64)
    else:
        code = np.maximum(np.asarray(initial_code, dtype=np.float64).reshape(-1), 0.0)
        if code.size != y.size:
            raise ValueError("initial_code length does not match signal")

    objective: list[float] = []
    for _ in range(int(n_iterations)):
        residual = operator.forward(code) - y
        gradient = operator.adjoint(residual)
        # Correct nonnegative proximal-gradient update: the shrinkage is
        # scaled by the gradient step.
        code = np.maximum(code - step * gradient - step * regularisation, 0.0)
        if return_objective:
            residual_after = operator.forward(code) - y
            objective.append(
                float(0.5 * np.dot(residual_after, residual_after) + regularisation * code.sum())
            )

    result: dict[str, Any] = {
        "score": code,
        "code": code,
        "reconstruction": operator.forward(code),
        "kernel": operator.kernel,
        "lambda": regularisation,
        "noise_sigma": noise_sigma,
        "step": step,
        "iterations": int(n_iterations),
    }
    if return_objective:
        result["objective"] = np.asarray(objective, dtype=np.float64)
    return result


def adaptive_deconvolution(
    signal: np.ndarray,
    kernel: np.ndarray,
    *,
    scale: float = 2.0,
    floor: float = 0.02,
    refit: bool = False,
) -> dict[str, Any]:
    """Untrained, signal-adaptive regularized deconvolution (no learned quantity).

    The Wiener-regularized inverse of the L2-normalised response is applied to the
    signal on zero-padded (linear-lag) transforms, with regularization
    ``scale * sigma^2 / max(mean(y^2) - sigma^2, floor * sigma^2)`` and ``sigma``
    the robust per-trace noise estimate; the nonnegative part is the event score.
    This is the untrained deconvolution probe of EXP-21, used as a comparator.

    With ``refit`` the amplitudes of all positive local maxima of that score are refitted by
    nonnegative least squares with the same response, as in the second phase of the
    alternating solver and the final step of the per-atom estimator.
    """

    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    h = _normalise_kernel(kernel)
    n_fft = 1 << (y.size + h.size - 2).bit_length()
    transfer = np.fft.rfft(h, n_fft)
    sigma2 = robust_noise_sigma(y) ** 2
    eps = scale * sigma2 / max(float(np.mean(y * y)) - sigma2, floor * sigma2 + 1e-12)
    deconvolved = np.fft.irfft(
        np.conj(transfer) * np.fft.rfft(y, n_fft) / (np.abs(transfer) ** 2 + eps), n_fft
    )[: y.size]
    code = np.maximum(deconvolved, 0.0)
    if refit:
        from scipy.optimize import nnls
        from scipy.signal import find_peaks

        support, _ = find_peaks(code, height=np.nextafter(0.0, 1.0))
        refitted = np.zeros_like(code)
        if support.size:
            design = np.zeros((y.size, support.size), dtype=np.float64)
            for column, position in enumerate(support):
                stop = min(y.size, int(position) + h.size)
                design[position:stop, column] = h[: stop - position]
            refitted[support] = nnls(design, y)[0]
        code = refitted
    operator = _FFTLinearConvolution(y.size, h)
    return {
        "score": code,
        "code": code,
        "reconstruction": operator.forward(code),
        "kernel": operator.kernel,
        "noise_sigma": float(np.sqrt(sigma2)),
        "regularization": float(eps),
    }


__all__ = [
    "adaptive_deconvolution",
    "adjoint_convolution_numpy",
    "causal_convolution_numpy",
    "connected_component_amplitudes",
    "matched_filter",
    "nonnegative_ista",
    "robust_noise_sigma",
]
