"""Differentiable finite-depth unrolling of the SDO sparse-code update.

The network keeps the causal convolutional forward model explicit.  Only a
small set of physically interpretable quantities is learned: a shared Gamma
pulse shape and one positive step size and shrinkage threshold per layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .physics import gamma_kernel


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def causal_convolution(x: Tensor, h: Tensor) -> Tensor:
    """Apply the truncated causal convolution Hx with output length len(x)."""

    if x.ndim != 3 or x.shape[1] != 1:
        raise ValueError("x must have shape (batch, 1, samples)")
    weight = h.reshape(1, 1, -1).flip(-1)
    return F.conv1d(F.pad(x, (h.numel() - 1, 0)), weight)


def adjoint_convolution(y: Tensor, h: Tensor) -> Tensor:
    """Apply the exact adjoint H^T for :func:`causal_convolution`."""

    if y.ndim != 3 or y.shape[1] != 1:
        raise ValueError("y must have shape (batch, 1, samples)")
    weight = h.reshape(1, 1, -1)
    return F.conv1d(F.pad(y, (0, h.numel() - 1)), weight)


def causal_convolution_batched(x: Tensor, h: Tensor) -> Tensor:
    """Causal convolution for one kernel per batch item."""

    batch, channels, samples = x.shape
    if channels != 1 or h.ndim != 2 or h.shape[0] != batch:
        raise ValueError("expected x=(batch,1,samples) and h=(batch,kernel)")
    length = h.shape[1]
    grouped = F.pad(x, (length - 1, 0)).reshape(1, batch, samples + length - 1)
    out = F.conv1d(grouped, h[:, None, :].flip(-1), groups=batch)
    return out.reshape(batch, 1, samples)


def adjoint_convolution_batched(y: Tensor, h: Tensor) -> Tensor:
    """Exact adjoint of :func:`causal_convolution_batched`."""

    batch, channels, samples = y.shape
    if channels != 1 or h.ndim != 2 or h.shape[0] != batch:
        raise ValueError("expected y=(batch,1,samples) and h=(batch,kernel)")
    length = h.shape[1]
    grouped = F.pad(y, (0, length - 1)).reshape(1, batch, samples + length - 1)
    out = F.conv1d(grouped, h[:, None, :], groups=batch)
    return out.reshape(batch, 1, samples)


def gamma_kernel_with_derivatives(
    t: Tensor, kappa: Tensor, beta: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """L2-normalized Gamma kernels and analytic parameter derivatives."""

    kappa = kappa.reshape(-1, 1)
    beta = beta.reshape(-1, 1)
    t = t.reshape(1, -1).to(dtype=kappa.dtype, device=kappa.device)
    log_t = torch.log(torch.clamp(t, min=1.0))
    raw = torch.exp(kappa * log_t - beta * t)
    raw = torch.where(t > 0, raw, torch.zeros_like(raw))
    norm = torch.clamp(torch.linalg.vector_norm(raw, dim=1, keepdim=True), min=1e-8)
    h = raw / norm
    draw_kappa = raw * log_t
    draw_beta = -raw * t
    dh_kappa = (draw_kappa - h * torch.sum(h * draw_kappa, dim=1, keepdim=True)) / norm
    dh_beta = (draw_beta - h * torch.sum(h * draw_beta, dim=1, keepdim=True)) / norm
    return h, dh_kappa, dh_beta


@dataclass(frozen=True)
class KernelBounds:
    kappa_min: float = 1.5
    kappa_max: float = 5.5
    beta_min: float = 0.06
    beta_max: float = 0.22


class PhysicsGammaKernel(nn.Module):
    """Positive Gamma pulse shape with bounded, identifiable parameters."""

    def __init__(
        self,
        length: int = 128,
        init_kappa: float = 3.2,
        init_beta: float = 0.12,
        bounds: KernelBounds | None = None,
    ) -> None:
        super().__init__()
        self.length = int(length)
        self.bounds = bounds or KernelBounds()
        bk = self.bounds
        pk = (init_kappa - bk.kappa_min) / (bk.kappa_max - bk.kappa_min)
        pb = (init_beta - bk.beta_min) / (bk.beta_max - bk.beta_min)
        self.raw_kappa = nn.Parameter(torch.tensor(_logit(pk), dtype=torch.float32))
        self.raw_beta = nn.Parameter(torch.tensor(_logit(pb), dtype=torch.float32))
        self.register_buffer("t", torch.arange(self.length, dtype=torch.float32))

    def physical_parameters(self) -> tuple[Tensor, Tensor]:
        bk = self.bounds
        kappa = bk.kappa_min + (bk.kappa_max - bk.kappa_min) * torch.sigmoid(self.raw_kappa)
        beta = bk.beta_min + (bk.beta_max - bk.beta_min) * torch.sigmoid(self.raw_beta)
        return kappa, beta

    def forward(self) -> Tensor:
        kappa, beta = self.physical_parameters()
        t = self.t
        log_h = kappa * torch.log(torch.clamp(t, min=1.0)) - beta * t
        h = torch.exp(log_h)
        h = torch.where(t > 0, h, torch.zeros_like(h))
        return h / torch.clamp(torch.linalg.vector_norm(h), min=1e-8)


class SDOUnroll(nn.Module):
    """Finite-depth nonnegative proximal-gradient network.

    A matched-adjoint initialization is followed by ``n_layers`` learned SDO
    sparse-code updates.  The data operator and its adjoint remain tied, so a
    trained model can be inspected and can accept a measured plug-in template.
    """

    def __init__(
        self,
        n_layers: int = 6,
        kernel_length: int = 128,
        init_kappa: float = 3.2,
        init_beta: float = 0.12,
        init_step: float = 0.035,
        max_step: float = 0.20,
        init_threshold: float = 0.015,
        initialization_peak_radius: int = 3,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        self.n_layers = int(n_layers)
        self.max_step = float(max_step)
        self.initialization_peak_radius = int(initialization_peak_radius)
        self.kernel = PhysicsGammaKernel(kernel_length, init_kappa, init_beta)
        p_step = init_step / self.max_step
        self.raw_steps = nn.Parameter(
            torch.full((self.n_layers,), _logit(p_step), dtype=torch.float32)
        )
        # softplus^{-1}(x)
        raw_threshold = math.log(math.expm1(init_threshold))
        self.raw_thresholds = nn.Parameter(
            torch.full((self.n_layers + 1,), raw_threshold, dtype=torch.float32)
        )

    def constrained_parameters(self) -> tuple[Tensor, Tensor]:
        steps = self.max_step * torch.sigmoid(self.raw_steps)
        thresholds = F.softplus(self.raw_thresholds)
        return steps, thresholds

    def forward(
        self,
        y: Tensor,
        *,
        kernel_override: Tensor | None = None,
        return_history: bool = False,
    ) -> dict[str, Tensor | list[Tensor]]:
        if y.ndim == 2:
            y = y[:, None, :]
        if y.ndim != 3 or y.shape[1] != 1:
            raise ValueError("y must have shape (batch, samples) or (batch, 1, samples)")

        h = self.kernel() if kernel_override is None else kernel_override.flatten()
        h = h.to(device=y.device, dtype=y.dtype)
        h = h / torch.clamp(torch.linalg.vector_norm(h), min=1e-8)
        steps, thresholds = self.constrained_parameters()
        steps = steps.to(dtype=y.dtype)
        thresholds = thresholds.to(dtype=y.dtype)

        correlation = adjoint_convolution(y, h)
        # SDO ultimately interprets one local activation as one physical event.
        # A short non-maximum-suppression initialization prevents the broad
        # autocorrelation lobe from being represented by many adjacent atoms.
        radius = self.initialization_peak_radius
        pooled = F.max_pool1d(correlation, kernel_size=2 * radius + 1, stride=1, padding=radius)
        peak_mask = correlation >= pooled - 1e-7
        x = F.relu(correlation - thresholds[0]) * peak_mask.to(correlation.dtype)
        history: list[Tensor] = [x] if return_history else []
        for layer in range(self.n_layers):
            residual = y - causal_convolution(x, h)
            x = F.relu(x + steps[layer] * adjoint_convolution(residual, h) - thresholds[layer + 1])
            if return_history:
                history.append(x)
        reconstruction = causal_convolution(x, h)
        kappa, beta = self.kernel.physical_parameters()
        out: dict[str, Any] = {
            "code": x,
            "reconstruction": reconstruction,
            "kernel": h,
            "steps": steps,
            "thresholds": thresholds,
            "kappa": kappa,
            "beta": beta,
        }
        if return_history:
            out["history"] = history
        return out

    def export_parameters(self) -> dict[str, Any]:
        """Return a JSON-serializable inference representation."""

        self.eval()
        with torch.no_grad():
            steps, thresholds = self.constrained_parameters()
            kappa, beta = self.kernel.physical_parameters()
            h = self.kernel()
        return {
            "format_version": 1,
            "model": "SDOUnroll",
            "n_layers": self.n_layers,
            "initialization_peak_radius": self.initialization_peak_radius,
            "kernel_length": int(h.numel()),
            "kernel_normalization": "l2",
            "kappa": float(kappa.cpu()),
            "beta": float(beta.cpu()),
            "kernel": h.cpu().numpy().tolist(),
            "steps": steps.cpu().numpy().tolist(),
            "thresholds": thresholds.cpu().numpy().tolist(),
        }


class FullSDOUnroll(nn.Module):
    """Unroll the occurrence, energy, and analytical rate blocks of SDO.

    The per-trace variables are an occurrence relaxation ``alpha`` in [0, 1],
    a nonnegative pulse-energy coefficient ``energy``, and the dimensionless
    per-sample arrival rate ``lambda_delta``.  A bounded Gamma dictionary is
    learned offline and remains visible at inference.  This is the deployable
    finite-depth counterpart to the corresponding alternating SDO blocks.
    """

    def __init__(
        self,
        n_layers: int = 6,
        kernel_length: int = 128,
        init_kappa: float = 3.2,
        init_beta: float = 0.12,
        init_step_alpha: float = 0.004,
        init_step_energy: float = 0.035,
        max_step_alpha: float = 0.04,
        max_step_energy: float = 0.20,
        init_sparsity_scale: float = 0.08,
        init_step_theta: float = 0.01,
        max_step_theta: float = 0.10,
        init_detection_level: float = 0.12,
        init_temperature: float = 0.04,
        initialization_peak_radius: int = 3,
    ) -> None:
        super().__init__()
        self.n_layers = int(n_layers)
        self.initialization_peak_radius = int(initialization_peak_radius)
        self.max_step_alpha = float(max_step_alpha)
        self.max_step_energy = float(max_step_energy)
        self.max_step_theta = float(max_step_theta)
        self.kernel = PhysicsGammaKernel(kernel_length, init_kappa, init_beta)
        # A small fixed physics bank makes onset initialization robust to the
        # pulse-to-pulse shape spread used by SDO.  The central reconstruction
        # kernel remains learned and fully interpretable.
        bank = np.stack(
            [
                gamma_kernel(kernel_length, kappa, beta, normalization="l2")
                for kappa in (2.8, 3.2, 3.6)
                for beta in (0.09, 0.12, 0.15)
            ]
        )
        self.register_buffer("initialization_bank", torch.from_numpy(bank))
        self.raw_steps_alpha = nn.Parameter(
            torch.full((n_layers,), _logit(init_step_alpha / max_step_alpha), dtype=torch.float32)
        )
        self.raw_steps_energy = nn.Parameter(
            torch.full((n_layers,), _logit(init_step_energy / max_step_energy), dtype=torch.float32)
        )
        self.raw_sparsity_scales = nn.Parameter(
            torch.full((n_layers,), math.log(math.expm1(init_sparsity_scale)), dtype=torch.float32)
        )
        self.raw_steps_theta = nn.Parameter(
            torch.full((n_layers,), _logit(init_step_theta / max_step_theta), dtype=torch.float32)
        )
        self.raw_detection_level = nn.Parameter(
            torch.tensor(math.log(math.expm1(init_detection_level)), dtype=torch.float32)
        )
        self.raw_temperature = nn.Parameter(
            torch.tensor(math.log(math.expm1(init_temperature)), dtype=torch.float32)
        )

    def constrained_parameters(self) -> dict[str, Tensor]:
        return {
            "steps_alpha": self.max_step_alpha * torch.sigmoid(self.raw_steps_alpha),
            "steps_energy": self.max_step_energy * torch.sigmoid(self.raw_steps_energy),
            "sparsity_scales": F.softplus(self.raw_sparsity_scales),
            "steps_theta": self.max_step_theta * torch.sigmoid(self.raw_steps_theta),
            "detection_level": F.softplus(self.raw_detection_level),
            "temperature": F.softplus(self.raw_temperature) + 1e-4,
        }

    @staticmethod
    def _lambda_and_penalty(alpha: Tensor) -> tuple[Tensor, Tensor]:
        occupancy = torch.clamp(alpha.mean(dim=-1, keepdim=True), 1e-7, 1.0 - 1e-5)
        lambda_delta = -torch.log1p(-occupancy)
        # r(lambda) = -log(exp(lambda_delta)-1), clipped only for numerical
        # stability; the intended operating regime has lambda_delta << 1.
        penalty = -torch.log(torch.clamp(torch.expm1(lambda_delta), min=1e-7))
        return lambda_delta, torch.clamp(penalty, min=0.0, max=12.0)

    def forward(
        self,
        y: Tensor,
        *,
        kernel_override: Tensor | None = None,
        return_history: bool = False,
    ) -> dict[str, Any]:
        if y.ndim == 2:
            y = y[:, None, :]
        if y.ndim != 3 or y.shape[1] != 1:
            raise ValueError("y must have shape (batch, samples) or (batch, 1, samples)")
        initial_h = self.kernel() if kernel_override is None else kernel_override.flatten()
        initial_h = initial_h.to(device=y.device, dtype=y.dtype)
        initial_h = initial_h / torch.clamp(torch.linalg.vector_norm(initial_h), min=1e-8)
        p = {k: v.to(dtype=y.dtype) for k, v in self.constrained_parameters().items()}

        batch = y.shape[0]
        initial_kappa, initial_beta = self.kernel.physical_parameters()
        kappa = initial_kappa.to(dtype=y.dtype).expand(batch).clone()
        beta = initial_beta.to(dtype=y.dtype).expand(batch).clone()
        if kernel_override is None:
            h, dh_kappa, dh_beta = gamma_kernel_with_derivatives(self.kernel.t, kappa, beta)
        else:
            h = initial_h[None, :].expand(batch, -1)
            dh_kappa = dh_beta = torch.zeros_like(h)

        if kernel_override is None:
            bank = self.initialization_bank.to(device=y.device, dtype=y.dtype)
        else:
            bank = initial_h[None, :]
        correlation = torch.stack([adjoint_convolution(y, atom) for atom in bank], dim=0).amax(dim=0)
        radius = self.initialization_peak_radius
        pooled = F.max_pool1d(correlation, kernel_size=2 * radius + 1, stride=1, padding=radius)
        peak_mask = (correlation >= pooled - 1e-7).to(y.dtype)
        alpha = torch.sigmoid((correlation - p["detection_level"]) / p["temperature"]) * peak_mask
        energy = F.relu(correlation)
        history: list[dict[str, Tensor]] = []
        if return_history:
            ld, _ = self._lambda_and_penalty(alpha)
            history.append({"alpha": alpha, "energy": energy, "lambda_delta": ld})

        for layer in range(self.n_layers):
            code = alpha * energy
            grad_code = adjoint_convolution_batched(causal_convolution_batched(code, h) - y, h)
            lambda_delta, poisson_penalty = self._lambda_and_penalty(alpha)
            alpha = torch.clamp(
                alpha
                - p["steps_alpha"][layer] * energy * grad_code
                - p["steps_alpha"][layer] * p["sparsity_scales"][layer] * poisson_penalty,
                min=0.0,
                max=1.0,
            )
            code = alpha * energy
            grad_code = adjoint_convolution_batched(causal_convolution_batched(code, h) - y, h)
            energy = F.relu(energy - p["steps_energy"][layer] * alpha * grad_code)
            if kernel_override is None:
                code = alpha * energy
                residual = causal_convolution_batched(code, h) - y
                dy_kappa = causal_convolution_batched(code, dh_kappa)
                dy_beta = causal_convolution_batched(code, dh_beta)
                grad_kappa = torch.mean(residual * dy_kappa, dim=(1, 2))
                grad_beta = torch.mean(residual * dy_beta, dim=(1, 2))
                bounds = self.kernel.bounds
                kappa = torch.clamp(
                    kappa - p["steps_theta"][layer] * grad_kappa,
                    min=bounds.kappa_min,
                    max=bounds.kappa_max,
                )
                beta = torch.clamp(
                    beta - p["steps_theta"][layer] * grad_beta,
                    min=bounds.beta_min,
                    max=bounds.beta_max,
                )
                h, dh_kappa, dh_beta = gamma_kernel_with_derivatives(self.kernel.t, kappa, beta)
            if return_history:
                ld, _ = self._lambda_and_penalty(alpha)
                history.append({"alpha": alpha, "energy": energy, "lambda_delta": ld})

        code = alpha * energy
        reconstruction = causal_convolution_batched(code, h)
        lambda_delta, _ = self._lambda_and_penalty(alpha)
        out: dict[str, Any] = {
            "alpha": alpha,
            "energy": energy,
            "code": code,
            "reconstruction": reconstruction,
            "lambda_delta": lambda_delta,
            "kernel": h,
            "kappa": kappa,
            "beta": beta,
            **p,
        }
        if return_history:
            out["history"] = history
        return out

    def export_parameters(self) -> dict[str, Any]:
        self.eval()
        with torch.no_grad():
            p = self.constrained_parameters()
            kappa, beta = self.kernel.physical_parameters()
            h = self.kernel()
        return {
            "format_version": 1,
            "model": "FullSDOUnroll",
            "variant": "alpha_energy_poisson",
            "n_layers": self.n_layers,
            "initialization_peak_radius": self.initialization_peak_radius,
            "kernel_length": int(h.numel()),
            "kernel_normalization": "l2",
            "kappa": float(kappa.cpu()),
            "beta": float(beta.cpu()),
            "kernel": h.cpu().numpy().tolist(),
            "initialization_bank": self.initialization_bank.cpu().numpy().tolist(),
            "kernel_bounds": {
                "kappa_min": self.kernel.bounds.kappa_min,
                "kappa_max": self.kernel.bounds.kappa_max,
                "beta_min": self.kernel.bounds.beta_min,
                "beta_max": self.kernel.bounds.beta_max,
            },
            **{key: value.cpu().numpy().tolist() for key, value in p.items()},
        }


def full_sdo_training_loss(
    output: dict[str, Any],
    y: Tensor,
    x_true: Tensor,
    *,
    tolerance: int = 5,
    occurrence_weight: float = 1.0,
    energy_weight: float = 0.35,
    reconstruction_weight: float = 0.30,
    rate_weight: float = 0.15,
    count_weight: float = 0.0,
    transport_weight: float = 0.0,
    false_activity_weight: float = 8.0,
    kernel_prior_weight: float = 2e-3,
    prior_kappa: float = 3.2,
    prior_beta: float = 0.12,
) -> tuple[Tensor, dict[str, float]]:
    """Tolerance-aware joint loss for occurrence, energy, rate, and trace.

    ``count_weight`` penalizes the relaxed occurrence mass directly.  The
    optional one-dimensional transport term compares cumulative occurrence
    mass with cumulative event truth.  Unlike tolerance max-pooling alone,
    this term cannot let one prediction account for several nearby events,
    which makes it useful when training for pile-up without changing the
    interpretable SDO state variables.
    """

    if y.ndim == 2:
        y = y[:, None, :]
    if x_true.ndim == 2:
        x_true = x_true[:, None, :]
    alpha = output["alpha"]
    code = output["code"]
    reconstruction = output["reconstruction"]
    truth_mask = x_true > 0
    width = 2 * tolerance + 1
    pooled_alpha = F.max_pool1d(alpha, width, stride=1, padding=tolerance)
    pooled_code = F.max_pool1d(code, width, stride=1, padding=tolerance)
    neighborhood = F.max_pool1d(truth_mask.to(y.dtype), width, stride=1, padding=tolerance) > 0

    if torch.any(truth_mask):
        occurrence_hit = F.binary_cross_entropy(
            torch.clamp(pooled_alpha[truth_mask], 1e-6, 1.0 - 1e-6),
            torch.ones_like(pooled_alpha[truth_mask]),
        )
        energy = F.smooth_l1_loss(pooled_code[truth_mask], x_true[truth_mask], beta=0.1)
    else:
        occurrence_hit = alpha.sum() * 0.0
        energy = code.sum() * 0.0
    false_alpha = alpha[~neighborhood]
    false_activity = false_alpha.mean() if false_alpha.numel() else alpha.sum() * 0.0
    occurrence = occurrence_hit + false_activity_weight * false_activity
    fidelity = F.mse_loss(reconstruction, y)
    true_occupancy = truth_mask.to(y.dtype).mean(dim=-1, keepdim=True)
    true_lambda_delta = -torch.log1p(-torch.clamp(true_occupancy, max=1.0 - 1e-5))
    rate = F.smooth_l1_loss(
        torch.log1p(output["lambda_delta"]), torch.log1p(true_lambda_delta), beta=0.02
    )
    true_count = truth_mask.to(y.dtype).sum(dim=-1, keepdim=True)
    predicted_count = alpha.sum(dim=-1, keepdim=True)
    count = F.smooth_l1_loss(predicted_count, true_count, beta=0.5)
    normalized_alpha = alpha * (
        true_count / torch.clamp(predicted_count, min=torch.finfo(alpha.dtype).eps)
    )
    transport = torch.mean(
        torch.abs(
            torch.cumsum(normalized_alpha, dim=-1)
            - torch.cumsum(truth_mask.to(y.dtype), dim=-1)
        )
    )
    kappa, beta = output["kappa"], output["beta"]
    prior = torch.mean((kappa - prior_kappa).square() + 25.0 * (beta - prior_beta).square())
    loss = (
        occurrence_weight * occurrence
        + energy_weight * energy
        + reconstruction_weight * fidelity
        + rate_weight * rate
        + count_weight * count
        + transport_weight * transport
        + kernel_prior_weight * prior
    )
    return loss, {
        "loss": float(loss.detach().cpu()),
        "occurrence": float(occurrence.detach().cpu()),
        "energy": float(energy.detach().cpu()),
        "reconstruction": float(fidelity.detach().cpu()),
        "rate": float(rate.detach().cpu()),
        "count": float(count.detach().cpu()),
        "transport": float(transport.detach().cpu()),
        "kernel_prior": float(prior.detach().cpu()),
    }


def training_loss(
    output: dict[str, Tensor | list[Tensor]],
    y: Tensor,
    x_true: Tensor,
    *,
    event_weight: float = 24.0,
    code_weight: float = 1.0,
    reconstruction_weight: float = 0.25,
    sparsity_weight: float = 2e-4,
    kernel_prior_weight: float = 2e-3,
    prior_kappa: float = 3.2,
    prior_beta: float = 0.12,
) -> tuple[Tensor, dict[str, float]]:
    """Supervised sparse-code loss plus data fidelity and weak physics prior."""

    if y.ndim == 2:
        y = y[:, None, :]
    if x_true.ndim == 2:
        x_true = x_true[:, None, :]
    x_hat = output["code"]
    y_hat = output["reconstruction"]
    assert isinstance(x_hat, Tensor) and isinstance(y_hat, Tensor)
    event_mask = x_true > 0
    # Pulse-shape variability can shift the maximum of a matched correlation by
    # a few samples even when the physical onset is recovered correctly.  Match
    # the strongest estimate in the same +/-5-sample tolerance later used by
    # the event metric, and penalize activations outside any tolerance region.
    pooled_hat = F.max_pool1d(x_hat, kernel_size=11, stride=1, padding=5)
    if torch.any(event_mask):
        event_amplitude = F.smooth_l1_loss(
            pooled_hat[event_mask], x_true[event_mask], reduction="mean", beta=0.1
        )
    else:
        event_amplitude = x_hat.sum() * 0.0
    event_neighborhood = F.max_pool1d(event_mask.to(x_hat.dtype), kernel_size=11, stride=1, padding=5) > 0
    outside = x_hat[~event_neighborhood]
    false_activity = outside.mean() if outside.numel() else x_hat.sum() * 0.0
    code = event_amplitude + event_weight * false_activity
    reconstruction = F.mse_loss(y_hat, y)
    sparsity = x_hat.mean()
    kappa = output["kappa"]
    beta = output["beta"]
    assert isinstance(kappa, Tensor) and isinstance(beta, Tensor)
    prior = (kappa - prior_kappa).square() + 25.0 * (beta - prior_beta).square()
    loss = (
        code_weight * code
        + reconstruction_weight * reconstruction
        + sparsity_weight * sparsity
        + kernel_prior_weight * prior
    )
    parts = {
        "loss": float(loss.detach().cpu()),
        "code": float(code.detach().cpu()),
        "reconstruction": float(reconstruction.detach().cpu()),
        "sparsity": float(sparsity.detach().cpu()),
        "kernel_prior": float(prior.detach().cpu()),
    }
    return loss, parts
