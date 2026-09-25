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


# ---------------------------------------------------------------------------
# Per-atom unrolled SDO with signal-adaptive deconvolution preconditioning
# ---------------------------------------------------------------------------


def per_atom_kernels(t: Tensor, kappa: Tensor, beta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """L2-normalized Gamma kernels and parameter derivatives for every atom.

    ``kappa`` and ``beta`` have shape (batch, atoms); the three outputs have shape
    (batch, atoms, kernel_length).
    """

    batch, atoms = kappa.shape
    h, dh_kappa, dh_beta = gamma_kernel_with_derivatives(t, kappa.reshape(-1), beta.reshape(-1))
    shape = (batch, atoms, -1)
    return h.reshape(shape), dh_kappa.reshape(shape), dh_beta.reshape(shape)


def per_atom_synthesis(code: Tensor, kernels: Tensor) -> Tensor:
    """Apply D_Theta: atom m places its own kernel at sample m (causal, truncated)."""

    batch, atoms, length = kernels.shape
    contributions = code.reshape(batch, atoms, 1) * kernels
    full = F.fold(
        contributions.transpose(1, 2),
        output_size=(1, atoms + length - 1),
        kernel_size=(1, length),
    )
    return full.reshape(batch, 1, atoms + length - 1)[..., :atoms]


def residual_windows(residual: Tensor, length: int) -> Tensor:
    """Return r[m : m + length] for every atom m, shape (batch, atoms, length)."""

    batch, _, samples = residual.shape
    padded = F.pad(residual, (0, length - 1)).reshape(batch, 1, 1, samples + length - 1)
    return F.unfold(padded, kernel_size=(1, length)).transpose(1, 2)


def per_atom_analysis(residual: Tensor, kernels: Tensor) -> Tensor:
    """Exact adjoint D_Theta^T of :func:`per_atom_synthesis`."""

    windows = residual_windows(residual, kernels.shape[-1])
    return (windows * kernels).sum(dim=-1).unsqueeze(1)


def robust_noise_sigma_torch(y: Tensor) -> Tensor:
    """Per-trace MAD noise estimate from first differences.

    Matches :func:`sdo_unroll.baselines.robust_noise_sigma` for traces with an
    odd number of first differences (every trace used here has 256 samples).
    """

    differences = torch.diff(y, dim=-1)
    median = differences.median(dim=-1, keepdim=True).values
    mad = (differences - median).abs().median(dim=-1, keepdim=True).values
    sigma = mad / (0.6744897501960817 * math.sqrt(2.0))
    fallback = differences.std(dim=-1, keepdim=True, unbiased=False) / math.sqrt(2.0)
    return torch.where(sigma > 1e-12, sigma, fallback)


def wiener_regularization(y: Tensor, floor: float = 0.02) -> Tensor:
    """Noise-to-pulse power ratio sigma^2 / (P - sigma^2) estimated from each trace.

    With a unit-norm pulse, the mean power of a trace is the pulse power per
    sample plus sigma^2, so the ratio is the Wiener regularization of a white
    sparse excitation.  Dense traces get a sharp inverse; noisy or empty traces
    get a smooth, matched-filter-like response.
    """

    sigma2 = robust_noise_sigma_torch(y).square()
    power = y.square().mean(dim=-1, keepdim=True)
    return sigma2 / torch.clamp(power - sigma2, min=floor * sigma2 + 1e-12)


def wiener_noise_gain(kernel: Tensor, eps: Tensor, nfft: int, unit_gain: bool) -> Tensor:
    """Standard deviation of the operator output per unit of white input noise."""

    power = torch.fft.rfft(kernel, n=nfft).abs().square()
    ratio = power / (power + eps)
    energy = torch.fft.irfft((ratio / (power + eps)).to(torch.fft.rfft(kernel, n=nfft).dtype), n=nfft)[..., :1]
    gain = torch.sqrt(torch.clamp(energy, min=1e-30))
    if unit_gain:
        gain = gain / torch.fft.irfft(ratio.to(torch.fft.rfft(kernel, n=nfft).dtype), n=nfft)[..., :1]
    return gain


def wiener_deconvolution(
    signal: Tensor, kernel: Tensor, eps: Tensor, nfft: int, unit_gain: bool = False
) -> Tensor:
    """Apply conj(H) / (|H|^2 + eps) through a zero-padded FFT (linear lags).

    With ``unit_gain`` the operator is divided by its response at the onset of
    an isolated pulse, the diagonal constraint of analytic-weight unrolling:
    a pulse of coefficient c then reads c for every eps, from the inverse
    filter (small eps) to the unit-gain matched filter (large eps).
    """

    samples = signal.shape[-1]
    spectrum = torch.fft.rfft(signal, n=nfft)
    transfer = torch.fft.rfft(kernel, n=nfft)
    power = transfer.abs().square()
    gain = torch.conj(transfer) / (power + eps)
    out = torch.fft.irfft(spectrum * gain, n=nfft)[..., :samples]
    if unit_gain:
        ratio = (power / (power + eps)).to(spectrum.dtype)
        onset = torch.fft.irfft(ratio, n=nfft)[..., :1]
        out = out / onset
    return out


class PerAtomSDOUnroll(nn.Module):
    """Unrolled SDO with one pulse shape per atom and deconvolution-preconditioned updates.

    Atom m carries its own Gamma shape theta_m = (kappa_m, beta_m), initialized
    from the best-matching template of the analytic bank and refined by damped
    Gauss-Newton steps shrunk toward the trace's mean shape, as the classical
    solver refines one shape per active atom.  The occurrence and energy
    updates move along the residual deconvolved by a Wiener operator whose
    regularization is the noise-to-pulse power ratio estimated from the trace
    itself, so no energy mixture, noise level, or rate enters as a fixed
    parameter.  ``preconditioner="adjoint"`` and ``shape_mode="shared"``
    recover the plain-gradient and one-shape-per-trace ablations.
    """

    def __init__(
        self,
        n_layers: int = 7,
        kernel_length: int = 96,
        init_kappa: float = 3.2,
        init_beta: float = 0.12,
        init_step_alpha: float = 0.004,
        max_step_alpha: float = 0.04,
        init_step_energy: float = 0.5,
        max_step_energy: float = 1.5,
        init_sparsity_scale: float = 0.08,
        init_step_theta: float = 0.3,
        max_step_theta: float = 1.0,
        init_shrinkage: float = 0.1,
        init_eps_scale: float = 2.0,
        init_detection_level: float = 0.12,
        init_temperature: float = 0.04,
        initialization_peak_radius: int = 3,
        preconditioner: str = "wiener",
        shape_mode: str = "per_atom",
        shape_init: str = "bank",
        marquardt: float = 0.01,
        wiener_gain: str = "none",
        occurrence_score: str = "amplitude",
        max_kappa_step: float = 1.0,
        max_beta_step: float = 0.05,
        eps_floor: float = 0.02,
    ) -> None:
        super().__init__()
        if preconditioner not in {"wiener", "adjoint"}:
            raise ValueError("preconditioner must be 'wiener' or 'adjoint'")
        if shape_mode not in {"per_atom", "shared"}:
            raise ValueError("shape_mode must be 'per_atom' or 'shared'")
        if shape_init not in {"bank", "shared"}:
            raise ValueError("shape_init must be 'bank' or 'shared'")
        if wiener_gain not in {"unit", "none"}:
            raise ValueError("wiener_gain must be 'unit' or 'none'")
        self.wiener_gain = wiener_gain
        if occurrence_score not in {"snr", "amplitude"}:
            raise ValueError("occurrence_score must be 'snr' or 'amplitude'")
        self.occurrence_score = occurrence_score
        self.n_layers = int(n_layers)
        self.initialization_peak_radius = int(initialization_peak_radius)
        self.preconditioner = preconditioner
        self.shape_mode = shape_mode
        self.shape_init = shape_init
        self.marquardt = float(marquardt)
        self.max_kappa_step = float(max_kappa_step)
        self.max_beta_step = float(max_beta_step)
        self.eps_floor = float(eps_floor)
        self.max_step_alpha = float(max_step_alpha)
        self.max_step_energy = float(max_step_energy)
        self.max_step_theta = float(max_step_theta)
        self.kernel = PhysicsGammaKernel(kernel_length, init_kappa, init_beta)
        grid = [(kappa, beta) for kappa in (2.8, 3.2, 3.6) for beta in (0.09, 0.12, 0.15)]
        bank = np.stack([gamma_kernel(kernel_length, k, b, normalization="l2") for k, b in grid])
        self.register_buffer("initialization_bank", torch.from_numpy(bank))
        self.register_buffer("bank_theta", torch.tensor(grid, dtype=torch.float32))
        layers = self.n_layers
        self.raw_steps_alpha = nn.Parameter(
            torch.full((layers,), _logit(init_step_alpha / max_step_alpha), dtype=torch.float32)
        )
        self.raw_steps_energy = nn.Parameter(
            torch.full((layers,), _logit(init_step_energy / max_step_energy), dtype=torch.float32)
        )
        self.raw_sparsity_scales = nn.Parameter(
            torch.full((layers,), math.log(math.expm1(init_sparsity_scale)), dtype=torch.float32)
        )
        self.raw_steps_theta = nn.Parameter(
            torch.full((layers,), _logit(init_step_theta / max_step_theta), dtype=torch.float32)
        )
        self.raw_shrinkage = nn.Parameter(
            torch.full((layers,), _logit(init_shrinkage), dtype=torch.float32)
        )
        self.raw_eps_scales = nn.Parameter(
            torch.full((layers + 1,), math.log(math.expm1(init_eps_scale)), dtype=torch.float32)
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
            "shrinkage": torch.sigmoid(self.raw_shrinkage),
            "eps_scales": F.softplus(self.raw_eps_scales) + 1e-4,
            "detection_level": F.softplus(self.raw_detection_level),
            "temperature": F.softplus(self.raw_temperature) + 1e-4,
        }

    def _fft_length(self, samples: int) -> int:
        needed = samples + self.kernel.length - 1
        return 1 << (needed - 1).bit_length()

    def _direction(
        self, residual: Tensor, kernels: Tensor, shared_h: Tensor, eps: Tensor, nfft: int
    ) -> Tensor:
        if self.preconditioner == "wiener":
            return wiener_deconvolution(residual, shared_h, eps, nfft, self.wiener_gain == "unit")
        return per_atom_analysis(residual, kernels)

    def _shape_step(
        self,
        kappa: Tensor,
        beta: Tensor,
        code: Tensor,
        alpha: Tensor,
        residual: Tensor,
        dh_kappa: Tensor,
        dh_beta: Tensor,
        step: Tensor,
        shrinkage: Tensor,
    ) -> tuple[Tensor, Tensor]:
        windows = residual_windows(residual, dh_kappa.shape[-1])
        x = code.squeeze(1).unsqueeze(-1)
        jk = x * dh_kappa
        jb = x * dh_beta
        a11 = (jk * jk).sum(-1)
        a22 = (jb * jb).sum(-1)
        a12 = (jk * jb).sum(-1)
        b1 = (jk * windows).sum(-1)
        b2 = (jb * windows).sum(-1)
        if self.shape_mode == "shared":
            a11, a22, a12, b1, b2 = (v.sum(dim=1, keepdim=True) for v in (a11, a22, a12, b1, b2))
        a11d = a11 * (1.0 + self.marquardt) + 1e-12
        a22d = a22 * (1.0 + self.marquardt) + 1e-12
        det = a11d * a22d - a12.square()
        d_kappa = torch.clamp((a22d * b1 - a12 * b2) / det, -self.max_kappa_step, self.max_kappa_step)
        d_beta = torch.clamp((a11d * b2 - a12 * b1) / det, -self.max_beta_step, self.max_beta_step)
        bounds = self.kernel.bounds
        if self.shape_mode == "shared":
            kappa = kappa + step * d_kappa
            beta = beta + step * d_beta
        else:
            gate = alpha.squeeze(1)
            weights = code.squeeze(1)
            total = torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-8)
            kappa_bar = (weights * kappa).sum(dim=1, keepdim=True) / total
            beta_bar = (weights * beta).sum(dim=1, keepdim=True) / total
            kappa = kappa + step * gate * d_kappa - shrinkage * gate * (kappa - kappa_bar)
            beta = beta + step * gate * d_beta - shrinkage * gate * (beta - beta_bar)
        kappa = torch.clamp(kappa, bounds.kappa_min, bounds.kappa_max)
        beta = torch.clamp(beta, bounds.beta_min, bounds.beta_max)
        return kappa, beta

    def forward(self, y: Tensor, *, return_history: bool = False) -> dict[str, Any]:
        if y.ndim == 2:
            y = y[:, None, :]
        if y.ndim != 3 or y.shape[1] != 1:
            raise ValueError("y must have shape (batch, samples) or (batch, 1, samples)")
        batch, _, samples = y.shape
        p = {k: v.to(dtype=y.dtype) for k, v in self.constrained_parameters().items()}
        t = self.kernel.t
        kappa0, beta0 = self.kernel.physical_parameters()
        shared_h = self.kernel().to(dtype=y.dtype)
        nfft = self._fft_length(samples)
        eps_hat = wiener_regularization(y, self.eps_floor).detach()

        bank = self.initialization_bank.to(device=y.device, dtype=y.dtype)
        bank_correlation = torch.stack([adjoint_convolution(y, atom) for atom in bank], dim=0)
        if self.preconditioner == "wiener":
            eps0 = p["eps_scales"][0] * eps_hat
            detect = wiener_deconvolution(y, shared_h, eps0, nfft, self.wiener_gain == "unit")
        else:
            detect = bank_correlation.amax(dim=0)
        radius = self.initialization_peak_radius
        pooled = F.max_pool1d(detect, kernel_size=2 * radius + 1, stride=1, padding=radius)
        peak_mask = (detect >= pooled - 1e-7).to(y.dtype)
        score = detect
        if self.occurrence_score == "snr":
            # occurrence from the signal-to-noise ratio of the amplitude estimate; energy keeps amplitude units
            if self.preconditioner == "wiener":
                noise_gain = wiener_noise_gain(shared_h, eps0, nfft, self.wiener_gain == "unit")
            else:
                noise_gain = torch.ones_like(eps_hat)
            score = detect / (robust_noise_sigma_torch(y).detach() * noise_gain + 1e-12)
        alpha = torch.sigmoid((score - p["detection_level"]) / p["temperature"]) * peak_mask
        energy = F.relu(detect)
        if self.shape_mode == "per_atom" and self.shape_init == "bank":
            best = bank_correlation.argmax(dim=0).squeeze(1)
            theta = self.bank_theta.to(device=y.device, dtype=y.dtype)[best]
            kappa, beta = theta[..., 0], theta[..., 1]
        else:
            kappa = kappa0.to(dtype=y.dtype).expand(batch, samples).clone()
            beta = beta0.to(dtype=y.dtype).expand(batch, samples).clone()
        kernels, dh_kappa, dh_beta = per_atom_kernels(t.to(y.device), kappa, beta)
        history: list[dict[str, Tensor]] = []
        if return_history:
            history.append({"alpha": alpha, "energy": energy})

        for layer in range(self.n_layers):
            eps = p["eps_scales"][layer + 1] * eps_hat
            code = alpha * energy
            residual = y - per_atom_synthesis(code, kernels)
            direction = self._direction(residual, kernels, shared_h, eps, nfft)
            lambda_delta, poisson_penalty = FullSDOUnroll._lambda_and_penalty(alpha)
            alpha = torch.clamp(
                alpha
                + p["steps_alpha"][layer] * energy * direction
                - p["steps_alpha"][layer] * p["sparsity_scales"][layer] * poisson_penalty,
                min=0.0,
                max=1.0,
            )
            code = alpha * energy
            residual = y - per_atom_synthesis(code, kernels)
            direction = self._direction(residual, kernels, shared_h, eps, nfft)
            energy = F.relu(energy + p["steps_energy"][layer] * alpha * direction)
            code = alpha * energy
            residual = y - per_atom_synthesis(code, kernels)
            kappa, beta = self._shape_step(
                kappa,
                beta,
                code,
                alpha,
                residual,
                dh_kappa,
                dh_beta,
                p["steps_theta"][layer],
                p["shrinkage"][layer],
            )
            kernels, dh_kappa, dh_beta = per_atom_kernels(t.to(y.device), kappa, beta)
            if return_history:
                history.append({"alpha": alpha, "energy": energy})

        code = alpha * energy
        reconstruction = per_atom_synthesis(code, kernels)
        lambda_delta, _ = FullSDOUnroll._lambda_and_penalty(alpha)
        out: dict[str, Any] = {
            "alpha": alpha,
            "energy": energy,
            "code": code,
            "reconstruction": reconstruction,
            "lambda_delta": lambda_delta,
            "kernel": shared_h,
            "kernels": kernels,
            "kappa": kappa0,
            "beta": beta0,
            "atom_kappa": kappa,
            "atom_beta": beta,
            "eps_hat": eps_hat,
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
            "model": "PerAtomSDOUnroll",
            "variant": "per_atom_deconvolution",
            "n_layers": self.n_layers,
            "initialization_peak_radius": self.initialization_peak_radius,
            "preconditioner": self.preconditioner,
            "shape_mode": self.shape_mode,
            "shape_init": self.shape_init,
            "marquardt": self.marquardt,
            "wiener_gain": self.wiener_gain,
            "occurrence_score": self.occurrence_score,
            "max_kappa_step": self.max_kappa_step,
            "max_beta_step": self.max_beta_step,
            "eps_floor": self.eps_floor,
            "kernel_length": int(h.numel()),
            "kernel_normalization": "l2",
            "kappa": float(kappa.cpu()),
            "beta": float(beta.cpu()),
            "kernel": h.cpu().numpy().tolist(),
            "initialization_bank": self.initialization_bank.cpu().numpy().tolist(),
            "bank_theta": self.bank_theta.cpu().numpy().tolist(),
            "kernel_bounds": {
                "kappa_min": self.kernel.bounds.kappa_min,
                "kappa_max": self.kernel.bounds.kappa_max,
                "beta_min": self.kernel.bounds.beta_min,
                "beta_max": self.kernel.bounds.beta_max,
            },
            **{key: value.cpu().numpy().tolist() for key, value in p.items()},
        }
