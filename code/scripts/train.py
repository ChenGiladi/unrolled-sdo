#!/usr/bin/env python3
"""Train the occurrence-energy-rate SDO unrolling on synthetic traces.

``--architecture full`` trains the one-shape-per-trace network of the paper;
``--architecture per_atom`` trains the per-atom estimator with deconvolution-
preconditioned updates (``--preconditioner`` and ``--shape-mode`` select its
ablations).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from sdo_unroll.data import SyntheticConfig, make_dataset
from sdo_unroll.model import FullSDOUnroll, PerAtomSDOUnroll, full_sdo_training_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--train-examples", type=int, default=4000)
    parser.add_argument("--validation-examples", type=int, default=800)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--kernel-length", type=int, default=96)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--initialization-peak-radius", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--occurrence-weight", type=float, default=1.0)
    parser.add_argument("--energy-weight", type=float, default=0.35)
    parser.add_argument("--reconstruction-weight", type=float, default=0.30)
    parser.add_argument("--rate-weight", type=float, default=0.15)
    parser.add_argument("--count-weight", type=float, default=0.0)
    parser.add_argument("--transport-weight", type=float, default=0.0)
    parser.add_argument("--false-activity-weight", type=float, default=8.0)
    parser.add_argument("--kernel-prior-weight", type=float, default=2e-3)
    parser.add_argument("--architecture", choices=("full", "per_atom"), default="full")
    parser.add_argument("--preconditioner", choices=("wiener", "adjoint"), default="wiener")
    parser.add_argument("--shape-mode", choices=("per_atom", "shared"), default="per_atom")
    parser.add_argument("--shape-init", choices=("bank", "shared"), default="bank")
    parser.add_argument("--wiener-gain", choices=("unit", "none"), default="none")
    parser.add_argument("--occurrence-score", choices=("snr", "amplitude"), default="amplitude")
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu or cuda; CUDA runs use deterministic algorithms in warn-only mode",
    )
    parser.add_argument(
        "--training-regimes",
        choices=("nominal", "mixed", "robust", "extreme"),
        default="nominal",
        help=(
            "mixed adds moderate domain randomization; robust also includes "
            "strong noise, broader shape transfer, and dense but not test-identical pile-up; "
            "extreme uses the four benchmark test conditions themselves (fresh draws, never the test traces)"
        ),
    )
    return parser.parse_args()


def set_reproducible(seed: int, threads: int, device: str = "cpu") -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device.startswith("cuda"):
        # fold/unfold backward has no deterministic CUDA kernel; float32 atomics
        # make CUDA runs repeatable to rounding, not bit for bit.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(True)


def mean_parts(parts: list[dict[str, float]]) -> dict[str, float]:
    """Return example-weighted means so the short final batch is not overweighted."""

    if not parts:
        raise ValueError("cannot average an empty collection")
    weights = np.asarray([item["_examples"] for item in parts], dtype=np.float64)
    if np.any(weights <= 0):
        raise ValueError("batch example counts must be positive")
    return {
        key: float(np.average([item[key] for item in parts], weights=weights))
        for key in parts[0]
        if key != "_examples"
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_arguments: dict[str, float],
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    model.eval()
    parts: list[dict[str, float]] = []
    with torch.no_grad():
        for y, x in loader:
            y, x = y.to(device), x.to(device)
            output = model(y)
            _, item = full_sdo_training_loss(output, y, x, **loss_arguments)
            item["_examples"] = float(y.shape[0])
            parts.append(item)
    return mean_parts(parts)


def make_training_dataset(
    n_examples: int,
    *,
    seed: int,
    config: SyntheticConfig,
    regimes: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float | int]]]:
    if regimes == "nominal":
        y, x = make_dataset(n_examples, seed=seed, config=config)
        return y, x, {"nominal": asdict(config)}
    definitions = {
        "nominal": config,
        "moderate_noise": replace(config, noise_sigma_scaled=1.8 * config.noise_sigma_scaled),
        "moderate_shape_shift": replace(
            config,
            kappa_mean=config.kappa_mean + 0.65,
            kappa_std=0.32,
            beta_mean=config.beta_mean + 0.022,
            beta_std=0.018,
        ),
        "moderate_pile_up": replace(
            config,
            mean_events=3.0,
            empty_probability=0.05,
            max_events=6,
            minimum_spacing=3,
        ),
    }
    if regimes == "robust":
        definitions.update(
            {
                "strong_noise": replace(
                    config,
                    noise_sigma_scaled=2.3 * config.noise_sigma_scaled,
                ),
                "broad_shape_shift": replace(
                    config,
                    kappa_mean=config.kappa_mean + 1.0,
                    kappa_std=0.38,
                    beta_mean=config.beta_mean + 0.035,
                    beta_std=0.020,
                ),
                "dense_pile_up": replace(
                    config,
                    mean_events=4.0,
                    empty_probability=0.03,
                    max_events=8,
                    minimum_spacing=2,
                ),
            }
        )
    if regimes == "extreme":
        # The four test conditions of evaluate.regime_definitions, drawn afresh from this seed:
        # the same stress settings as the benchmark, never the benchmark's own traces.
        definitions = {
            "nominal": config,
            "elevated_noise": replace(config, noise_sigma_scaled=2.5 * config.noise_sigma_scaled),
            "shape_mismatch": replace(
                config,
                kappa_mean=config.kappa_mean + 1.2,
                kappa_std=0.22,
                beta_mean=config.beta_mean + 0.04,
                beta_std=0.012,
            ),
            "severe_pile_up": replace(
                config,
                mean_events=5.0,
                empty_probability=0.02,
                max_events=10,
                minimum_spacing=1,
            ),
        }
    names = list(definitions)
    counts = [n_examples // len(names)] * len(names)
    for index in range(n_examples % len(names)):
        counts[index] += 1
    ys: list[np.ndarray] = []
    xs: list[np.ndarray] = []
    for index, (name, count) in enumerate(zip(names, counts)):
        y, x = make_dataset(count, seed=seed + 1009 * index, config=definitions[name])
        ys.append(y)
        xs.append(x)
    y = np.concatenate(ys)
    x = np.concatenate(xs)
    order = np.random.default_rng(seed + 99173).permutation(n_examples)
    return y[order], x[order], {name: asdict(value) for name, value in definitions.items()}


def main() -> None:
    args = parse_args()
    loss_arguments = {
        "occurrence_weight": args.occurrence_weight,
        "energy_weight": args.energy_weight,
        "reconstruction_weight": args.reconstruction_weight,
        "rate_weight": args.rate_weight,
        "count_weight": args.count_weight,
        "transport_weight": args.transport_weight,
        "false_activity_weight": args.false_activity_weight,
        "kernel_prior_weight": args.kernel_prior_weight,
    }
    if any(value < 0 for value in loss_arguments.values()):
        raise ValueError("loss weights must be nonnegative")
    if args.initialization_peak_radius < 0:
        raise ValueError("initialization peak radius must be nonnegative")
    set_reproducible(args.seed, args.threads, args.device)
    device = torch.device(args.device)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {args.output_dir}. Use a new directory."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = SyntheticConfig(length=args.length, kernel_length=args.kernel_length)
    y_train, x_train, training_regimes = make_training_dataset(
        args.train_examples,
        seed=args.seed + 1,
        config=config,
        regimes=args.training_regimes,
    )
    y_val, x_val, validation_regimes = make_training_dataset(
        args.validation_examples,
        seed=args.seed + 2,
        config=config,
        regimes=args.training_regimes,
    )
    generator = torch.Generator().manual_seed(args.seed + 3)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(y_train), torch.from_numpy(x_train)),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(y_val), torch.from_numpy(x_val)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    if args.architecture == "per_atom":
        model: torch.nn.Module = PerAtomSDOUnroll(
            n_layers=args.layers,
            kernel_length=args.kernel_length,
            initialization_peak_radius=args.initialization_peak_radius,
            preconditioner=args.preconditioner,
            shape_mode=args.shape_mode,
            shape_init=args.shape_init,
            wiener_gain=args.wiener_gain,
            occurrence_score=args.occurrence_score,
        )
    else:
        model = FullSDOUnroll(
            n_layers=args.layers,
            kernel_length=args.kernel_length,
            init_step_alpha=0.004,
            init_step_energy=0.025,
            initialization_peak_radius=args.initialization_peak_radius,
        )
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_parts: list[dict[str, float]] = []
        epoch_started = time.perf_counter()
        epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
        for y, x in train_loader:
            y, x = y.to(device), x.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(y)
            loss, item = full_sdo_training_loss(output, y, x, **loss_arguments)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            item["_examples"] = float(y.shape[0])
            train_parts.append(item)
        train_mean = mean_parts(train_parts)
        val_mean = evaluate_loss(model, val_loader, loss_arguments, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "seconds": time.perf_counter() - epoch_started,
            "learning_rate": epoch_learning_rate,
            **{f"train_{k}": v for k, v in train_mean.items()},
            **{f"validation_{k}": v for k, v in val_mean.items()},
        }
        history.append(row)
        scheduler.step()
        print(
            f"epoch={epoch:02d} train={train_mean['loss']:.5f} "
            f"validation={val_mean['loss']:.5f} seconds={row['seconds']:.1f}",
            flush=True,
        )
        if val_mean["loss"] < best_loss - 1e-5:
            best_loss = val_mean["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stopping after {epoch} epochs", flush=True)
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    model = model.to("cpu")
    total_seconds = time.perf_counter() - started
    code_root = Path(__file__).resolve().parents[1]
    source_paths = {
        "train": Path(__file__).resolve(),
        "data_generator": code_root / "sdo_unroll" / "data.py",
        "model_definition": code_root / "sdo_unroll" / "model.py",
        "physics": code_root / "sdo_unroll" / "physics.py",
    }
    source_code = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in source_paths.items()
    }
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_arguments": {
            "architecture": args.architecture,
            "n_layers": args.layers,
            "kernel_length": args.kernel_length,
            "initialization_peak_radius": args.initialization_peak_radius,
            **(
                {
                    "preconditioner": args.preconditioner,
                    "shape_mode": args.shape_mode,
                    "shape_init": args.shape_init,
                    "wiener_gain": args.wiener_gain,
                    "occurrence_score": args.occurrence_score,
                }
                if args.architecture == "per_atom"
                else {}
            ),
        },
        "synthetic_config": asdict(config),
        "training_regimes": training_regimes,
        "loss_arguments": loss_arguments,
        "seed": args.seed,
        "best_validation_loss": best_loss,
        "training_seconds": total_seconds,
        "source_code": source_code,
    }
    torch.save(checkpoint, args.output_dir / "sdo_unroll.pt")
    (args.output_dir / "sdo_unroll_parameters.json").write_text(
        json.dumps(model.export_parameters(), indent=2), encoding="utf-8"
    )
    with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    run = {
        "command": " ".join(sys.argv),
        "arguments": vars(args) | {"output_dir": str(args.output_dir)},
        "synthetic_config": asdict(config),
        "training_regimes": training_regimes,
        "validation_regimes": validation_regimes,
        "loss_arguments": loss_arguments,
        "training_seconds": total_seconds,
        "best_validation_loss": best_loss,
        "epochs_completed": len(history),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": args.device,
        "cuda_device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        "source_code": source_code,
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"saved {args.output_dir / 'sdo_unroll_parameters.json'}")


if __name__ == "__main__":
    main()
