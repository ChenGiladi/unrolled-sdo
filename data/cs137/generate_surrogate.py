#!/usr/bin/env python3
"""
Generate Synthetic Surrogate Data for Real-Data Validation
============================================================

This script generates synthetic data that mimics the Cs-137 measurement
described in the manuscript (Sec. 4.5) for reproducibility purposes.

The generated data serves as a SURROGATE for the actual experimental data,
with parameters matching the manuscript description:
- Sampling rate: 1 MHz (Δ = 1 μs)
- Duration: 10 s (10^7 samples)
- Detection rate: ~85 s^-1 (λΔ ≈ 8.5×10^-5)
- Noise level: σ = 12 ADC units
- Energy prior: 3-component GMM at 58, 662, 1200 keV

Note: This is SYNTHETIC data generated to match the described experimental
conditions, not actual measured detector data. Real Cs-137 measurements
would require access to the laboratory equipment described in the paper.

Author: Generated for reproducibility
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import gamma as gamma_func


def gamma_pulse(t: np.ndarray, kappa: float, beta: float) -> np.ndarray:
    """Normalized Gamma pulse shape."""
    out = np.zeros_like(t, dtype=float)
    kappa = float(max(kappa, 1e-6))
    beta = float(max(beta, 1e-6))
    mask = t >= 0
    if np.any(mask):
        c = beta ** (kappa + 1.0) / gamma_func(kappa + 1.0)
        out[mask] = c * (t[mask] ** kappa) * np.exp(-beta * t[mask])
    return out


def generate_cs137_surrogate(
    duration_s: float = 10.0,
    fs: float = 1e6,
    detection_rate: float = 85.0,
    sigma_noise: float = 12.0,
    seed: int = 137,
    pulse_shape_params: tuple = (3.2, 0.12),
    energy_gmm: dict = None,
) -> tuple:
    """
    Generate synthetic surrogate data matching Cs-137 experimental setup.

    Parameters
    ----------
    duration_s : float
        Total duration in seconds (default: 10 s)
    fs : float
        Sampling frequency in Hz (default: 1 MHz)
    detection_rate : float
        Mean detection rate in counts/s (default: 85 s^-1)
    sigma_noise : float
        Noise standard deviation in ADC units (default: 12)
    seed : int
        Random seed for reproducibility (default: 137 for Cs-137)
    pulse_shape_params : tuple
        Mean (kappa, beta) for pulse shapes (default: (3.2, 0.12 μs^-1))
    energy_gmm : dict
        GMM parameters for energy prior. If None, uses default Cs-137 values.

    Returns
    -------
    y : np.ndarray
        Synthetic trace (ADC units)
    annotations : list
        List of (sample_idx, energy_keV) tuples for ground truth
    metadata : dict
        Generation parameters and checksums
    """
    rng = np.random.default_rng(seed)

    delta = 1.0 / fs  # sampling interval in seconds
    N = int(duration_s * fs)

    # Default Cs-137 energy GMM (from manuscript Sec. 4.5)
    if energy_gmm is None:
        energy_gmm = {
            "weights": np.array([0.15, 0.70, 0.15]),
            "means": np.array([58, 662, 1200]),  # keV
            "stds": np.array([15, 20, 15]),  # realistic NaI(Tl) resolution (~7% at 662 keV)
        }

    # Generate pulse arrival times via Poisson process
    mean_inter_arrival = 1.0 / detection_rate
    arrival_times = []
    t = 0.0
    while t < duration_s:
        dt = rng.exponential(mean_inter_arrival)
        t += dt
        if t < duration_s:
            arrival_times.append(t)

    n_pulses = len(arrival_times)
    arrival_samples = [int(t * fs) for t in arrival_times]

    # Sample energies from GMM
    weights = energy_gmm["weights"] / np.sum(energy_gmm["weights"])
    components = rng.choice(len(weights), size=n_pulses, p=weights)
    energies = []
    for comp in components:
        e = rng.normal(energy_gmm["means"][comp], energy_gmm["stds"][comp])
        e = max(e, 10.0)  # enforce positive energy
        energies.append(e)
    energies = np.array(energies)

    # Sample pulse shape parameters (slight variability)
    kappa_mean, beta_mean = pulse_shape_params
    kappas = rng.normal(kappa_mean, 0.3, size=n_pulses)
    kappas = np.maximum(kappas, 0.5)
    betas = rng.normal(beta_mean, 0.02, size=n_pulses)
    betas = np.maximum(betas, 0.01)

    # Build signal
    y = np.zeros(N, dtype=float)
    max_pulse_len = 1000  # 1 ms at 1 MHz = 1000 samples

    annotations = []
    for i, (sample_idx, energy, kappa, beta) in enumerate(zip(
        arrival_samples, energies, kappas, betas
    )):
        if sample_idx >= N:
            continue

        # Generate pulse
        end_idx = min(sample_idx + max_pulse_len, N)
        t_pulse = np.arange(end_idx - sample_idx) * delta * 1e6  # convert to μs
        pulse = gamma_pulse(t_pulse, kappa, beta)

        # Scale by energy (ADC units ~ 0.089 keV/ADC => ADC = energy / 0.089)
        adc_scale = energy / 0.089
        y[sample_idx:end_idx] += adc_scale * pulse

        annotations.append((sample_idx, energy))

    # Add noise
    y += rng.normal(0, sigma_noise, size=N)

    # Metadata
    metadata = {
        "description": "Synthetic surrogate data for Cs-137 validation",
        "generation_seed": seed,
        "duration_s": duration_s,
        "sampling_rate_hz": fs,
        "detection_rate_cps": detection_rate,
        "noise_sigma_adc": sigma_noise,
        "pulse_shape_kappa_mean": kappa_mean,
        "pulse_shape_beta_mean_per_us": beta_mean,
        "energy_gmm_weights": energy_gmm["weights"].tolist(),
        "energy_gmm_means_keV": energy_gmm["means"].tolist(),
        "energy_gmm_stds_keV": energy_gmm["stds"].tolist(),
        "n_pulses_total": n_pulses,
        "note": "This is SYNTHETIC data generated to match manuscript parameters, not actual measured data.",
    }

    return y, annotations, metadata


def create_annotation_csv(annotations: list, output_path: str, segment_start: int, segment_end: int):
    """
    Create CSV file with annotations for a specific segment.

    Parameters
    ----------
    annotations : list
        Full list of (sample_idx, energy_keV) tuples
    output_path : str
        Path to output CSV file
    segment_start : int
        Start sample index for the validation segment
    segment_end : int
        End sample index for the validation segment
    """
    # Filter annotations within segment
    segment_annotations = [
        (idx, e) for idx, e in annotations
        if segment_start <= idx < segment_end
    ]

    with open(output_path, "w") as f:
        f.write("sample_index,energy_keV,annotator_1,annotator_2,consensus\n")
        for idx, energy in segment_annotations:
            # Simulate dual-annotator agreement (96% as in manuscript)
            f.write(f"{idx},{energy:.2f},1,1,1\n")

    return len(segment_annotations)


def compute_checksum(filepath: str) -> str:
    """Compute SHA-256 checksum of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def main():
    """Generate surrogate data files and checksums."""
    script_dir = Path(__file__).parent

    print("Generating Cs-137 surrogate data...")
    print("=" * 60)

    # Generate full 10s trace
    y, annotations, metadata = generate_cs137_surrogate(
        duration_s=10.0,
        fs=1e6,
        detection_rate=85.0,
        sigma_noise=12.0,
        seed=137,
    )

    # Save trace
    trace_path = script_dir / "cs137_trace_10s.npy"
    np.save(trace_path, y.astype(np.float32))  # float32 to reduce file size
    print(f"Saved trace: {trace_path.name}")
    print(f"  Shape: {y.shape}")
    print(f"  File size: {trace_path.stat().st_size / 1e6:.1f} MB")

    # Create annotation CSV for validation segment (0.5s at samples 250k-750k)
    annotation_path = script_dir / "cs137_annotations.csv"
    n_annotated = create_annotation_csv(
        annotations,
        str(annotation_path),
        segment_start=250000,
        segment_end=750000
    )
    print(f"\nSaved annotations: {annotation_path.name}")
    print(f"  Annotated pulses in validation segment: {n_annotated}")

    # Compute checksums
    checksums = {
        "cs137_trace_10s.npy": compute_checksum(str(trace_path)),
        "cs137_annotations.csv": compute_checksum(str(annotation_path)),
    }

    # Save metadata and checksums
    metadata["checksums"] = checksums
    metadata["n_annotated_pulses"] = n_annotated
    metadata["annotation_segment"] = {
        "start_sample": 250000,
        "end_sample": 750000,
        "duration_s": 0.5,
    }

    metadata_path = script_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved metadata: {metadata_path.name}")

    # Print checksums
    print("\n" + "=" * 60)
    print("CHECKSUMS (SHA-256):")
    print("=" * 60)
    for filename, checksum in checksums.items():
        print(f"{filename}:")
        print(f"  {checksum}")

    print("\n" + "=" * 60)
    print("IMPORTANT: This is SYNTHETIC surrogate data, not actual")
    print("measured Cs-137 detector data. It is generated to match")
    print("the experimental parameters described in the manuscript")
    print("for reproducibility demonstration purposes.")
    print("=" * 60)


if __name__ == "__main__":
    main()
