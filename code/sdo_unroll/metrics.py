"""Event-level metrics with one-to-one temporal matching."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_events(
    truth: np.ndarray,
    estimate: np.ndarray,
    tolerance: int,
) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Maximum-cardinality, minimum-distance one-to-one matching."""

    truth = np.asarray(truth, dtype=np.int64).reshape(-1)
    estimate = np.asarray(estimate, dtype=np.int64).reshape(-1)
    if truth.size == 0 or estimate.size == 0:
        return [], np.arange(truth.size), np.arange(estimate.size)
    distance = np.abs(truth[:, None] - estimate[None, :]).astype(np.float64)
    penalty = float(max(tolerance + 1, distance.max(initial=0) + 1))
    cost = np.where(distance <= tolerance, distance, penalty * 1000.0)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if distance[r, c] <= tolerance]
    used_t = {p[0] for p in pairs}
    used_e = {p[1] for p in pairs}
    unmatched_t = np.asarray([i for i in range(truth.size) if i not in used_t], dtype=np.int64)
    unmatched_e = np.asarray([i for i in range(estimate.size) if i not in used_e], dtype=np.int64)
    return pairs, unmatched_t, unmatched_e


def event_metrics(truth: np.ndarray, estimate: np.ndarray, tolerance: int = 5) -> dict[str, float]:
    pairs, missed, false = match_events(truth, estimate, tolerance)
    tp, fn, fp = len(pairs), int(missed.size), int(false.size)
    precision = tp / (tp + fp) if tp + fp else (1.0 if truth.size == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    offsets = [abs(int(truth[i]) - int(estimate[j])) for i, j in pairs]
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "timing_mae_samples": float(np.mean(offsets)) if offsets else float("nan"),
    }


def reconstruction_metrics(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    residual = y - y_hat
    mse = float(np.mean(residual**2))
    return {
        "rmse": float(np.sqrt(mse)),
        "nmse": float(np.sum(residual**2) / max(np.sum(y**2), np.finfo(float).eps)),
    }

