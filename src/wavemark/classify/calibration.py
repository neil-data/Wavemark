"""Confidence calibration metrics (ECE and selective accuracy)."""

from __future__ import annotations

from typing import Any

import numpy as np


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    classes: list[str],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over predicted probabilities."""
    if probs.shape[0] == 0:
        return 0.0

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[str(lbl)] for lbl in y_true], dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_idx))
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return round(ece, 6)


def selective_accuracy(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    classes: list[str],
    min_confidence: float,
) -> dict[str, Any]:
    """Compute coverage and accuracy when abstaining below ``min_confidence``."""
    n = int(probs.shape[0])
    if n == 0:
        return {
            "min_confidence": min_confidence,
            "total": 0,
            "accepted": 0,
            "abstained": 0,
            "coverage": 0.0,
            "selective_accuracy": None,
        }

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[str(lbl)] for lbl in y_true], dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    accepted_mask = confidences >= min_confidence
    accepted = int(np.sum(accepted_mask))
    abstained = n - accepted
    coverage = accepted / n
    sel_acc = (
        float(np.mean(predictions[accepted_mask] == y_idx[accepted_mask]))
        if accepted > 0
        else None
    )
    return {
        "min_confidence": min_confidence,
        "total": n,
        "accepted": accepted,
        "abstained": abstained,
        "coverage": round(coverage, 6),
        "selective_accuracy": round(sel_acc, 6) if sel_acc is not None else None,
    }
