"""Leakage-free grouped splitting and multi-regime classifier evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from wavemark.classify.baseline import SignalFamilyBaseline
from wavemark.classify.calibration import expected_calibration_error, selective_accuracy


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """Single recording feature vector with group/sensor/dataset provenance."""

    features: np.ndarray
    label: str
    group_id: str
    sensor_id: str = "default"
    dataset_id: str = "default"


def grouped_split(
    samples: list[DatasetSample],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[DatasetSample], list[DatasetSample], list[DatasetSample]]:
    """Split samples 70/15/15 strictly by ``group_id`` with zero group overlap."""
    if not samples:
        raise ValueError("Cannot split an empty sample list.")

    unique_groups = sorted({s.group_id for s in samples})
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 independent groups for train/val/test split, got {len(unique_groups)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    n_groups = len(shuffled)
    n_train = max(1, int(round(n_groups * train_frac)))
    n_val = max(1, int(round(n_groups * val_frac)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1

    train_groups = set(shuffled[:n_train])
    val_groups = set(shuffled[n_train : n_train + n_val])
    test_groups = set(shuffled[n_train + n_val :])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    train = [s for s in samples if s.group_id in train_groups]
    val = [s for s in samples if s.group_id in val_groups]
    test = [s for s in samples if s.group_id in test_groups]
    return train, val, test


def evaluate_baseline(
    samples: list[DatasetSample],
    *,
    min_confidence: float = 0.60,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on grouped train split and report metrics + ECE on held-out test split."""
    train, val, test = grouped_split(samples, seed=seed)

    x_train = np.vstack([s.features for s in train])
    y_train = np.array([s.label for s in train], dtype=str)
    g_train = np.array([s.group_id for s in train], dtype=str)

    model = SignalFamilyBaseline().fit(x_train, y_train, groups=g_train)

    x_val = np.vstack([s.features for s in val])
    y_val = np.array([s.label for s in val], dtype=str)
    val_probs = model.predict_proba(x_val)

    x_test = np.vstack([s.features for s in test])
    y_test = np.array([s.label for s in test], dtype=str)
    test_probs = model.predict_proba(x_test)
    y_pred = np.array([model.classes[i] for i in np.argmax(test_probs, axis=1)], dtype=str)

    return {
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "classes": model.classes,
        "val_ece": expected_calibration_error(val_probs, y_val, classes=model.classes),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "test_macro_f1": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 6
        ),
        "test_ece": expected_calibration_error(test_probs, y_test, classes=model.classes),
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=model.classes
        ).tolist(),
        "selective_metrics": selective_accuracy(
            test_probs, y_test, classes=model.classes, min_confidence=min_confidence
        ),
    }
