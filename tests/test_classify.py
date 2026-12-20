"""Tests for Phase 6 Conditional Signal-Family Identification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wavemark.classify import (
    FEATURE_NAMES,
    DatasetSample,
    InsufficientDataError,
    SignalFamilyBaseline,
    classify_recording,
    evaluate_baseline,
    extract_features,
    grouped_split,
)


def _write_cf32(path: Path, sig: np.ndarray) -> None:
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def test_extract_features_deterministic(tmp_path: Path) -> None:
    t = np.arange(2048, dtype=np.float64) / 1_000_000.0
    sig = (0.5 * np.exp(1j * 2.0 * np.pi * 100_000.0 * t)).astype(np.complex64)
    path = tmp_path / "tone.cf32.iq"
    _write_cf32(path, sig)

    vec, cond = extract_features(path, datatype="cf32", sample_rate_hz=1_000_000.0)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))
    assert cond["calibrated"] is True


def test_classify_without_model_abstains(tmp_path: Path) -> None:
    path = tmp_path / "any.iq"
    path.write_bytes(b"\x00" * 16)
    res = classify_recording(path, model=None)
    assert res.abstained is True
    assert res.predicted_family is None
    assert "insufficient" in (res.abstention_reason or "").lower() or "no verified" in (
        res.abstention_reason or ""
    ).lower()


def test_insufficient_data_gate_raises() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, len(FEATURE_NAMES)))
    with pytest.raises(InsufficientDataError):
        SignalFamilyBaseline().fit(x, ["lora"] * 4, groups=["g1", "g2", "g3", "g4"])

    with pytest.raises(InsufficientDataError):
        SignalFamilyBaseline().fit(
            x,
            ["lora", "lora", "wifi", "wifi"],
            groups=["g1", "g1", "g2", "g3"],  # lora only has 1 group
        )


def test_grouped_split_and_baseline_eval_and_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    samples: list[DatasetSample] = []
    # Create 10 independent sessions for lora and 10 for wifi with separable features
    for i in range(10):
        f_lora = rng.normal(loc=0.0, scale=0.2, size=len(FEATURE_NAMES))
        f_lora[10] = 1.0  # chirp_valid
        f_lora[11] = 0.95  # chirp_r2
        samples.append(DatasetSample(f_lora, label="lora", group_id=f"lora_sess_{i}"))

        f_wifi = rng.normal(loc=1.5, scale=0.2, size=len(FEATURE_NAMES))
        f_wifi[10] = 0.0
        f_wifi[11] = 0.0
        samples.append(DatasetSample(f_wifi, label="wifi", group_id=f"wifi_sess_{i}"))

    train, val, test = grouped_split(samples, seed=42)
    train_g = {s.group_id for s in train}
    val_g = {s.group_id for s in val}
    test_g = {s.group_id for s in test}
    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)

    metrics = evaluate_baseline(samples, min_confidence=0.60, seed=42)
    assert metrics["test_accuracy"] >= 0.9
    assert metrics["test_macro_f1"] >= 0.9
    assert 0.0 <= metrics["test_ece"] <= 1.0

    # Fit, save JSON, reload, and verify abstention at very high threshold
    x_all = np.vstack([s.features for s in samples])
    y_all = [s.label for s in samples]
    g_all = [s.group_id for s in samples]
    model = SignalFamilyBaseline().fit(x_all, y_all, groups=g_all)
    saved = model.save(tmp_path / "baseline.json")
    reloaded = SignalFamilyBaseline.load(saved)

    pred = reloaded.predict_one(samples[0].features, min_confidence=0.55)
    assert pred.abstained is False
    assert pred.predicted_family == "lora"

    # Ambiguous midpoint vector -> abstains at high threshold
    midpoint = np.full(len(FEATURE_NAMES), 0.75, dtype=np.float64)
    abstained = reloaded.predict_one(midpoint, min_confidence=0.99)
    assert abstained.abstained is True
    assert abstained.predicted_family is None
