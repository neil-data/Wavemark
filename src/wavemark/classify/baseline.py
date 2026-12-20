"""Classical baseline classifier for signal-family identification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from wavemark.classify.features import FEATURE_NAMES, extract_features
from wavemark.ingest import IQDatatype

VERIFIED_FAMILIES: tuple[str, ...] = (
    "lora",
    "wifi",
    "analogue_video",
    "gnss",
)


class InsufficientDataError(ValueError):
    """Raised when real-capture training data is insufficient for classification."""


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Signal-family identification output with explicit abstention support."""

    predicted_family: str | None
    abstained: bool
    confidence: float | None
    class_probabilities: dict[str, float] = field(default_factory=dict)
    abstention_reason: str | None = None
    operating_conditions: dict[str, Any] = field(default_factory=dict)
    method: str = "classical_dsp_logistic_baseline"

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification result to JSON-compatible dictionary."""
        return asdict(self)


class SignalFamilyBaseline:
    """Auditable StandardScaler + LogisticRegression baseline with abstention."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(max_iter=1000, random_state=42)
        self._classes: list[str] = []
        self._fitted = False

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray | list[str],
        groups: np.ndarray | list[str] | None = None,
    ) -> SignalFamilyBaseline:
        """Fit baseline after verifying minimum class and group diversity."""
        y = np.asarray(labels, dtype=str)
        unique_classes = sorted(set(y.tolist()))
        if len(unique_classes) < 2:
            raise InsufficientDataError(
                f"Need at least 2 signal families to train, got {len(unique_classes)}."
            )

        if groups is not None:
            g = np.asarray(groups, dtype=str)
            for cls in unique_classes:
                cls_groups = set(g[y == cls].tolist())
                if len(cls_groups) < 2:
                    raise InsufficientDataError(
                        f"Family '{cls}' has only {len(cls_groups)} independent group(s); "
                        "need >= 2 to prevent single-recording overfitting."
                    )

        x_scaled = self._scaler.fit_transform(features)
        self._clf.fit(x_scaled, y)
        self._classes = [str(c) for c in self._clf.classes_]
        self._fitted = True
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return class probabilities for a 2D feature matrix."""
        if not self._fitted:
            raise RuntimeError("SignalFamilyBaseline is not fitted.")
        x_scaled = self._scaler.transform(features)
        return self._clf.predict_proba(x_scaled)

    def predict_one(
        self,
        features: np.ndarray,
        *,
        operating_conditions: dict[str, Any] | None = None,
        min_confidence: float = 0.60,
    ) -> ClassificationResult:
        """Predict signal family for one sample, abstaining below ``min_confidence``."""
        cond = dict(operating_conditions or {})
        if not self._fitted:
            return ClassificationResult(
                predicted_family=None,
                abstained=True,
                confidence=None,
                abstention_reason="No verified real-data model loaded.",
                operating_conditions=cond,
            )

        probs = self.predict_proba(features.reshape(1, -1))[0]
        prob_map = {cls: round(float(p), 6) for cls, p in zip(self._classes, probs)}
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        best_cls = self._classes[best_idx]

        if best_conf < min_confidence:
            return ClassificationResult(
                predicted_family=None,
                abstained=True,
                confidence=round(best_conf, 6),
                class_probabilities=prob_map,
                abstention_reason=(
                    f"Top probability ({best_conf:.3f}) is below abstention threshold "
                    f"({min_confidence:.3f})."
                ),
                operating_conditions=cond,
            )

        return ClassificationResult(
            predicted_family=best_cls,
            abstained=False,
            confidence=round(best_conf, 6),
            class_probabilities=prob_map,
            operating_conditions=cond,
        )

    def save(self, path: str | Path) -> Path:
        """Save scaler and linear model weights as auditable JSON."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        out_path = Path(path).expanduser().resolve()
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "classes": self._classes,
            "scaler_mean": self._scaler.mean_.tolist(),
            "scaler_scale": self._scaler.scale_.tolist(),
            "coef": self._clf.coef_.tolist(),
            "intercept": self._clf.intercept_.tolist(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> SignalFamilyBaseline:
        """Load a saved JSON baseline model."""
        data = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
        model = cls()
        model._classes = [str(c) for c in data["classes"]]
        model._scaler.mean_ = np.asarray(data["scaler_mean"], dtype=np.float64)
        model._scaler.scale_ = np.asarray(data["scaler_scale"], dtype=np.float64)
        model._scaler.n_features_in_ = model._scaler.mean_.size
        model._clf.classes_ = np.asarray(model._classes)
        model._clf.coef_ = np.asarray(data["coef"], dtype=np.float64)
        model._clf.intercept_ = np.asarray(data["intercept"], dtype=np.float64)
        model._fitted = True
        return model


def classify_recording(
    path: str | Path,
    *,
    model: SignalFamilyBaseline | None = None,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    min_confidence: float = 0.60,
) -> ClassificationResult:
    """Identify signal family or abstain when model/evidence is insufficient."""
    if model is None:
        return ClassificationResult(
            predicted_family=None,
            abstained=True,
            confidence=None,
            abstention_reason=(
                "Signal-family identification dropped/abstained: no verified real-data "
                "model supplied."
            ),
        )

    vec, operating_conditions = extract_features(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    return model.predict_one(
        vec,
        operating_conditions=operating_conditions,
        min_confidence=min_confidence,
    )
