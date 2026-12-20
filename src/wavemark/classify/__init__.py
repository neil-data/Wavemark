"""Conditional signal-family identification (classical baseline + calibration)."""

from wavemark.classify.baseline import (
    VERIFIED_FAMILIES,
    ClassificationResult,
    InsufficientDataError,
    SignalFamilyBaseline,
    classify_recording,
)
from wavemark.classify.calibration import expected_calibration_error, selective_accuracy
from wavemark.classify.evaluate import DatasetSample, evaluate_baseline, grouped_split
from wavemark.classify.features import (
    FEATURE_NAMES,
    extract_features,
    extract_features_from_reports,
)

__all__ = [
    "FEATURE_NAMES",
    "VERIFIED_FAMILIES",
    "ClassificationResult",
    "DatasetSample",
    "InsufficientDataError",
    "SignalFamilyBaseline",
    "classify_recording",
    "evaluate_baseline",
    "expected_calibration_error",
    "extract_features",
    "extract_features_from_reports",
    "grouped_split",
    "selective_accuracy",
]
