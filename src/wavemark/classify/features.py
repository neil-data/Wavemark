"""Deterministic DSP feature extraction for signal-family identification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wavemark.estimate import EstimationReport, run_estimation
from wavemark.ingest import IQDatatype
from wavemark.inspect_dsp import InspectReport, run_inspection

FEATURE_NAMES: tuple[str, ...] = (
    "spectral_flatness",
    "spectral_entropy",
    "crest_factor_db",
    "obw_99_norm",
    "bw_3db_to_obw_ratio",
    "bw_10db_to_obw_ratio",
    "duty_cycle",
    "is_continuous",
    "snr_valid",
    "snr_est_db",
    "chirp_valid",
    "chirp_r2",
    "symbol_rate_valid",
)


def extract_features_from_reports(
    inspect_report: InspectReport,
    est_report: EstimationReport,
) -> np.ndarray:
    """Build a fixed-length classical feature vector from DSP & estimation reports."""
    spec = inspect_report.spectral_analysis
    bw = inspect_report.bandwidth_analysis
    temp = inspect_report.temporal_analysis
    burst = inspect_report.burst_analysis

    sr_hz = inspect_report.dsp_parameters.get("calibrated") and (
        inspect_report.metadata.sample_rate_hz.value
        if inspect_report.metadata.sample_rate_hz
        else None
    )
    norm_div = float(sr_hz) if (sr_hz and sr_hz > 0) else 1.0

    if spec.get("available"):
        flatness = float(spec["spectral_flatness"]["value"])
        entropy = float(spec["spectral_entropy"]["value"])
    else:
        flatness = 1.0
        entropy = 1.0

    crest_db = float(temp["crest_factor"]["value"])

    if bw.get("available"):
        obw_raw = float(bw["occupied_bandwidth_99"]["value"])
        bw_3 = float(bw["bandwidth_3db"]["value"])
        bw_10 = float(bw["bandwidth_10db"]["value"])
        obw_norm = obw_raw / norm_div
        ratio_3 = (bw_3 / obw_raw) if obw_raw > 1e-12 else 0.0
        ratio_10 = (bw_10 / obw_raw) if obw_raw > 1e-12 else 0.0
    else:
        obw_norm = 0.0
        ratio_3 = 0.0
        ratio_10 = 0.0

    duty = float(burst["duty_cycle"]["value"])
    is_cont = 1.0 if burst.get("is_continuous", True) else 0.0

    snr_valid = 1.0 if (est_report.snr.valid and est_report.snr.value is not None) else 0.0
    snr_val = float(est_report.snr.value) if snr_valid else 0.0

    chirp_valid = 1.0 if est_report.chirp_rate.valid else 0.0
    chirp_r2 = float(est_report.chirp_rate.extra.get("median_r2", 0.0)) if chirp_valid else 0.0

    sym_valid = 1.0 if est_report.symbol_rate.valid else 0.0

    return np.array(
        [
            flatness,
            entropy,
            crest_db,
            obw_norm,
            ratio_3,
            ratio_10,
            duty,
            is_cont,
            snr_valid,
            snr_val,
            chirp_valid,
            chirp_r2,
            sym_valid,
        ],
        dtype=np.float64,
    )


def extract_features(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run inspection + estimation and return (feature_vector, operating_conditions)."""
    insp = run_inspection(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    est = run_estimation(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    vec = extract_features_from_reports(insp, est)
    return vec, est.operating_conditions
