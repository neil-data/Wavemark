"""Annotation comparison utilities for documented LoRaIQ / SigMF recordings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wavemark.estimate.models import EstimationReport, ParameterEstimate


def _extract_doc_value(meta: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    global_meta = meta.get("global", {})
    captures = meta.get("captures", [])
    annotations = meta.get("annotations", [])

    sources: list[dict[str, Any]] = [global_meta]
    if captures:
        sources.append(captures[0])
    if annotations:
        sources.append(annotations[0])

    for src in sources:
        for key in keys:
            if key in src and src[key] is not None:
                try:
                    return float(src[key])
                except (TypeError, ValueError):
                    continue
    return None


def _compare_metric(
    name: str, estimate: ParameterEstimate, documented: float | None
) -> dict[str, Any]:
    if documented is None:
        return {"parameter": name, "status": "no_ground_truth"}
    if not estimate.valid or estimate.value is None:
        return {
            "parameter": name,
            "status": "abstained",
            "documented": documented,
            "abstention_reason": estimate.abstention_reason,
        }
    err = estimate.value - documented
    return {
        "parameter": name,
        "status": "compared",
        "estimated": estimate.value,
        "uncertainty": estimate.uncertainty,
        "documented": documented,
        "error": round(err, 6),
        "abs_error": round(abs(err), 6),
        "unit": estimate.unit,
    }


def evaluate_against_loraiq_annotations(
    report: EstimationReport,
    sigmf_meta_path: str | Path,
) -> dict[str, Any]:
    """Compare parameter estimates against documented LoRaIQ/SigMF annotations."""
    meta_path = Path(sigmf_meta_path).expanduser().resolve()
    raw_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

    doc_bw = _extract_doc_value(raw_meta, ("lora:bandwidth", "bandwidth", "core:bandwidth"))
    doc_cfo = _extract_doc_value(raw_meta, ("lora:cfo", "cfo", "frequency_offset"))
    doc_snr = _extract_doc_value(raw_meta, ("lora:snr", "snr", "core:snr"))
    doc_sf = _extract_doc_value(raw_meta, ("lora:sf", "sf", "spreading_factor"))

    comparisons = [
        _compare_metric("bandwidth", report.bandwidth, doc_bw),
        _compare_metric("frequency_offset", report.frequency_offset, doc_cfo),
        _compare_metric("snr", report.snr, doc_snr),
    ]

    if doc_sf is not None:
        est_sf = report.chirp_rate.extra.get("lora_sf_candidate")
        if est_sf is not None:
            comparisons.append(
                {
                    "parameter": "lora_sf",
                    "status": "compared",
                    "estimated": int(est_sf),
                    "documented": int(doc_sf),
                    "exact_match": int(est_sf) == int(doc_sf),
                }
            )
        else:
            comparisons.append(
                {
                    "parameter": "lora_sf",
                    "status": "abstained",
                    "documented": int(doc_sf),
                    "abstention_reason": report.chirp_rate.abstention_reason,
                }
            )

    return {
        "meta_path": str(meta_path),
        "file_sha256": report.file_ref.sha256,
        "comparisons": comparisons,
    }
