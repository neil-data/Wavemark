"""Signal inspection DSP pipeline (Phase 4)."""

from __future__ import annotations

from pathlib import Path

from wavemark.ingest import IQDatatype, open_recording
from wavemark.ingest.base import DEFAULT_CHUNK_SAMPLES
from wavemark.inspect_dsp.frequency import compute_frequency_analysis
from wavemark.inspect_dsp.models import InspectReport, Measurement
from wavemark.inspect_dsp.preprocess import (
    load_analysis_window,
    stream_preprocess_and_temporal,
)
from wavemark.inspect_dsp.spectral import compute_spectral_and_bandwidth
from wavemark.inspect_dsp.spectrogram import build_spectrogram_summary
from wavemark.inspect_dsp.stft_core import DEFAULT_NFFT, compute_shared_stft
from wavemark.inspect_dsp.temporal import analyze_bursts

DEFAULT_MAX_ANALYSIS_SAMPLES = 4_194_304  # 4 Mi samples bounded STFT window


def run_inspection(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    nfft: int = DEFAULT_NFFT,
    overlap_ratio: float = 0.5,
    window: str = "hann",
    max_samples: int = DEFAULT_MAX_ANALYSIS_SAMPLES,
    remove_dc: bool = False,
    burst_threshold_db: float = 6.0,
    min_burst_samples: int = 64,
    min_gap_samples: int = 64,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> InspectReport:
    """Run full-recording streaming preprocessing/bursts and windowed STFT DSP."""
    reader = open_recording(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    info = reader.info
    sr_hz = info.metadata.sample_rate_hz.value if info.metadata.sample_rate_hz else None

    # 1. Full-recording streaming pass (integrity, DC, RMS/peak, envelope, block powers)
    prep = stream_preprocess_and_temporal(
        reader,
        sample_rate_hz=sr_hz,
        chunk_samples=chunk_samples,
    )

    # 2. Full-recording burst detection
    burst_analysis = analyze_bursts(
        prep.block_powers,
        block_size=prep.block_size,
        total_samples=prep.total_samples,
        sample_rate_hz=sr_hz,
        threshold_db=burst_threshold_db,
        min_burst_samples=min_burst_samples,
        min_gap_samples=min_gap_samples,
    )

    # 3. Bounded analysis window + single shared STFT pass
    analysis_samples = load_analysis_window(
        reader,
        max_samples=max_samples,
        dc_offset=prep.dc_offset,
        remove_dc=remove_dc,
    )
    stft = compute_shared_stft(
        analysis_samples,
        is_complex=info.is_complex,
        sample_rate_hz=sr_hz,
        nfft=nfft,
        overlap_ratio=overlap_ratio,
        window=window,
    )

    # 4. Derive spectral, bandwidth, frequency, and spectrogram from shared STFT
    spectral_analysis, bandwidth_analysis, peak_freq = compute_spectral_and_bandwidth(stft)
    frequency_analysis = compute_frequency_analysis(stft, peak_freq)
    spectrogram = build_spectrogram_summary(stft)

    dsp_parameters = {
        "nfft": stft.nfft_used if stft else nfft,
        "overlap_ratio": overlap_ratio,
        "window": window,
        "max_analysis_samples": max_samples,
        "analysis_samples_used": int(analysis_samples.size),
        "full_recording_samples": prep.total_samples,
        "remove_dc": remove_dc,
        "burst_threshold_db": burst_threshold_db,
        "calibrated": sr_hz is not None and sr_hz > 0,
    }

    return InspectReport(
        file_ref=info.file_ref,
        metadata=info.metadata,
        signal_integrity=prep.signal_integrity,
        temporal_analysis=prep.temporal_analysis,
        spectral_analysis=spectral_analysis,
        spectrogram=spectrogram,
        bandwidth_analysis=bandwidth_analysis,
        frequency_analysis=frequency_analysis,
        burst_analysis=burst_analysis,
        dsp_parameters=dsp_parameters,
    )


__all__ = [
    "DEFAULT_MAX_ANALYSIS_SAMPLES",
    "InspectReport",
    "Measurement",
    "run_inspection",
]
