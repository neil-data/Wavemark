"""Command-line interface for wavemark."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from wavemark import __version__
from wavemark.doctor import DoctorReport, run_doctor
from wavemark.estimate import EstimationReport, run_estimation
from wavemark.inspect_dsp import DEFAULT_MAX_ANALYSIS_SAMPLES, InspectReport, run_inspection
from wavemark.investigate import (
    DEFAULT_HISTORY_DB,
    InvestigationArtifacts,
    rerun_investigation,
    run_investigation,
)


def _add_recording_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("recording", help="Path to the recording file.")
    sub.add_argument(
        "--datatype",
        choices=("cu8", "cs8", "cs16", "cf32"),
        default=None,
        help="IQ sample datatype for headerless raw IQ files.",
    )
    sub.add_argument(
        "--sample-rate",
        type=float,
        default=None,
        dest="sample_rate",
        help="User-supplied sample rate in Hz.",
    )
    sub.add_argument(
        "--center-freq",
        type=float,
        default=None,
        dest="center_freq",
        help="User-supplied center frequency in Hz.",
    )
    sub.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )


def _add_dsp_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--nfft", type=int, default=1024, help="STFT FFT size (default: 1024).")
    sub.add_argument(
        "--max-samples",
        type=int,
        default=DEFAULT_MAX_ANALYSIS_SAMPLES,
        dest="max_samples",
        help="Max samples for bounded STFT analysis window.",
    )
    sub.add_argument(
        "--remove-dc",
        action="store_true",
        dest="remove_dc",
        help="Subtract estimated DC offset before STFT analysis.",
    )
    sub.add_argument(
        "--burst-threshold-db",
        type=float,
        default=6.0,
        dest="burst_threshold_db",
        help="Burst detection threshold above noise floor in dB (default: 6.0).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level wavemark argument parser."""
    parser = argparse.ArgumentParser(
        prog="wavemark",
        description="Local-first RF metadata doctor and reproducible investigation workbench.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_sub = subparsers.add_parser(
        "doctor",
        help="Run metadata integrity checks on a recording.",
        description="Run Gate A Metadata Doctor checks on an IQ, WAV, or SigMF recording.",
    )
    _add_recording_options(doctor_sub)

    inspect_sub = subparsers.add_parser(
        "inspect",
        help="Run DSP signal inspection on a recording.",
        description="Run streaming preprocessing, burst detection, and STFT spectral inspection.",
    )
    _add_recording_options(inspect_sub)
    _add_dsp_options(inspect_sub)
    inspect_sub.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="STFT window overlap ratio in [0, 0.95] (default: 0.5).",
    )
    inspect_sub.add_argument("--window", default="hann", help="STFT window function (default: hann).")
    inspect_sub.add_argument(
        "--estimate",
        action="store_true",
        help="Include classical parameter estimates with error bars.",
    )

    report_sub = subparsers.add_parser(
        "report",
        help="Run full investigation and generate JSON manifest + offline HTML report.",
        description="Run Gate A -> Inspect -> Estimate -> Classify -> Gate B and write JSON/HTML.",
    )
    _add_recording_options(report_sub)
    _add_dsp_options(report_sub)
    report_sub.add_argument(
        "--output-dir",
        default=None,
        dest="output_dir",
        help="Directory for manifest and HTML report (default: recording directory).",
    )
    report_sub.add_argument(
        "--model",
        default=None,
        dest="model_path",
        help="Optional saved SignalFamilyBaseline JSON model path.",
    )
    report_sub.add_argument(
        "--db",
        default=str(DEFAULT_HISTORY_DB),
        dest="db_path",
        help="SQLite run-history database path.",
    )

    rerun_sub = subparsers.add_parser(
        "rerun",
        help="Reproduce an investigation from a JSON manifest.",
        description="Replay an investigation from a manifest and verify SHA-256 + reproducibility.",
    )
    rerun_sub.add_argument("manifest", help="Path to the .wavemark.manifest.json file.")
    rerun_sub.add_argument(
        "--db",
        default=str(DEFAULT_HISTORY_DB),
        dest="db_path",
        help="SQLite run-history database path.",
    )
    rerun_sub.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    return parser


def _emit_doctor(report: DoctorReport, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return

    print(f"file       : {report.file_ref.path}")
    print(f"size       : {report.file_ref.size_bytes} bytes")
    print(f"sha256     : {report.file_ref.sha256}")
    print(f"gate_a     : {report.gate_a.value}")
    print(f"calibrated : {report.frequency_axis_calibrated}")
    if report.datatype_candidates:
        top = report.datatype_candidates[0]
        print(f"top_dtype  : {top.datatype} (score={top.score})")
    print("checks:")
    for chk in report.checks:
        print(f"  [{chk.status.value.upper():4s}] {chk.name}: {chk.summary}")


def _emit_inspect(
    report: InspectReport,
    est_report: EstimationReport | None,
    as_json: bool,
) -> None:
    if as_json:
        payload = report.to_dict()
        if est_report is not None:
            payload["parameter_estimates"] = est_report.to_dict()["estimates"]
        print(json.dumps(payload, indent=2))
        return

    print(f"file       : {report.file_ref.path}")
    print(f"samples    : {report.signal_integrity['total_samples']}")
    print(f"calibrated : {report.dsp_parameters['calibrated']}")
    rms = report.temporal_analysis["rms_amplitude"]
    crest = report.temporal_analysis["crest_factor"]
    print(f"rms / crest: {rms['value']} / {crest['value']} {crest['unit']}")
    if report.spectral_analysis.get("available"):
        peak = report.spectral_analysis["peak_frequency"]
        obw = report.bandwidth_analysis["occupied_bandwidth_99"]
        cfo = report.frequency_analysis["coarse_cfo_estimate"]
        print(f"peak_freq  : {peak['value']} {peak['unit']}")
        print(f"obw_99     : {obw['value']} {obw['unit']}")
        print(f"coarse_cfo : {cfo['value']} {cfo['unit']}")
    bursts = report.burst_analysis["burst_count"]
    duty = report.burst_analysis["duty_cycle"]
    print(f"bursts     : {bursts['value']} (duty_cycle={duty['value']})")
    if est_report is not None:
        print("estimates:")
        for name, est in est_report.to_dict()["estimates"].items():
            if est["valid"]:
                print(f"  {name}: {est['value']} +/- {est['uncertainty']} {est['unit']}")
            else:
                print(f"  {name}: abstained ({est['abstention_reason']})")


def _emit_report(artifacts: InvestigationArtifacts, as_json: bool) -> None:
    m = artifacts.manifest
    if as_json:
        payload = {
            "run_id": m.run_id,
            "gate_a": m.gate_a,
            "gate_b": m.gate_b.to_dict(),
            "manifest_path": str(artifacts.manifest_path),
            "html_path": str(artifacts.html_path),
            "file": m.file_ref.to_dict(),
            "unresolved_questions": m.unresolved_questions,
        }
        print(json.dumps(payload, indent=2))
        return

    print(f"run_id     : {m.run_id}")
    print(f"gate_a     : {m.gate_a}")
    print(f"gate_b     : {m.gate_b.status.value}")
    print(f"manifest   : {artifacts.manifest_path}")
    print(f"html       : {artifacts.html_path}")


def _emit_rerun(res: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(res, indent=2))
        return

    print(f"original_run : {res['original_run_id']}")
    print(f"replayed_run : {res['replayed_run_id']}")
    print(f"hash_match   : {res['hash_match']}")
    print(f"reproducible : {res['reproducible']}")
    print(f"gate_a       : {res['original_gate_a']} -> {res['replayed_gate_a']}")
    print(f"gate_b       : {res['original_gate_b']} -> {res['replayed_gate_b']}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for wavemark."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "doctor":
            try:
                report = run_doctor(
                    args.recording,
                    datatype=args.datatype,
                    sample_rate_hz=args.sample_rate,
                    center_freq_hz=args.center_freq,
                )
            except (OSError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            _emit_doctor(report, as_json=args.as_json)
            return 0

        if args.command == "inspect":
            inspect_report = run_inspection(
                args.recording,
                datatype=args.datatype,
                sample_rate_hz=args.sample_rate,
                center_freq_hz=args.center_freq,
                nfft=args.nfft,
                overlap_ratio=args.overlap,
                window=args.window,
                max_samples=args.max_samples,
                remove_dc=args.remove_dc,
                burst_threshold_db=args.burst_threshold_db,
            )
            est_report = (
                run_estimation(
                    args.recording,
                    datatype=args.datatype,
                    sample_rate_hz=args.sample_rate,
                    center_freq_hz=args.center_freq,
                    nfft=args.nfft,
                    max_samples=args.max_samples,
                    remove_dc=args.remove_dc,
                )
                if args.estimate
                else None
            )
            _emit_inspect(inspect_report, est_report, as_json=args.as_json)
            return 0

        if args.command == "report":
            artifacts = run_investigation(
                args.recording,
                output_dir=args.output_dir,
                db_path=args.db_path,
                datatype=args.datatype,
                sample_rate_hz=args.sample_rate,
                center_freq_hz=args.center_freq,
                nfft=args.nfft,
                max_samples=args.max_samples,
                remove_dc=args.remove_dc,
                burst_threshold_db=args.burst_threshold_db,
                model_path=args.model_path,
            )
            _emit_report(artifacts, as_json=args.as_json)
            return 0

        if args.command == "rerun":
            res = rerun_investigation(args.manifest, db_path=args.db_path)
            _emit_rerun(res, as_json=args.as_json)
            return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
