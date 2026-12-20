"""Self-contained offline HTML report generator with inline SVG plots."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from wavemark.investigate.planner import InvestigationManifest


def _svg_psd(psd: dict[str, Any], peak_freq: float | None, noise_db: float | None) -> str:
    freqs: list[float] = psd.get("freqs", [])
    power_db: list[float] = psd.get("power_db", [])
    if len(power_db) < 2 or len(freqs) != len(power_db):
        return '<p class="muted">No PSD data available.</p>'

    w, h, pad = 680, 180, 16
    vmin, vmax = min(power_db), max(power_db)
    span = (vmax - vmin) if (vmax - vmin) > 1e-12 else 1.0
    w_in, h_in = w - 2 * pad, h - 2 * pad
    n = len(power_db)

    pts = [
        f"{pad + (i / (n - 1)) * w_in:.1f},{pad + h_in - ((v - vmin) / span) * h_in:.1f}"
        for i, v in enumerate(power_db)
    ]

    overlays: list[str] = []
    if noise_db is not None and vmin <= noise_db <= vmax:
        ny = pad + h_in - ((noise_db - vmin) / span) * h_in
        overlays.append(
            f'<line x1="{pad}" y1="{ny:.1f}" x2="{w - pad}" y2="{ny:.1f}" '
            f'stroke="#94a3b8" stroke-dasharray="4,4" stroke-width="1.2"/>'
        )
    if peak_freq is not None and freqs[-1] > freqs[0]:
        px = pad + ((peak_freq - freqs[0]) / (freqs[-1] - freqs[0])) * w_in
        overlays.append(
            f'<line x1="{px:.1f}" y1="{pad}" x2="{px:.1f}" y2="{h - pad}" '
            f'stroke="#dc2626" stroke-dasharray="3,3" stroke-width="1.2"/>'
        )

    unit = html.escape(str(psd.get("freq_unit", "Hz")))
    return (
        f'<svg viewBox="0 0 {w} {h}" class="plot" role="img" aria-label="Welch-Averaged PSD">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc" rx="6"/>'
        f'{"".join(overlays)}'
        f'<polyline fill="none" stroke="#0f766e" stroke-width="1.8" points="{" ".join(pts)}"/>'
        f'<text x="{pad}" y="13" font-size="11" fill="#334155">'
        f'Welch-Averaged PSD (dBFS) | {freqs[0]:g} to {freqs[-1]:g} {unit} '
        f'| min={vmin:.1f}, max={vmax:.1f} dBFS</text>'
        "</svg>"
    )


def _svg_envelope(env: dict[str, Any]) -> str:
    rms: list[float] = env.get("rms", [])
    peak: list[float] = env.get("peak", [])
    if len(rms) < 2:
        return '<p class="muted">No envelope data available.</p>'

    w, h, pad = 680, 165, 16
    all_vals = rms + (peak if len(peak) == len(rms) else [])
    vmin, vmax = min(all_vals), max(all_vals)
    span = (vmax - vmin) if (vmax - vmin) > 1e-12 else 1.0
    w_in, h_in = w - 2 * pad, h - 2 * pad
    n = len(rms)

    def _pts(vals: list[float]) -> str:
        return " ".join(
            f"{pad + (i / (n - 1)) * w_in:.1f},{pad + h_in - ((v - vmin) / span) * h_in:.1f}"
            for i, v in enumerate(vals)
        )

    peak_line = (
        f'<polyline fill="none" stroke="#93c5fd" stroke-width="1.3" points="{_pts(peak)}"/>'
        if len(peak) == n
        else ""
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" class="plot" role="img" aria-label="Waveform Envelope">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc" rx="6"/>'
        f"{peak_line}"
        f'<polyline fill="none" stroke="#1d4ed8" stroke-width="1.8" points="{_pts(rms)}"/>'
        f'<text x="{pad}" y="13" font-size="11" fill="#334155">'
        f"Waveform Envelope (RMS dark blue, Peak light blue) | max={vmax:.4f}</text>"
        "</svg>"
    )


def _svg_spectrogram(spec: dict[str, Any]) -> str:
    if not spec.get("available"):
        return '<p class="muted">Spectrogram unavailable.</p>'
    mat: list[list[float]] = spec["power_db"]
    if not mat or not mat[0]:
        return '<p class="muted">Empty spectrogram matrix.</p>'

    n_f, n_t = len(mat), len(mat[0])
    flat = [v for row in mat for v in row]
    vmin, vmax = min(flat), max(flat)
    span = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0

    w, h, top_pad = 680, 210, 20
    h_grid = h - top_pad
    cw = w / n_t
    ch = h_grid / n_f
    rects: list[str] = []
    for fi, row in enumerate(mat):
        y = top_pad + (n_f - 1 - fi) * ch
        for ti, val in enumerate(row):
            norm = max(0.0, min(1.0, (val - vmin) / span))
            r = int(20 + 225 * norm)
            g = int(30 + 180 * (norm**1.3))
            b = int(95 + 120 * (1.0 - norm))
            rects.append(
                f'<rect x="{ti * cw:.1f}" y="{y:.1f}" width="{cw + 0.5:.1f}" '
                f'height="{ch + 0.5:.1f}" fill="rgb({r},{g},{b})"/>'
            )

    f_unit = html.escape(str(spec.get("freq_unit", "Hz")))
    t_unit = html.escape(str(spec.get("time_unit", "s")))
    freqs = spec.get("freqs", [])
    times = spec.get("times", [])
    f_lbl = f"{freqs[0]:g}..{freqs[-1]:g} {f_unit}" if freqs else f_unit
    t_lbl = f"{times[0]:g}..{times[-1]:g} {t_unit}" if times else t_unit

    return (
        f'<svg viewBox="0 0 {w} {h}" class="plot" role="img" aria-label="Spectrogram">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc" rx="6"/>'
        f'<text x="12" y="14" font-size="11" fill="#334155">'
        f"Spectrogram | freq: {f_lbl} | time: {t_lbl} | {vmin:.1f}..{vmax:.1f} dBFS</text>"
        f'{"".join(rects)}</svg>'
    )


def _measurement_row(label: str, m: dict[str, Any] | None) -> str:
    if not m:
        return ""
    cal = "calibrated" if m.get("calibrated") else "uncalibrated"
    return (
        f"<tr><td>{html.escape(label)}</td>"
        f"<td><code>{html.escape(str(m.get('value')))}</code> {html.escape(str(m.get('unit', '')))}</td>"
        f"<td>{cal}</td>"
        f"<td>{html.escape(str(m.get('method', '')))}</td></tr>"
    )


def render_html_report(
    manifest: InvestigationManifest | dict[str, Any],
    *,
    manifest_path: str | Path | None = None,
) -> str:
    """Render a self-contained offline HTML investigation report with all 8 sections."""
    data = manifest.to_dict() if isinstance(manifest, InvestigationManifest) else manifest
    file_info = data["file"]
    gate_a = str(data["gate_a"])
    gate_b = data["gate_b"]
    doctor_data = data["doctor"]
    doctor_checks = doctor_data["checks"]
    dtype_candidates = doctor_data.get("datatype_candidates", [])
    inspect_data = data.get("inspect") or {}
    estimates = data.get("estimates") or {}
    classification = data.get("classification") or {}
    attempts = data.get("attempt_log") or []
    unresolved = data.get("unresolved_questions") or []

    # 1. Doctor summary + datatype candidates
    doctor_rows = "".join(
        f"<tr><td>{html.escape(c['name'])}</td>"
        f"<td><span class='badge badge-{html.escape(c['status'])}'>{html.escape(c['status'].upper())}</span></td>"
        f"<td>{html.escape(c['summary'])}</td>"
        f"<td class='muted'>{html.escape('; '.join(c.get('evidence', [])))}</td></tr>"
        for c in doctor_checks
    )
    cand_rows = "".join(
        f"<tr><td><code>{html.escape(c['datatype'])}</code></td>"
        f"<td>{c['score']:.3f}</td>"
        f"<td>{html.escape('; '.join(c.get('evidence', [])))}</td></tr>"
        for c in dtype_candidates
    )

    # 2. Inline SVG plots
    psd_svg = ""
    env_svg = ""
    spec_svg = ""
    if inspect_data:
        spec_an = inspect_data.get("spectral_analysis", {})
        psd = spec_an.get("psd", {})
        peak_val = spec_an.get("peak_frequency", {}).get("value") if spec_an.get("available") else None
        noise_val = spec_an.get("noise_floor_db", {}).get("value") if spec_an.get("available") else None
        if psd:
            psd_svg = _svg_psd(psd, peak_val, noise_val)
        env = inspect_data.get("temporal_analysis", {}).get("envelope", {})
        if env:
            env_svg = _svg_envelope(env)
        spec_svg = _svg_spectrogram(inspect_data.get("spectrogram", {}))

    # 3. Measurements (DSP + Parameter Estimates)
    dsp_rows = ""
    if inspect_data:
        ta = inspect_data.get("temporal_analysis", {})
        sa = inspect_data.get("spectral_analysis", {})
        ba = inspect_data.get("bandwidth_analysis", {})
        fa = inspect_data.get("frequency_analysis", {})
        bua = inspect_data.get("burst_analysis", {})
        for lbl, m in (
            ("RMS Amplitude", ta.get("rms_amplitude")),
            ("Peak Amplitude", ta.get("peak_amplitude")),
            ("Crest Factor", ta.get("crest_factor")),
            ("Duration", ta.get("duration")),
            ("Spectral Peak", sa.get("peak_frequency") if sa.get("available") else None),
            ("Noise Floor", sa.get("noise_floor_db") if sa.get("available") else None),
            ("Spectral Flatness", sa.get("spectral_flatness") if sa.get("available") else None),
            ("Spectral Entropy", sa.get("spectral_entropy") if sa.get("available") else None),
            ("Occupied BW (99%)", ba.get("occupied_bandwidth_99") if ba.get("available") else None),
            ("Bandwidth (-3 dB)", ba.get("bandwidth_3db") if ba.get("available") else None),
            ("Spectral Centroid", fa.get("spectral_centroid") if fa.get("available") else None),
            ("Coarse CFO", fa.get("coarse_cfo_estimate") if fa.get("available") else None),
            ("Burst Count", bua.get("burst_count")),
            ("Duty Cycle", bua.get("duty_cycle")),
        ):
            dsp_rows += _measurement_row(lbl, m)

    est_rows = ""
    assumptions_list: list[str] = []
    for name, est in estimates.items():
        for a in est.get("assumptions", []):
            if a not in assumptions_list:
                assumptions_list.append(a)
        if est.get("valid"):
            val_str = f"{est['value']} +/- {est['uncertainty']} {est['unit']}"
            status_badge = "<span class='badge badge-pass'>VALID</span>"
        else:
            val_str = est.get("abstention_reason") or "Abstained"
            status_badge = "<span class='badge badge-warn'>ABSTAINED</span>"
        est_rows += (
            f"<tr><td>{html.escape(name)}</td><td>{status_badge}</td>"
            f"<td>{html.escape(val_str)}</td><td>{html.escape(est['method'])}</td></tr>"
        )

    # 4. Candidate Hypotheses & Confidence
    hyp_parts: list[str] = []
    if classification:
        if classification.get("abstained"):
            hyp_parts.append(
                f"<p><span class='badge badge-warn'>ABSTAINED</span> "
                f"{html.escape(str(classification.get('abstention_reason')))}</p>"
            )
        else:
            hyp_parts.append(
                f"<p><span class='badge badge-pass'>PREDICTED</span> "
                f"<strong>{html.escape(str(classification.get('predicted_family')))}</strong> "
                f"(calibrated confidence: {classification.get('confidence')})</p>"
            )
        probs = classification.get("class_probabilities") or {}
        if probs:
            prob_rows = "".join(
                f"<tr><td>{html.escape(k)}</td><td>{v:.4f}</td></tr>"
                for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            )
            hyp_parts.append(
                f"<table><thead><tr><th>Family</th><th>Probability</th></tr></thead>"
                f"<tbody>{prob_rows}</tbody></table>"
            )
    chirp_extra = (estimates.get("chirp_rate") or {}).get("extra") or {}
    if "lora_sf_candidate" in chirp_extra:
        hyp_parts.append(
            f"<p><strong>LoRa Parameter Hypothesis:</strong> SF={chirp_extra['lora_sf_candidate']}, "
            f"symbol_rate={chirp_extra.get('lora_symbol_rate_hz')} Hz</p>"
        )
    supported_items = "".join(
        f"<li>{html.escape(s)}</li>" for s in gate_b.get("supported_claims", [])
    )
    if supported_items:
        hyp_parts.append(f"<p><strong>Gate B Supported Claims:</strong></p><ul>{supported_items}</ul>")
    hyp_html = "".join(hyp_parts) or "<p class='muted'>No candidate hypotheses generated.</p>"

    # 5. Limitations & Unresolved Questions
    limitation_items: list[str] = []
    for w in doctor_data.get("warnings", []):
        limitation_items.append(f"Doctor warning: {w}")
    for a in assumptions_list:
        limitation_items.append(f"Estimator assumption: {a}")
    for u in unresolved:
        limitation_items.append(f"Unresolved: {u}")
    limitations_html = (
        "".join(f"<li>{html.escape(item)}</li>" for item in limitation_items)
        or "<li class='muted'>None</li>"
    )

    # 6. Failed / Abstained Attempts + Full Timeline
    failed_attempts = [
        a for a in attempts if a["status"] in ("stop", "skipped", "abstained", "rejected", "fail")
    ]
    failed_html = (
        "<ul>"
        + "".join(
            f"<li><strong>{html.escape(a['step'])}</strong> ({html.escape(a['status'])}): "
            f"{html.escape(a['detail'])}</li>"
            for a in failed_attempts
        )
        + "</ul>"
        if failed_attempts
        else "<p class='muted'>No failed or skipped pipeline steps.</p>"
    )
    attempt_rows = "".join(
        f"<tr><td>{html.escape(a['step'])}</td><td>{html.escape(a['status'])}</td>"
        f"<td>{html.escape(a['detail'])}</td><td>{a['duration_ms']} ms</td></tr>"
        for a in attempts
    )

    # 7. Reproducibility details
    manifest_arg = str(manifest_path) if manifest_path else "<manifest.json>"
    inputs_json = html.escape(json.dumps(data.get("inputs", {}), indent=2))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Wavemark Report — {html.escape(Path(file_info['path']).name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px auto; max-width: 1000px; color: #0f172a; background: #ffffff; line-height: 1.5; padding: 0 16px; }}
  h1, h2 {{ margin-top: 26px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; background: #f8fafc; padding: 14px; border-radius: 8px; border: 1px solid #e2e8f0; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
  .badge-pass, .badge-proceed, .badge-accepted {{ background: #dcfce7; color: #166534; }}
  .badge-warn, .badge-unresolved {{ background: #fef9c3; color: #854d0e; }}
  .badge-fail, .badge-stop, .badge-rejected {{ background: #fee2e2; color: #991b1b; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  .plot {{ width: 100%; height: auto; margin-top: 10px; border: 1px solid #e2e8f0; border-radius: 6px; }}
  .muted {{ color: #64748b; }}
  code, pre {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 13px; }}
  pre {{ padding: 10px; overflow-x: auto; }}
</style>
</head>
<body>
  <h1>Wavemark Investigation Report</h1>
  <div class="meta-grid">
    <div><strong>File:</strong><br/><code>{html.escape(file_info['path'])}</code></div>
    <div><strong>Size:</strong><br/>{file_info['size_bytes']} bytes</div>
    <div><strong>SHA-256:</strong><br/><code>{html.escape(file_info['sha256'][:16])}...</code></div>
    <div><strong>Run ID / Version:</strong><br/><code>{html.escape(data['run_id'])}</code> (v{html.escape(data['software_version'])})</div>
    <div><strong>Gate A (Integrity):</strong><br/><span class="badge badge-{html.escape(gate_a)}">{html.escape(gate_a.upper())}</span></div>
    <div><strong>Gate B (Evidence):</strong><br/><span class="badge badge-{html.escape(gate_b['status'])}">{html.escape(gate_b['status'].upper())}</span></div>
  </div>

  <h2>1. Doctor Summary (Gate A)</h2>
  <p>Frequency axis calibrated: <strong>{doctor_data.get('frequency_axis_calibrated')}</strong></p>
  <table><thead><tr><th>Check</th><th>Status</th><th>Summary</th><th>Evidence</th></tr></thead><tbody>{doctor_rows}</tbody></table>
  <h3>Datatype Plausibility Candidates</h3>
  <table><thead><tr><th>Datatype</th><th>Score</th><th>Evidence</th></tr></thead><tbody>{cand_rows or "<tr><td colspan='3' class='muted'>None</td></tr>"}</tbody></table>

  <h2>2. Signal Inspection Plots</h2>
  {psd_svg}
  {env_svg}
  {spec_svg}

  <h2>3. Measurements &amp; Parameter Estimates</h2>
  <table><thead><tr><th>DSP Metric</th><th>Value</th><th>Calibration</th><th>Method</th></tr></thead><tbody>{dsp_rows or "<tr><td colspan='4' class='muted'>DSP skipped</td></tr>"}</tbody></table>
  <h3>Parameter Estimates (with Error Bars)</h3>
  <table><thead><tr><th>Parameter</th><th>Status</th><th>Estimate / Reason</th><th>Method</th></tr></thead><tbody>{est_rows or "<tr><td colspan='4' class='muted'>Not run</td></tr>"}</tbody></table>

  <h2>4. Candidate Hypotheses &amp; Confidence</h2>
  {hyp_html}

  <h2>5. Limitations &amp; Unresolved Questions</h2>
  <ul>{limitations_html}</ul>

  <h2>6. Failed &amp; Abstained Attempts</h2>
  {failed_html}
  <h3>Full Investigation Timeline</h3>
  <table><thead><tr><th>Step</th><th>Status</th><th>Detail</th><th>Duration</th></tr></thead><tbody>{attempt_rows}</tbody></table>

  <h2>7. Reproducibility Details</h2>
  <p>Full SHA-256: <code>{html.escape(file_info['sha256'])}</code></p>
  <p>Created UTC: <code>{html.escape(data['created_at_utc'])}</code> | Manifest v{html.escape(data['manifest_version'])}</p>
  <p>Replay command: <code>wavemark rerun {html.escape(manifest_arg)}</code></p>
  <pre>{inputs_json}</pre>
</body>
</html>
"""


def write_html_report(
    manifest: InvestigationManifest | dict[str, Any],
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> Path:
    """Write a self-contained offline HTML report to disk."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_html_report(manifest, manifest_path=manifest_path),
        encoding="utf-8",
    )
    return out
