<p align="center">
  <img src="docs/images/wavemark_banner.png" alt="Wavemark" width="100%"/>
</p>

<h3 align="center">Local-First RF Metadata Doctor &amp; Reproducible Investigation Workbench</h3>

<p align="center">
  <em>Turn an unknown or poorly documented RF recording into a structured, reproducible technical investigation, with honest reporting of what could not be determined.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/stage-v0.1_MVP_CLI-0f766e" alt="Stage v0.1 MVP CLI"/>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-blue" alt="Python >= 3.10"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"/>
  <img src="https://img.shields.io/badge/tests-44%20passed-brightgreen" alt="Tests 44 passed"/>
</p>

---

## Overview

RF analysts receive raw `.iq`, `.wav`, and SigMF recordings where missing sample rates, wrong datatypes, truncation, clipping, or DC offset can silently invalidate every downstream DSP measurement.

**Wavemark** (`wavemark-rf`) is a **local-first, CLI-first** Python library and investigation workbench built around a strict principle:

> **DSP performs the signal mathematics; classical/ML models estimate and classify only where validated; a deterministic state-machine planner selects and evaluates tests; the report shows what is supported, what remains uncertain, and why.**

Raw recordings are opened **strictly read-only** (`np.memmap` / chunked streaming) and identified by path + SHA-256 hash—originals are never modified and raw IQ never leaves your machine.

---

## Core Capabilities (`v0.1` MVP)

| Module | What It Does |
| :--- | :--- |
| **1. Ingestion & Provenance** | Streaming / `np.memmap` readers for raw IQ (`cu8`, `cs8`, `cs16`, `cf32`), RIFF WAV (1-ch real & 2-ch I/Q), and SigMF (`.sigmf-meta` + `.sigmf-data`). Every metadata field is tagged `declared`, `user-supplied`, or `inferred`—missing sample rates are **never** silently guessed. |
| **2. RF Metadata Doctor (Gate A)** | Ranked datatype plausibility (`cu8`, `cs8`, `cs16`, `cf32`), truncation & 4 GiB RIFF limit checks, clipping % & sample locations, DC offset & I/Q gain/phase imbalance, dead/constant sections, CLI-vs-header conflict detection, and sample-rate vs. occupied-bandwidth sanity. |
| **3. Inspection DSP** | Single-pass shared STFT (`numpy` / `scipy`) producing Welch-averaged PSD, parabolic peak interpolation, spectral flatness & entropy, 99% / -3 dB / -10 dB bandwidths, distinct peak / centroid / assumption-tagged coarse CFO, burst detection with hysteresis, and compact spectrograms. |
| **4. Parameter Estimation** | Bandwidth, frequency offset, SNR, and chirp/symbol rate with uncertainty (`+/-` error bars), stated operating conditions, and explicit abstention on weak/noise-like signals. |
| **5. Conditional Classification** | Auditable classical baseline (`StandardScaler` + `LogisticRegression`) with leakage-free grouped splitting (`70/15/15` by session/device), Expected Calibration Error (ECE), and explicit abstention when verified real data is insufficient. |
| **6. Planner, Gate B & Offline Report** | Deterministic state-machine planner, Evidence Validator (Gate B: `accepted` / `rejected` / `unresolved`), SQLite run history, JSON manifest, self-contained offline HTML report (inline SVG plots, zero external CDNs), and `wavemark rerun`. |

---

## Quickstart

```powershell
# Clone and install in an isolated virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run tests
pytest -v
```

### CLI Commands

```powershell
# 1. Run Gate A integrity checks
wavemark doctor path/to/recording.sigmf-meta
wavemark doctor path/to/unknown.iq --datatype cf32 --sample-rate 2000000

# 2. Run DSP signal inspection (add --estimate for parameter error bars)
wavemark inspect path/to/recording.sigmf-meta --estimate

# 3. Run full investigation -> JSON manifest + self-contained offline HTML report
wavemark report path/to/recording.sigmf-meta --output-dir ./reports

# 4. Replay an investigation from a manifest and verify SHA-256 + version reproducibility
wavemark rerun ./reports/recording.sigmf-data.wavemark.manifest.json
```

---

## Real-Dataset Verification (`v0.1`)

Verified against real public RF recordings (no synthetic training data, no self-recorded captures):

```text
$ wavemark doctor LoRaIQ/25_01_15-10_17/rrh1/10.sigmf-meta
gate_a     : proceed
calibrated : True
top_dtype  : cf32 (score=0.95)
  [PASS] format_datatype_plausibility: Datatype 'cf32' is plausible (score=0.95).
  [PASS] truncation: File size and payload length are consistent with sample format.
  [PASS] sample_rate_sanity: Sample rate is 250000 Hz (declared).
  [PASS] clipping_saturation: 0.0000% samples clipped (0/18258).
  [PASS] dc_offset_iq_imbalance: DC ratio=0.0089, gain imbalance=-0.023 dB, phase imbalance=+1.09 deg.
  [PASS] dead_sections: 0 dead/constant samples (0.0000%), 0 non-finite samples.

$ wavemark inspect LoRaIQ/25_01_15-10_17/rrh1/10.sigmf-meta --estimate
obw_99     : 129394.53125 Hz
bursts     : 1 (duty_cycle=0.497754)
estimates:
  bandwidth: 129394.53125 +/- 10073.63568 Hz
  snr: 21.467 +/- 0.5 dB
  chirp_rate: 122008230.6174 +/- 8835710.1569 Hz/s   # matches LoRa SF7 (BW^2 / 2^7 = 122,070,312.5 Hz/s)
```

| Dataset | Purpose Tested | Gate A | Gate B | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **LoRaIQ** (EPFL, Zenodo) | Doctor, DSP, chirp/BW/SNR estimation | `proceed` | `accepted` | Chirp rate within 0.05% of theoretical SF7 |
| **FPV Analogue Video IQ** (Zenodo) | Streaming `cf32`, OBW, corruption harness | `warn` | `accepted` | 14.0 MHz OBW at 20 MSPS; 10/10 corrupted copies caught |
| **Tampere GNSS RFF** (Zenodo) | Clean + spoofed `.mat` → SigMF, uncalibrated axis | `warn` | `unresolved` | Sample rate undeclared; axis marked `cycles/sample` |
| **ORACLE Dataset 1** (Northeastern) | Large `complex128` → `cf32` OTA Wi-Fi capture | `warn` | `unresolved` | Sample rate undeclared in `.sigmf-meta` |

---

## Repository Structure

```text
wavemark/
├── pyproject.toml
├── LICENSE
├── src/wavemark/
│   ├── cli.py              # CLI: doctor, inspect, report, rerun
│   ├── files.py            # Read-only ImmutableFileRef + chunked SHA-256
│   ├── provenance.py       # declared | user-supplied | inferred metadata tags
│   ├── catalogue.py        # Real-data catalogue & excluded-source guard
│   ├── ingest/             # Raw IQ, WAV, and SigMF np.memmap readers
│   ├── doctor/             # Gate A integrity checks & datatype plausibility
│   ├── inspect_dsp/        # Shared STFT, PSD, spectrogram, OBW, bursts, CFO
│   ├── estimate/           # Parameter estimators with uncertainty & LoRaIQ eval
│   ├── classify/           # Conditional classical baseline, ECE & grouped split
│   ├── investigate/        # Deterministic planner, Gate B, SQLite & offline HTML
│   └── benchmarks/         # Corrupted-copy Doctor harness & benchmark runner
└── tests/                  # 44 unit & integration tests (pytest)
```

---

## Roadmap: Stage 2 Local Desktop Workbench (Vision)

`v0.1` is deliberately **CLI + offline HTML first** with zero web-server or GUI overhead. Once external tester feedback validates the core investigation workflow, Stage 2 introduces a local desktop workbench over the same `wavemark` Python library:

<p align="center">
  <img src="docs/images/workbench_concept.jpg" alt="Wavemark Stage 2 Desktop Workbench Concept" width="100%"/>
</p>

*(Concept layout only — not part of `v0.1`.)*

---

## License & Attribution

- **Code:** Released under the [MIT License](LICENSE).
- **Datasets:** Tested exclusively on public real recordings (**LoRaIQ**, **FPV Analogue Video IQ**, **Tampere GNSS RFF**, **ORACLE Dataset 1**). Raw recordings are not redistributed in this repository.
