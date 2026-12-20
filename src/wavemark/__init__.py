"""Wavemark: local-first RF metadata doctor and investigation workbench."""

from wavemark._version import __version__
from wavemark.classify import (
    ClassificationResult,
    DatasetSample,
    InsufficientDataError,
    SignalFamilyBaseline,
    classify_recording,
    evaluate_baseline,
    grouped_split,
)
from wavemark.doctor import (
    CheckResult,
    CheckStatus,
    DatatypeCandidate,
    DoctorReport,
    GateADecision,
    run_doctor,
)
from wavemark.estimate import (
    EstimationReport,
    ParameterEstimate,
    evaluate_against_loraiq_annotations,
    run_estimation,
)
from wavemark.files import ImmutableFileRef, create_file_ref, hash_file
from wavemark.ingest import (
    IQDatatype,
    RawIQReader,
    RecordingInfo,
    RecordingReader,
    SigMFReader,
    WavIQReader,
    open_recording,
)
from wavemark.inspect_dsp import InspectReport, Measurement, run_inspection
from wavemark.investigate import (
    GateBResult,
    GateBStatus,
    InvestigationArtifacts,
    InvestigationManifest,
    RunHistoryStore,
    rerun_investigation,
    run_investigation,
)
from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue

__all__ = [
    "__version__",
    "CheckResult",
    "CheckStatus",
    "ClassificationResult",
    "DatasetSample",
    "DatatypeCandidate",
    "DoctorReport",
    "EstimationReport",
    "GateADecision",
    "GateBResult",
    "GateBStatus",
    "IQDatatype",
    "ImmutableFileRef",
    "InspectReport",
    "InsufficientDataError",
    "InvestigationArtifacts",
    "InvestigationManifest",
    "Measurement",
    "ParameterEstimate",
    "Provenance",
    "RawIQReader",
    "RecordingInfo",
    "RecordingMetadata",
    "RecordingReader",
    "RunHistoryStore",
    "SigMFReader",
    "SignalFamilyBaseline",
    "TaggedValue",
    "WavIQReader",
    "classify_recording",
    "create_file_ref",
    "evaluate_against_loraiq_annotations",
    "evaluate_baseline",
    "grouped_split",
    "hash_file",
    "open_recording",
    "rerun_investigation",
    "run_doctor",
    "run_estimation",
    "run_inspection",
    "run_investigation",
]
