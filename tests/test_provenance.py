"""Tests for provenance tagging and metadata serialization."""

from __future__ import annotations

from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue


def test_tagged_value_and_metadata_serialization() -> None:
    meta = RecordingMetadata(
        format=TaggedValue("sigmf", Provenance.DECLARED, source="sigmf-meta"),
        datatype=TaggedValue("cf32", Provenance.DECLARED, source="sigmf-meta"),
        sample_rate_hz=TaggedValue(2_000_000.0, Provenance.USER_SUPPLIED, source="cli"),
        center_freq_hz=None,
    )

    data = meta.to_dict()
    assert data["format"] == {
        "value": "sigmf",
        "provenance": "declared",
        "source": "sigmf-meta",
    }
    assert data["sample_rate_hz"]["provenance"] == "user-supplied"
    assert data["center_freq_hz"] is None
    assert data["channels"] is None
