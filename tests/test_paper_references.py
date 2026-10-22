from pathlib import Path

import pytest

from tests import references as ref


def _paper_claim_records():
    return {name: getattr(ref, name) for name in ref.REFERENCE_EXPECTED}


def _check_reference_provenance(records):
    assert set(records) == set(ref.REFERENCE_EXPECTED) == set(ref.REFERENCE_SOURCES)
    for name, actual in records.items():
        assert actual == ref.REFERENCE_EXPECTED[name], (
            f"{name}: recorded fields differ from the source transcription"
        )

    expected_papers = {
        "DEPTH_COHERENCE_CLAIMS": {paper for paper, _ in ref.DEPTH_COHERENCE_CLAIMS},
        "ATTENTION_LOGIT_SCALE": set(ref.ATTENTION_LOGIT_SCALE),
        "ATTENTION_LOGIT_SCALE_HEADS": set(ref.ATTENTION_LOGIT_SCALE_HEADS),
    }
    for record, sources in ref.REFERENCE_SOURCES.items():
        if record in expected_papers:
            assert set(sources) == expected_papers[record]
        for paper_name, (filename, anchor, fragment) in sources.items():
            paper = Path(filename)
            assert paper.is_file(), f"{record}/{paper_name}: missing {filename}"
            source_lines = [
                line for line in paper.read_text().splitlines() if anchor in line and fragment in line
            ]
            assert len(source_lines) == 1, (
                f"{record}/{paper_name}: expected one line joining {anchor} to {fragment!r} in {filename}"
            )


def test_reference_records_match_source_transcriptions_and_anchors():
    _check_reference_provenance(_paper_claim_records())


@pytest.mark.parametrize(
    ("record", "field"),
    [(record, field) for record, claims in ref.REFERENCE_EXPECTED.items() for field in claims],
)
def test_reference_provenance_detects_every_recorded_value_mutation(record, field):
    records = _paper_claim_records()
    records[record] = dict(records[record])
    records[record][field] = object()
    with pytest.raises(AssertionError, match=f"^{record}:"):
        _check_reference_provenance(records)


def test_repaired_shallow_horizon_reference_names_its_target_content():
    citation = "`docs/research/completep.md`, content \"Theory at fixed tokens; no batch/horizon parameterization\""
    assert citation in Path("docs/papers/shallow_horizons.md").read_text()
    assert "Theory at fixed tokens; no batch/horizon parameterization" in Path("docs/research/completep.md").read_text()
