from pathlib import Path

from tests import references as ref


def test_reference_records_resolve_to_source_anchored_paper_files():
    paper_claim_records = {
        "TP5_TABLE3", "COMPLETE_D_P_EPS", "COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE",
        "COMPLETEP_BRANCH_SCALE", "U_MUP", "MUON_SPECTRAL", "COMPLETE_D_P_TRANSFORMER",
        "COMPLETE_D_P_SCHEDULE", "POWER_LINES_ADAMW", "MUP_MOE_ROUTER_FIXED", "COMPLETE_MUE_ROUTER",
        "MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III", "DEPTH_COHERENCE_CLAIMS",
        "ATTENTION_LOGIT_SCALE", "ATTENTION_LOGIT_SCALE_HEADS",
    }
    assert set(ref.REFERENCE_SOURCES) == paper_claim_records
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


def test_repaired_shallow_horizon_reference_names_its_target_content():
    citation = "`docs/research/completep.md:159`, \"Theory at fixed tokens\""
    assert citation in Path("docs/papers/shallow_horizons.md").read_text()
    assert "Theory at fixed tokens" in Path("docs/research/completep.md").read_text().splitlines()[158]
