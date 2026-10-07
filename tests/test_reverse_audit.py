from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_reviewed_paper_attributions_stay_qualified():
    ngpt = (ROOT / "docs/research/ngpt.md").read_text()
    findings = (ROOT / "docs/findings_log.md").read_text()
    geometry = (ROOT / "tensor_engine/geometry.py").read_text()
    activations = (ROOT / "tensor_engine/activations.py").read_text()

    assert "making all scales scalar costs +0.62%" in ngpt
    assert "does not establish whether this" in ngpt
    assert "normalization is applied before or after RoPE" in ngpt
    assert "does not establish its direction" in ngpt
    assert "extending them to other s is our derivation" in findings
    assert "Engine row-sphere interpretation" in geometry
    assert '"""Retention gate in [exp(DECAY_LOG_FLOOR), 1]."""' in activations
