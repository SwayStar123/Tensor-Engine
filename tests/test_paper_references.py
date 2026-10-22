import re
from fractions import Fraction
from pathlib import Path

import pytest

from tensor_engine import Mono
from tests import references as ref


def _parse_exponents(quote):
    axes = {"B": "batch", "D": "tokens"}
    match = re.search(r"\\sqrt\{m_([BD])/m_([BD])\}", quote)
    power = Fraction(1, 2)
    if match is None:
        match = re.search(r"\\frac\{m_([BD])\}\{m_([BD])\}", quote)
        power = Fraction(1)
    assert match is not None, f"unparseable paper exponent: {quote!r}"
    return Mono.of(**{axes[match.group(1)]: power, axes[match.group(2)]: -power})


ROOT = Path(__file__).resolve().parents[1]


def _check_paper_evidence(root=ROOT, evidence=None):
    evidence = ref.PAPER_CLAIM_EVIDENCE if evidence is None else evidence
    assert evidence.keys() == ref.PAPER_CLAIM_RECORDS.keys()
    for name, claims in ref.PAPER_CLAIM_RECORDS.items():
        assert evidence[name].keys() == claims.keys(), f"{name}: evidence does not cover every field"
        for field, source in evidence[name].items():
            if source is None:
                continue
            filename, quote = source
            text = (root / filename).read_text(encoding="utf-8")
            assert text.count(quote) == 1, f"{name}/{field}: quote is not unique in {filename}"
            assert _parse_exponents(quote) == claims[field], (
                f"{name}/{field}: source value differs from the recorded claim"
            )


def test_paper_claim_evidence_covers_every_field_and_matches_source():
    _check_paper_evidence()


def test_paper_claim_evidence_detects_changed_source_value(tmp_path):
    source = Path("docs/papers/complete_d_p.md")
    original_quote = ref.PAPER_CLAIM_EVIDENCE["COMPLETE_D_P_SCHEDULE"]["eps"][1]
    changed_quote = original_quote.replace(r"\sqrt{m_D/m_B}", r"\sqrt{m_B/m_D}")
    changed = (ROOT / source).read_text(encoding="utf-8").replace(original_quote, changed_quote)
    target = tmp_path / source
    target.parent.mkdir(parents=True)
    target.write_text(changed, encoding="utf-8")
    evidence = {name: dict(fields) for name, fields in ref.PAPER_CLAIM_EVIDENCE.items()}
    evidence["COMPLETE_D_P_SCHEDULE"]["eps"] = (str(source), changed_quote)
    with pytest.raises(AssertionError, match="source value differs"):
        _check_paper_evidence(tmp_path, evidence)


CONTENT_CITATIONS = (
    ("docs/papers/shallow_horizons.md", "docs/research/completep.md", "Theory at fixed tokens; no batch/horizon parameterization"),
    ("docs/papers/complete_d_p.md", "docs/research/complete_d_p.md", "Hidden biases / norms (incl. QK-norm)"),
    ("docs/papers/complete_d_p.md", "docs/research/complete_d_p.md", "This is Euler–Maruyama for dΘ_t = −(1/(ησ))"),
    ("docs/papers/complete_d_p.md", "docs/research/complete_d_p.md", "From Malladi et al.: 1−β ∝ κ, and ε ∝ σ ∝ κ^{-1/2}"),
    ("docs/papers/complete_d_p.md", "docs/research/complete_d_p.md", "init variance × c², LR × c, ε × c"),
    ("docs/papers/completep.md", "docs/research/completep.md", "arXiv:2505.01618 (pinned v4"),
    ("docs/papers/completep.md", "docs/research/completep.md", "Table 1 and Eq. 40 both give ε_emb, ε_unemb ∝ N^{-1}"),
    ("docs/papers/completep.md", "docs/research/completep.md", "the appendix and table agree on λ = Θ_{N,L}(N)"),
    ("docs/papers/completep.md", "docs/research/completep.md", "Alternative: reparameterize read-in/readout so one global ε ∝ L^{-α}N^{-1} suffices"),
    ("docs/papers/completep.md", "docs/research/completep.md", "Attention logits use QKᵀ/d_head (1/d, not 1/√d)"),
    ("docs/papers/completep.md", "docs/research/completep.md", "The paper writes −ηλW but does not name a coupled/decoupled implementation"),
    ("docs/papers/completep.md", "docs/research/completep.md", "how width is scaled is not"),
)


def test_paper_audit_content_citations_name_unique_target_content():
    for paper_path, target_path, fragment in CONTENT_CITATIONS:
        paper = (ROOT / paper_path).read_text(encoding="utf-8")
        target = (ROOT / target_path).read_text(encoding="utf-8")
        citation = f'`{target_path}`, content "{fragment}"'
        assert citation in paper, f"missing content citation in {paper_path}: {fragment}"
        assert target.count(fragment) == 1, f"target fragment is not unique in {target_path}: {fragment}"
