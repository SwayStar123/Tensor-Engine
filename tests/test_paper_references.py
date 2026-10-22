import re
from fractions import Fraction
from pathlib import Path

import pytest

from tensor_engine import Mono
from tests import references as ref


_AXES = {
    "width": (r"m_N", "N", r"\fanin", r"\fanout", r"\rho_d", "d", r"d_\text{input}", r"d_\mathrm{head}"),
    "depth": (r"m_L", "L", r"\mathrm{depth}"),
    "batch": (r"m_B",),
    "tokens": (r"m_D",),
}
_AXIS = {symbol: axis for axis, symbols in _AXES.items() for symbol in symbols}
_TOKEN = re.compile(
    "|".join(re.escape(symbol) + "(?![A-Za-z])" for symbol in sorted(_AXIS, key=len, reverse=True))
    + r"|\\[A-Za-z]+|[A-Za-z]+|\d+(?:\.\d+)?|\S"
)


def _group(tokens):
    """Remove and return the next `{...}` group, or the single next token."""
    first = tokens.pop(0)
    if first != "{":
        return [first]
    group, depth = [], 1
    while depth:
        token = tokens.pop(0)
        depth += (token == "{") - (token == "}")
        group.append(token)
    return group[:-1]


def _scale(tokens):
    """The exponents of the product of the factors in `tokens`; a symbol outside _AXIS is a constant."""
    tokens, total, sign = list(tokens), Mono(), 1
    while tokens:
        token = tokens.pop(0)
        if token == "/":
            sign = -1
            continue
        if token in (r"\frac", r"\nicefrac"):
            value = _scale(_group(tokens)) - _scale(_group(tokens))
        elif token == r"\sqrt":
            value = _scale(_group(tokens)) / 2
        elif token == "{":
            tokens.insert(0, token)
            value = _scale(_group(tokens))
        else:
            value = Mono.of(**{_AXIS[token]: 1}) if token in _AXIS else Mono()
        while tokens and tokens[0] in ("_", "^"):
            script = tokens.pop(0)
            argument = _group(tokens)
            if script == "^" and value.powers:  # a power of a constant is a constant
                value = value * Fraction("".join(argument))
        total += value * sign
        sign = 1
    return total


def _parse_exponents(source):
    r"""The exponents a source states. Parentheticals are annotations, not scales; of "a \| b" the first is read."""
    text = source.quote
    if source.cell is not None:
        text = re.split(r"(?<!\\)\|",text.strip()[1:-1])[source.cell]
    exponents = _scale(_TOKEN.findall(re.sub(r"\([^()]*\)", "", text.split(r"\|")[0])))
    return exponents / 2 if source.variance else exponents


ROOT = Path(__file__).resolve().parents[1]


def _check_source(root, label, source, claim):
    text = (root / source.file).read_text(encoding="utf-8")
    assert text.count(source.quote) == 1, f"{label}: quote is not unique in {source.file}"
    assert _parse_exponents(source) == claim, f"{label}: source value differs from the recorded claim"


def test_paper_claim_evidence_covers_every_field_and_matches_source():
    assert ref.PAPER_CLAIM_EVIDENCE.keys() == ref.PAPER_CLAIM_RECORDS.keys()
    for name, claims in ref.PAPER_CLAIM_RECORDS.items():
        evidence = ref.PAPER_CLAIM_EVIDENCE[name]
        assert evidence.keys() == claims.keys(), f"{name}: evidence does not cover every field"
        for field, source in evidence.items():
            if source is not None:
                _check_source(ROOT, f"{name}/{field}", source, claims[field])


def test_paper_claim_evidence_detects_changed_source_value(tmp_path):
    original = ref.PAPER_CLAIM_EVIDENCE["COMPLETE_D_P_SCHEDULE"]["eps"]
    changed_quote = original.quote.replace(r"\sqrt{m_D/m_B}", r"\sqrt{m_B/m_D}")
    changed = (ROOT / original.file).read_text(encoding="utf-8").replace(original.quote, changed_quote)
    target = tmp_path / original.file
    target.parent.mkdir(parents=True)
    target.write_text(changed, encoding="utf-8")
    claim = ref.PAPER_CLAIM_RECORDS["COMPLETE_D_P_SCHEDULE"]["eps"]
    with pytest.raises(AssertionError, match="source value differs"):
        _check_source(tmp_path, "eps", original._replace(quote=changed_quote), claim)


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
