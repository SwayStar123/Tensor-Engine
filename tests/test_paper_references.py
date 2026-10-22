import re
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import pytest

from tensor_engine import Mono
from tests import references as ref


_AXES = {
    "width": (r"m_N", "N", r"\fanin", r"\fanout", r"\rho_d", "d", r"d_\text{input}", r"d_\mathrm{head}"),
    "depth": (r"m_L", "L", r"\mathrm{depth}"),
    "batch": (r"m_B",),
    "tokens": (r"m_D",),
}
# Symbols known scale-free: the blue base values of CompleteP's Table 1 (its caption: additional tunable parameters).
_SYMBOLS = {symbol: axis for axis, group in _AXES.items() for symbol in group}
_SYMBOLS.update({rf"\{name}_\text{{base}}": None for name in ("sigma", "eta", "lambda", "epsilon")})
# Complete(d)P's macros (`docs/papers/complete_d_p.md`, [tab:7-13]); colour only.
_MACROS = {
    r"\mNmone": "m_N^{-1}", r"\mNmtwo": "m_N^{-2}", r"\mNN": "m_N", r"\mLalphamone": r"m_L^{\alpha-1}",
    r"\mLmalpha": r"m_L^{-\alpha}", r"\mBB": "m_B", r"\mDD": "m_D",
}
_MACRO = re.compile("(?:" + "|".join(re.escape(m) for m in sorted(_MACROS, key=len, reverse=True)) + ")(?![A-Za-z])")
# Notes beside a value that are not part of it: the SP value, the footnote marks, the colour names.
_ANNOTATION = re.compile(r"\s*\((?:SP: [^()]*|same as SP|footnote [^()]*|green|gray|blue|red)\)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_IGNORED = {"$", "*", "--", r"\,", r"\cdot", r"\times", r"\!"}


def _tokens(text, symbols):
    names = sorted(symbols, key=len, reverse=True)
    pattern = "|".join(re.escape(name) + (r"(?![A-Za-z])" if name[0] == "\\" else "") for name in names)
    return re.findall(pattern + r"|\\[A-Za-z]+|\\.|--|\d+(?:\.\d+)?|[A-Za-z]|\S", text)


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


def _exponent(tokens, symbols):
    """The signed sum of the numbers (`1/2`, `0.527`) and bound symbols (`\\alpha`) in a script."""
    total, sign = Fraction(0), 1
    while tokens:
        token = tokens.pop(0)
        if token in ("+", "-"):
            sign *= -1 if token == "-" else 1
            continue
        value = symbols.get(token) if token in symbols else (Fraction(token) if _NUMBER.fullmatch(token) else None)
        if not isinstance(value, Fraction):
            raise ValueError(f"{token!r} is not a number in an exponent")
        if tokens and tokens[0] == "/":
            tokens.pop(0)
            value /= Fraction(tokens.pop(0))
        total += sign * value
        sign = 1
    return total


def _scale(tokens, symbols):
    """The exponents of the product of the factors in `tokens`; a symbol that is not defined is an error."""
    tokens, total, sign = list(tokens), Mono(), 1
    while tokens:
        token = tokens.pop(0)
        if token in _IGNORED:
            continue
        if token == "/":
            sign = -1
            continue
        if token == r"\multirow":  # {rows}{width}{content}
            _group(tokens)
            _group(tokens)
            continue
        if token == r"\completepprevious":  # a gray note on the value
            _group(tokens)
            continue
        if token in (r"\frac", r"\nicefrac"):
            value = _scale(_group(tokens), symbols) - _scale(_group(tokens), symbols)
        elif token == r"\sqrt":
            value = _scale(_group(tokens), symbols) / 2
        elif token == "{":
            tokens.insert(0, token)
            value = _scale(_group(tokens), symbols)
        elif token in symbols and not isinstance(symbols[token], Fraction):
            value = Mono() if symbols[token] is None else Mono.of(**{symbols[token]: 1})
        elif _NUMBER.fullmatch(token):
            value = Mono()
        else:
            raise ValueError(f"undefined symbol {token!r}")
        while tokens and tokens[0] in ("_", "^"):
            script = tokens.pop(0)
            argument = _group(tokens)
            if script == "^":
                power = _exponent(argument, symbols)
                if value.powers:  # a power of a constant is a constant
                    value = value * power
        total += value * sign
        sign = 1
    return total


def _cell(row, index):
    """Column `index` of a markdown (`|`) or TeX (`&`) table row; a TeX comment is dropped."""
    row = re.sub(r"\s*%.*$", "", row.strip())
    row = re.sub(r"(?:\||\\\\)$", "", re.sub(r"^[|&]", "", row))
    return re.split(r"(?<!\\)[|&]", row)[index]


def _parse_exponents(source):
    """The exponents the source's value-bearing text states."""
    text = source.quote if source.cell is None else _cell(source.quote, source.cell)
    if source.term is not None:
        if text.count(source.term) != 1:
            raise ValueError(f"term {source.term!r} is not unique in {text!r}")
        text = source.term
    symbols = {**_SYMBOLS, **dict(source.bind)}
    text = _ANNOTATION.sub("", _MACRO.sub(lambda match: _MACROS[match.group()] + " ", text))
    exponents = _scale(_tokens(text, symbols), symbols)
    return exponents / 2 if source.variance else exponents


ROOT = Path(__file__).resolve().parents[1]


def _check_coverage(records, evidence, unsourced):
    """Every record field has a Source or a stated reason for none, and not both."""
    assert evidence.keys() <= records.keys() and unsourced.keys() <= records.keys()
    for name, claims in records.items():
        sourced, reasons = evidence.get(name, {}), unsourced.get(name, {})
        assert not sourced.keys() & reasons.keys(), f"{name}: fields both sourced and unsourced"
        assert sourced.keys() | reasons.keys() == claims.keys(), f"{name}: fields neither sourced nor unsourced"
        assert all(isinstance(source, ref.Source) for source in sourced.values()), f"{name}: sourced field without a Source"
        assert all(isinstance(reason, str) and reason for reason in reasons.values()), f"{name}: empty reason"


def _check_source(root, label, source, claim):
    text = (root / source.file).read_text(encoding="utf-8")
    assert text.count(source.quote) == 1, f"{label}: quote is not unique in {source.file}"
    assert _parse_exponents(source) == claim, f"{label}: source value differs from the recorded claim"


def test_every_record_field_is_sourced_or_explicitly_unsourced():
    _check_coverage(ref.PAPER_CLAIM_RECORDS, ref.PAPER_CLAIM_EVIDENCE, ref.UNSOURCED_PAPER_CLAIMS)


def test_sourced_fields_quote_their_papers_and_match_the_records():
    for name, sources in ref.PAPER_CLAIM_EVIDENCE.items():
        for field, source in sources.items():
            _check_source(ROOT, f"{name}/{field}", source, ref.PAPER_CLAIM_RECORDS[name][field])


def test_coverage_check_fails_when_sourced_fields_lose_their_evidence():
    evidence = {name: dict(sources) for name, sources in ref.PAPER_CLAIM_EVIDENCE.items()}
    field = next(iter(evidence["COMPLETE_D_P_SCHEDULE"]))
    evidence["COMPLETE_D_P_SCHEDULE"][field] = None
    with pytest.raises(AssertionError, match="without a Source"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence, ref.UNSOURCED_PAPER_CLAIMS)
    del evidence["COMPLETE_D_P_SCHEDULE"][field]
    with pytest.raises(AssertionError, match="neither sourced nor unsourced"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence, ref.UNSOURCED_PAPER_CLAIMS)
    with pytest.raises(AssertionError, match="neither sourced nor unsourced"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, ref.PAPER_CLAIM_EVIDENCE, {})


def test_source_check_detects_a_changed_source_value(tmp_path):
    original = ref.PAPER_CLAIM_EVIDENCE["COMPLETE_D_P_SCHEDULE"]["eps"]
    changed_quote = original.quote.replace(r"\frac{\mDD}{\mBB}", r"\frac{\mBB}{\mDD}")
    assert changed_quote != original.quote
    target = tmp_path / original.file
    target.parent.mkdir(parents=True)
    target.write_text(
        (ROOT / original.file).read_text(encoding="utf-8").replace(original.quote, changed_quote), encoding="utf-8")
    claim = ref.PAPER_CLAIM_RECORDS["COMPLETE_D_P_SCHEDULE"]["eps"]
    with pytest.raises(AssertionError, match="source value differs"):
        _check_source(tmp_path, "eps", original._replace(quote=changed_quote), claim)
    with pytest.raises(AssertionError, match="not unique"):
        _check_source(tmp_path, "eps", original, claim)


def test_parser_rejects_undefined_symbols_and_unbound_alpha():
    with pytest.raises(ValueError, match="undefined symbol"):
        _parse_exponents(ref.Source("f", r"$M^{-1}L^{-1}$"))
    with pytest.raises(ValueError, match="not a number"):
        _parse_exponents(ref.Source("f", r"$m_L^{\alpha-1}$"))
    assert _parse_exponents(ref.Source("f", r"$M^{-1}L^{-1}$", bind=(("M", "width"), ("L", None)))) == Mono.of(width=-1)


class ContentCitation(NamedTuple):
    audit_path: str
    target_path: str
    fragment: str  # the complete target sentence or row the audit's attribution relies on


_COMPLETE_D_P_NOTE = "docs/research/complete_d_p.md"
_COMPLETEP_NOTE = "docs/research/completep.md"
CONTENT_CITATIONS = (
    ContentCitation(
        "docs/papers/shallow_horizons.md", _COMPLETEP_NOTE,
        "Theory at fixed tokens; no batch/horizon parameterization. EMA-based WD tuning ignores schedule."),
    ContentCitation(
        "docs/papers/complete_d_p.md", _COMPLETE_D_P_NOTE, "| Hidden biases / norms (incl. QK-norm) | ×1 | ×m_L^{α−1} |"),
    ContentCitation(
        "docs/papers/complete_d_p.md", _COMPLETE_D_P_NOTE,
        "This is Euler–Maruyama for dΘ_t = −(1/(ησ))(g + λσΘ_t)dt + dW_t with step η² (θ_k ≈ Θ_{kη²})."),
    ContentCitation(
        "docs/papers/complete_d_p.md", _COMPLETE_D_P_NOTE, "From Malladi et al.: 1−β ∝ κ, and ε ∝ σ ∝ κ^{-1/2}."),
    ContentCitation("docs/papers/complete_d_p.md", _COMPLETE_D_P_NOTE, "init variance × c², LR × c, ε × c."),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE, "arXiv:2505.01618 (pinned v4; `docs/papers/completep.md:208`)"),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE,
        "In pinned v4, Table 1 and Eq. 40 both give ε_emb, ε_unemb ∝ N^{-1}; earlier versions differed"),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE,
        "the appendix and table agree on λ = Θ_{N,L}(N), with no depth correction"),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE,
        "Alternative: reparameterize read-in/readout so one global ε ∝ L^{-α}N^{-1} suffices"),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE,
        "Attention logits use QKᵀ/d_head (1/d, not 1/√d) for all parameterizations (μP convention for correlated Q,K)."),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE,
        "The paper writes −ηλW but does not name a coupled/decoupled implementation"),
    ContentCitation(
        "docs/papers/completep.md", _COMPLETEP_NOTE, "d_head = 64 is stated, but how width is scaled is not"),
)


def test_paper_audit_content_citations_name_unique_target_content():
    for citation in CONTENT_CITATIONS:
        paper = (ROOT / citation.audit_path).read_text(encoding="utf-8")
        target = (ROOT / citation.target_path).read_text(encoding="utf-8")
        quoted = f'`{citation.target_path}`, content "{citation.fragment}"'
        assert quoted in paper, f"missing content citation in {citation.audit_path}: {citation.fragment}"
        assert target.count(citation.fragment) == 1, (
            f"target fragment is not unique in {citation.target_path}: {citation.fragment}")
