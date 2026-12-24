import re
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import pytest

from tensor_engine import Mono
from tests import references as ref


_AXES = {
    "width": (r"m_N", "N", r"\fanin", r"\fanout", r"\rho_d", "d", r"d_\text{input}", r"d_{\mathrm{head}}"),
    "depth": (r"m_L", "L", r"\textrm{depth}"),
    "batch": (r"m_B",),
    "tokens": (r"m_D",),
}
# Symbols known scale-free: the blue base values of CompleteP's Table 1 (its caption: additional tunable parameters).
_SYMBOLS = {symbol: axis for axis, group in _AXES.items() for symbol in group}
_SYMBOLS.update({rf"\{name}_{{\text{{base}}}}": None for name in ("sigma", "eta", "lambda", "epsilon")})
# Rewritten before parsing: Complete(d)P's macros (`docs/papers/complete_d_p.md`, [tab:7-13], colour only) and prose
# stating a reciprocal or a constant.
_MACROS = {
    r"\mNmone": "m_N^{-1}", r"\mNmtwo": "m_N^{-2}", r"\mNN": "m_N", r"\mLalphamone": r"m_L^{\alpha-1}",
    r"\mLmalpha": r"m_L^{-\alpha}", r"\mBB": "m_B", r"\mDD": "m_D", "inversely proportional to": "/",
    "order one": "1", "sqrt": r"\sqrt",
}
# A word macro starts a word of its own (`sqrt` is not the tail of `\sqrt`).
_MACRO = re.compile("(?:" + "|".join((r"(?<![A-Za-z\\])" if m[0].isalpha() else "") + re.escape(m)
                                     for m in sorted(_MACROS, key=len, reverse=True)) + ")(?![A-Za-z])")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Layout and colour commands: the tokens that style the next group, and those that take arguments of their own.
_STYLE = {"$", "*", "--", r"\,", r"\cdot", r"\times", r"\!", r"\begingroup", r"\endgroup", r"\hl", r"\ll", r"\textbf",
          r"\right", r"\displaystyle"}
_DISCARDED_GROUPS = {
    r"\multirow": 2, r"\multicolumn": 2, r"\color": 1, r"\textcolor": 1, r"\textsuperscript": 1, r"\phantom": 1,
    r"\rule": 2, r"\completepprevious": 1,
}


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


def _script(tokens):
    """Remove and return a script's argument: a `{...}` group, Markdown's `(...)` (`B^(1/2)`), a sign and the number
    after it (`n^-1/2`, `B^+0.50`; a `/` belongs to it only before a number), or the single next token."""
    if tokens[0] == "(":
        tokens.pop(0)
        return _parenthesised(tokens)
    if tokens[0] in ("+", "-"):
        argument = tokens[:2]
        del tokens[:2]
        if tokens[:1] == ["/"] and len(tokens) > 1 and _NUMBER.fullmatch(tokens[1]):
            argument += tokens[:2]
            del tokens[:2]
        return argument
    return _group(tokens)


def _parenthesised(tokens):
    """Remove and return the entries of the `\\left(...\\right)` group whose opener was just consumed."""
    group, depth = [], 1
    while depth:
        if not tokens:
            raise ValueError("unbalanced parentheses")
        token = tokens.pop(0)
        depth += (token == "(") - (token == ")")
        group.append(token)
    return group[:-1]


def _arguments(tokens):
    """Remove the next `(a, b, ...)` or `\\left\\{a, b, ...\\right\\}` argument list and return its entries."""
    while tokens[0] == r"\left":
        tokens.pop(0)
    closer = {"(": ")", r"\{": r"\}"}[tokens.pop(0)]
    entries, depth = [[]], 0
    while True:
        token = tokens.pop(0)
        if token == r"\right":
            continue
        if depth == 0 and token == closer:
            return entries
        depth += (token in ("(", "{", r"\{")) - (token in (")", "}", r"\}"))
        if depth == 0 and token == ",":
            entries.append([])
        else:
            entries[-1].append(token)


def _extreme(scales, largest):
    """The largest (or smallest) of `scales` on every axis at once; scales not ordered that way are an error."""
    sign = 1 if largest else -1
    for candidate in scales:
        if all(sign * p >= 0 for other in scales for _, p in (candidate - other).powers):
            return candidate
    raise ValueError(f"the scales {scales} have no {'largest' if largest else 'smallest'}")


def _exponent(tokens, symbols):
    """The signed sum of the numbers (`1/2`, `0.527`), bound symbols (`\\alpha`) and parenthesised sums in a script; a
    number directly before a parenthesis multiplies it (`2(a+b)`)."""
    total, sign, expect_value = Fraction(0), 1, True
    while tokens:
        token = tokens.pop(0)
        if token == r"\,":
            continue
        if token in ("+", "-"):
            sign *= -1 if token == "-" else 1
            expect_value = True
            continue
        if not expect_value:
            raise ValueError(f"{token!r} follows a value without an operator in an exponent")
        if token == "(":
            value = _exponent(_parenthesised(tokens), symbols)
        else:
            value = symbols.get(token) if token in symbols else (Fraction(token) if _NUMBER.fullmatch(token) else None)
            if not isinstance(value, Fraction):
                raise ValueError(f"{token!r} is not a number in an exponent")
            if _NUMBER.fullmatch(token) and tokens[:1] == ["("]:
                tokens.pop(0)
                value *= _exponent(_parenthesised(tokens), symbols)
        if tokens and tokens[0] == "/":
            tokens.pop(0)
            value /= Fraction(tokens.pop(0))
        total += sign * value
        sign, expect_value = 1, False
    if expect_value:
        raise ValueError("an exponent ends without a value")
    return total


def _is_base(tokens):
    """Whether the group after an opening `(` is raised to a power: a bare group is a factor only as a base."""
    depth = 1
    for position, token in enumerate(tokens):
        depth += (token == "(") - (token == ")")
        if depth == 0:
            return tokens[position + 1:position + 2] == ["^"]
    return False


def _scale(tokens, symbols):
    """The exponents of the product of the factors in `tokens`; a symbol that is not defined is an error."""
    tokens, total, sign = list(tokens), Mono(), 1
    while tokens:
        token = tokens.pop(0)
        if token in _STYLE:
            continue
        if token in _DISCARDED_GROUPS:
            for _ in range(_DISCARDED_GROUPS[token]):
                _group(tokens)
            continue
        if token == "/":
            sign = -1
            continue
        if token in (r"\frac", r"\nicefrac", r"\tfrac", r"\dfrac"):
            value = _scale(_group(tokens), symbols) - _scale(_group(tokens), symbols)
        elif token == r"\sqrt":
            value = _scale(_group(tokens), symbols) / 2
        elif token in (r"\min", r"\max"):
            value = _extreme([_scale(entry, symbols) for entry in _arguments(tokens)], token == r"\max")
        elif token == "{":
            tokens.insert(0, token)
            value = _scale(_group(tokens), symbols)
        elif token == r"\left" and tokens[:1] == ["("]:
            tokens.pop(0)
            value = _scale(_parenthesised(tokens), symbols)
        elif token == "(" and (_is_base(tokens) or sign == -1):   # a base, or a denominator `1/(a b)`
            value = _scale(_parenthesised(tokens), symbols)
        elif token in symbols and isinstance(symbols[token], Mono):
            value = symbols[token]
        elif token in symbols and not isinstance(symbols[token], Fraction):
            value = Mono() if symbols[token] is None else Mono.of(**{symbols[token]: 1})
        elif _NUMBER.fullmatch(token):
            value = Mono()
        else:
            raise ValueError(f"undefined symbol {token!r}")
        while tokens and tokens[0] in ("_", "^"):
            script = tokens.pop(0)
            argument = _script(tokens)
            if script == "_":
                raise ValueError(f"subscripted symbol {token!r}_{''.join(argument)!r} is not bound")
            if script == "^" and argument not in ([r"\top"], [r"\trsp"]):  # a transpose is not a power
                power = _exponent(argument, symbols)
                if value.powers:  # a power of a constant is a constant
                    value = value * power
        total += value * sign
        sign = 1
    return total


def _excerpt(root, source):
    """The TeX lines `source.lines` anchors in its docs file, comments dropped and joined by spaces."""
    prefix, _, span = source.lines.partition(":")
    first, _, last = span.partition("-")
    first, last = int(first), int(last or first)
    rows = {}
    for line in (root / source.file).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(rf"(.*) % \[{re.escape(prefix)}:(\d+)\]", line)
        if match:
            number = int(match.group(2))
            assert number not in rows, f"{source.file}: anchor {prefix}:{number} is not unique"
            rows[number] = match.group(1)
    numbers = range(first, last + 1)
    assert set(numbers) <= rows.keys(), f"{source.file}: no excerpt lines {source.lines}"
    return " ".join(rows[number] for number in numbers)


def _cell(text, index):
    """Column `index` of a TeX table row (`&`-separated, a trailing `\\\\` dropped)."""
    text = re.sub(r"\\\\(?:\[[^\]]*\])?\s*$", "", re.sub(r"^\s*&", "", text))
    return re.split(r"(?<!\\)&", text)[index]


def _occurrences(text, term):
    """How often `term` occurs in `text` as a whole token (so `a=0` matches neither `a=0.5`, `a=0/2` nor `ba=0`)."""
    start = r"(?<![A-Za-z\\])" if term[0].isalpha() else ""
    return len(re.findall(start + re.escape(term) + r"(?![\d/]|\.\d)", text))


def _number(root, number):
    """The value a `Number` anchors: the right-hand side of its unique `lhs=rhs` term, or the last field of a printed
    `name value` row."""
    if _occurrences(_excerpt(root, number), number.term) != 1:
        raise ValueError(f"term {number.term!r} is not unique in {number.lines}")
    return Fraction(re.split(r"=|\s+", number.term.strip(" $"))[-1])


def _parse_exponents(source, root):
    """The exponents the source's value-bearing excerpt states."""
    text = _excerpt(root, source)
    if source.cell is not None:
        text = _cell(text, source.cell)
    if source.term is not None:
        if _occurrences(text, source.term) != 1:
            raise ValueError(f"term {source.term!r} is not unique in {text!r}")
        text = re.split("[=~∝]", source.term)[-1]  # a term `lhs=rhs` (or `~`, `∝`) states the value rhs
    symbols = {**_SYMBOLS, **{symbol: _number(root, value) if isinstance(value, ref.Number) else value
                              for symbol, value in source.bind}}
    exponents = _scale(_tokens(_MACRO.sub(lambda match: _MACROS[match.group()] + " ", text), symbols), symbols)
    return exponents / 2 if source.variance else exponents


ROOT = Path(__file__).resolve().parents[1]
# What a Quote must say per category; "same": a value set equal to its reference's (another optimizer's, other runs',
# the base size's). Besides "same", only AutoP's two phrasings of it: "keeps ... fixed" and "logits unchanged".
_CATEGORY_WORDS = {"aligned": r"\bcorrelat", "independent": r"\bindependent",
                   "same": r"\bsame\b|\bkeeps\b(?:(?!\bnot\b|\bnever\b)[^.;])*\bfixed\b|\blogits unchanged\b"}
# A negation within the three words before the category word reverses the claim ("not the same", "never correlated").
_NEGATED = re.compile(r"(?:\b(?:not|no|never|neither|nor)\b|n't)\W+(?:\w+\W+){0,2}$", re.IGNORECASE)


def _says(category, text):
    """`text` names the category with some occurrence of its word that is not negated."""
    return any(not _NEGATED.search(text[:match.start()]) for match in re.finditer(_CATEGORY_WORDS[category], text))


def _check_coverage(records, evidence):
    """Every record field has a Source or a Quote, and nothing else does."""
    assert evidence.keys() == records.keys(), "records and evidence name different records"
    for name, claims in records.items():
        assert evidence[name].keys() == claims.keys(), f"{name}: fields without evidence or evidence without a field"
        for field, item in evidence[name].items():
            quote = isinstance(item, ref.Quote) and isinstance(claims[field], str)
            assert isinstance(item, ref.Source) or quote, f"{name}/{field}: neither a Source nor a Quote of a category"


def _check_source(root, label, source, claim):
    if isinstance(source, ref.Quote):
        assert source.text in _excerpt(root, source), f"{label}: quoted text is not in its excerpt"
        assert _says(claim, source.text), f"{label}: quoted text does not say {claim!r}"
        return
    assert _parse_exponents(source, root) == claim, f"{label}: source value differs from the recorded claim"


def test_every_record_field_has_evidence():
    _check_coverage(ref.PAPER_CLAIM_RECORDS, ref.PAPER_CLAIM_EVIDENCE)


def test_evidence_matches_its_tex_excerpts():
    for name, sources in ref.PAPER_CLAIM_EVIDENCE.items():
        for field, source in sources.items():
            _check_source(ROOT, f"{name}/{field}", source, ref.PAPER_CLAIM_RECORDS[name][field])


def test_quote_must_name_the_recorded_category():
    quote = ref.PAPER_CLAIM_EVIDENCE["DEPTH_COHERENCE_CLAIMS"][("DEPTH_MUP", "prop")]
    _check_source(ROOT, "prop", quote, "independent")
    with pytest.raises(AssertionError, match="does not say"):
        _check_source(ROOT, "prop", quote, "aligned")


@pytest.mark.parametrize("category, plain, negated", [
    ("aligned", "the updates are correlated with the inputs", "the updates are not correlated with the inputs"),
    ("independent", "the weights are independent of the inputs", "the weights are never independent of the inputs"),
    ("same", "the same learning rate", "not the same learning rate"),
    ("same", "it keeps every rate fixed", "it never keeps every rate fixed"),
    ("same", "with the attention logits unchanged", "not with the logits unchanged"),
])
def test_category_check_rejects_a_negated_quote(tmp_path, category, plain, negated):
    (tmp_path / "f.md").write_text(f"{plain}. {negated}. % [t:1]\n", encoding="utf-8")
    assert _says(category, plain)
    assert not _says(category, negated)
    _check_source(tmp_path, "q", ref.Quote("f.md", "t:1", plain), category)
    with pytest.raises(AssertionError, match="does not say"):
        _check_source(tmp_path, "q", ref.Quote("f.md", "t:1", negated), category)


@pytest.mark.parametrize("text", ["at a fixed width", "the loss is unchanged", "it keeps the rate, not fixed"])
def test_category_check_rejects_a_word_that_states_no_sameness(text):
    assert not _says("same", text)


def test_coverage_check_fails_when_a_field_loses_its_evidence():
    evidence = {name: dict(sources) for name, sources in ref.PAPER_CLAIM_EVIDENCE.items()}
    removed = evidence["COMPLETE_D_P_SCHEDULE"].pop("eps")
    with pytest.raises(AssertionError, match="fields without evidence"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence)
    evidence["COMPLETE_D_P_SCHEDULE"]["eps"] = None
    with pytest.raises(AssertionError, match="neither a Source nor a Quote"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence)
    evidence["COMPLETE_D_P_SCHEDULE"]["eps"] = ref.Quote(removed.file, removed.lines, "eps")
    with pytest.raises(AssertionError, match="neither a Source nor a Quote"):
        _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence)
    evidence["COMPLETE_D_P_SCHEDULE"]["eps"] = removed
    _check_coverage(ref.PAPER_CLAIM_RECORDS, evidence)


def _with_changed_excerpt(tmp_path, source, old, new):
    target = tmp_path / source.file
    target.parent.mkdir(parents=True, exist_ok=True)
    text = (ROOT / source.file).read_text(encoding="utf-8")
    assert text.count(old) == 1
    target.write_text(text.replace(old, new), encoding="utf-8")


def test_source_check_detects_a_changed_excerpt_and_a_missing_anchor(tmp_path):
    source = ref.PAPER_CLAIM_EVIDENCE["COMPLETE_D_P_SCHEDULE"]["eps"]
    claim = ref.PAPER_CLAIM_RECORDS["COMPLETE_D_P_SCHEDULE"]["eps"]
    _with_changed_excerpt(tmp_path, source, r"\sqrt{\frac{\mDD}{\mBB}}$} \\ % [tab:47]", r"\sqrt{\frac{\mBB}{\mDD}}$} \\ % [tab:47]")
    with pytest.raises(AssertionError, match="source value differs"):
        _check_source(tmp_path, "eps", source, claim)
    with pytest.raises(AssertionError, match="no excerpt lines"):
        _check_source(tmp_path, "eps", source._replace(lines="tab:99"), claim)

    def span(source):
        first, _, last = source.lines.partition(":")[2].partition("-")
        return int(first), int(last or first)

    multiline = next(s for fields in ref.PAPER_CLAIM_EVIDENCE.values() for s in fields.values()
                     if span(s)[1] - span(s)[0] >= 2)
    interior = f"% [{multiline.lines.partition(':')[0]}:{span(multiline)[0] + 1}]"
    _with_changed_excerpt(tmp_path, multiline, interior, "")
    with pytest.raises(AssertionError, match="no excerpt lines"):
        _excerpt(tmp_path, multiline)


def test_parser_rejects_undefined_symbols_and_unbound_alpha(tmp_path):
    def parse(text, **kwargs):
        (tmp_path / "f.md").write_text(f"{text} % [t:1]\n", encoding="utf-8")
        return _parse_exponents(ref.Source("f.md", "t:1", **kwargs), tmp_path)

    with pytest.raises(ValueError, match="undefined symbol"):
        parse("$M^{-1}L^{-1}$")
    with pytest.raises(ValueError, match="not a number"):
        parse(r"$m_L^{\alpha-1}$")
    assert parse("$M^{-1}L^{-1}$", bind=(("M", "width"), ("L", None))) == Mono.of(width=-1)


def test_parser_reads_extremes_monomial_symbols_and_equations(tmp_path):
    def parse(text, **kwargs):
        (tmp_path / "f.md").write_text(f"{text} % [t:1]\n", encoding="utf-8")
        return _parse_exponents(ref.Source("f.md", "t:1", **kwargs), tmp_path)

    width, depth = (("A", "width"),), (("B", "depth"),)
    assert parse(r"$\max(1,\sqrt{A})$", bind=width) == Mono.of(width="1/2")
    assert parse(r"\min \left\{ 1, A \right\}", bind=width) == Mono()
    with pytest.raises(ValueError, match="have no largest"):
        parse(r"$\max(A,B)$", bind=width + depth)
    assert parse(r"T^{-0.5}", bind=(("T", Mono.of(tokens=1, parameters=-1)),)) == Mono.of(tokens="-1/2", parameters="1/2")
    assert parse(r"$x_{a}=1/\sqrt{A}$", term=r"x_{a}=1/\sqrt{A}", bind=width) == Mono.of(width="-1/2")
    assert parse(r"$A^\top$", bind=width) == Mono.of(width=1)  # a transpose, not a power
    assert parse(r"\cdot \left(\frac{B}{A}\right)^{2/3}", bind=width + (("B", None),)) == Mono.of(width="-2/3")
    assert parse(r"inversely proportional to $\sqrt{A}$", bind=width) == Mono.of(width="-1/2")
    symbols = width + (("B", None), (r"\sigma", None))
    for bare in (r"\sigma(B)", r"(A)"):  # only a balanced \left( ... \right) group is a factor
        with pytest.raises(ValueError, match="undefined symbol"):
            parse(bare, bind=symbols)
    with pytest.raises(ValueError, match="unbalanced"):
        parse(r"\left(A", bind=symbols)
    with pytest.raises(ValueError, match="not a number"):
        parse(r"$2^{A}$", bind=width)
    half = width + (("a", ref.Number("f.md", "t:1", "a=1/2")),)
    assert parse(r"$A^{a}$ and $a=1/2$", term="A^{a}", bind=half) == Mono.of(width="1/2")
    with pytest.raises(ValueError, match="not unique"):  # a truncated number does not match
        parse(r"$A^{a}$ and $a=1/25$", term="A^{a}", bind=half)
    with pytest.raises(ValueError, match="not unique"):
        parse(r"$A^{a}$ and $a=1/2$", term="A^{a}", bind=width + (("a", ref.Number("f.md", "t:1", "a=1")),))
    with pytest.raises(ValueError, match="ends without a value"):
        parse(r"$A^{1/2+}$", bind=width)
    with pytest.raises(ValueError, match="without an operator"):
        parse(r"$A^{2a}$", bind=width + (("a", Fraction(1, 2)),))
    with pytest.raises(ValueError, match="subscripted symbol"):
        parse(r"$d_{ff}^{-1}$")


def test_parser_reads_markdown_powers_relations_and_printed_rows(tmp_path):
    """AutoP's Markdown: unbraced signed and parenthesised powers, `~` / `∝` relations, a `1/(a b)` denominator, prose
    "order one", and a `Number` read off a printed `name value` row."""
    def parse(text, **kwargs):
        (tmp_path / "f.md").write_text(f"{text} % [t:1]\n  hp:lr/W1   -1 % [t:2]\n", encoding="utf-8")
        return _parse_exponents(ref.Source("f.md", "t:1", **kwargs), tmp_path)

    width = (("n", "width"),)
    assert parse("B^+0.50", bind=(("B", "batch"),)) == Mono.of(batch="1/2")
    assert parse("n^-1/2", bind=width) == parse("n^(-1/2)", bind=width) == Mono.of(width="-1/2")
    assert parse("lr ~ n^-1 and n^2", term="lr ~ n^-1", bind=(("lr", None),) + width) == Mono.of(width=-1)
    assert parse("lr ∝ n", term="lr ∝ n", bind=(("lr", None),) + width) == Mono.of(width=1)
    assert parse("1/(lr n)", bind=(("lr", None),) + width) == Mono.of(width=-1)
    assert parse("order one") == Mono()
    assert parse("sqrt n", bind=width) == parse(r"$\sqrt{n}$", bind=width) == Mono.of(width="1/2")
    abl = width + (("a", "batch"), ("b", "depth"))
    assert parse("n^-1/2", bind=width) != parse("n^-1/(a b)", bind=abl) == Mono.of(width=-1, batch=-1, depth=-1)
    assert parse("n^s", bind=width + (("s", ref.Number("f.md", "t:2", "hp:lr/W1   -1")),)) == Mono.of(width=-1)
    with pytest.raises(ValueError, match="undefined symbol"):
        parse("(n)", bind=width)                     # a bare group is still no factor
    with pytest.raises(ValueError, match="not unique"):
        parse("n^s", bind=width + (("s", ref.Number("f.md", "t:2", "hp:lr/W1   -2")),))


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
    ContentCitation("docs/papers/complete_d_p.md", _COMPLETE_D_P_NOTE, "init variance × c², LR × c, ε / c."),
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
