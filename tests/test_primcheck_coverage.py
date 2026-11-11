"""Source-only audit of executable definitions reachable from primcheck arms."""

from pathlib import Path
import re
import tomllib


FORMAL = Path(__file__).resolve().parents[1] / "formal"
IDENT = r"[^\W\d][\w']*(?:\.[^\W\d][\w']*)*"
NAME = re.compile(IDENT)
DECL = re.compile(rf"(def|abbrev|theorem|lemma|class|structure|instance)\b\s*({IDENT})?")


def _code(source):
    """Erase nested comments and replace strings with empty literals."""
    out, pos, depth = [], 0, 0
    while pos < len(source):
        pair = source[pos:pos + 2]
        if pair == "/-":
            depth += 1
            out.append("  ")
            pos += 2
        elif depth and pair == "-/":
            depth -= 1
            out.append("  ")
            pos += 2
        elif depth:
            out.append("\n" if source[pos] == "\n" else " ")
            pos += 1
        elif pair == "--":
            end = source.find("\n", pos)
            pos = len(source) if end < 0 else end
        elif source[pos] == '"':
            end = pos + 1
            while end < len(source) and source[end] != '"':
                end += 2 if source[end] == "\\" else 1
            assert end < len(source), "unterminated Lean string"
            out.append('""')
            pos = end + 1
        else:
            out.append(source[pos])
            pos += 1
    assert depth == 0, "unterminated Lean comment"
    return "".join(out)


def _blocks(source):
    blocks = []
    for line in _code(source).splitlines():
        if not line.strip():
            continue
        declaration = re.match(r"(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
                               r"(?:def|abbrev|theorem|lemma|class|structure|instance|opaque|axiom|inductive)\b", line.lstrip())
        if not line[0].isspace() or declaration:
            blocks.append(line.lstrip())
        else:
            assert blocks, f"indented top-level command: {line}"
            blocks[-1] += "\n" + line
    return blocks


def _split(source, separator):
    """Split at the first separator outside binder groups."""
    separators = (separator,) if isinstance(separator, str) else separator
    stack = []
    for pos, char in enumerate(source):
        for sep in separators:
            if not stack and source.startswith(sep, pos):
                tail = source[pos:] if sep == "\n  |" else source[pos + len(sep):]
                return source[:pos], tail
        if char in "([{":
            stack.append({"(": ")", "[": "]", "{": "}"}[char])
        elif char in ")]}":
            assert stack and stack.pop() == char, f"unbalanced Lean header: {source}"
    assert not stack, f"unbalanced Lean header: {source}"
    raise AssertionError(f"missing {separator!r} in Lean declaration: {source}")


def _definition(block):
    match = DECL.match(block)
    assert match, f"unsupported Lean declaration: {block}"
    kind, name = match.groups()
    rest = block[match.end():]
    if kind in {"def", "abbrev", "theorem", "lemma"}:
        assert name, block
        # Recursive equations have no :=; binder assignments do not end the header.
        header, body = _split(rest, (":=", "\n  |"))
        binders, result = _split(header, ":")
        assert result.strip() and body.strip(), block
        return kind, name, binders, result, body
    if kind == "instance":
        # The executable files use anonymous scalar instances, by fields or constructor.
        assert name is None and rest.lstrip().startswith(":"), block
        header, body = rest.split("where", 1) if "where" in rest else _split(rest, ":=")
        instance = re.fullmatch(rf"\s*:\s*({IDENT})\s+Float\s*", header)
        assert instance, f"unsupported scalar instance: {block}"
        return kind, instance[1], "", "", body
    assert name and "where" in rest, block
    fields = rest.split("where", 1)[1]
    assert ":=" not in fields, f"unsupported executable field default: {block}"
    return kind, name, "", "", fields


def _declarations(path):
    declarations = []
    for block in _blocks(path.read_text(encoding="utf-8")):
        if re.fullmatch(r"(?:import|open|namespace|end|variable)\s+[^\n]+", block):
            continue
        declarations.append(_definition(block))
    assert declarations, f"no declarations parsed from {path}"
    return declarations


def _references(body, names):
    refs = set()
    for token in NAME.findall(body):
        token = re.sub(r"^(?:TensorEngine\.)?Ops\.", "", token)
        if token in names:
            refs.add(token)
        # Lean's receiver notation: x.get or (f ...).get.
        elif ("." in token and token[0].islower()) or re.search(rf"(?<![\w.])\.\s*{re.escape(token)}\b", body):
            methods = {name for name in names if "." in name and name.rsplit(".", 1)[1] == token.rsplit(".", 1)[-1]}
            assert len(methods) <= 1, f"ambiguous receiver notation: {token}: {methods}"
            refs |= methods
    return refs


def _reachable(graph, roots):
    seen, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(graph[name] - seen)
    return seen


def _binders(header):
    while header.strip():
        header = header.strip()
        assert header[0] in "([{", f"unsupported binders: {header}"
        opening = header[0]
        closing = {"(": ")", "[": "]", "{": "}"}[opening]
        group, header = _split(header[1:], closing)
        yield opening, group


def _composition_proofs(ops, covered):
    """Accept unconditional equalities to applications of covered ops and variables only."""
    proofs = {}
    paths = sorted((FORMAL / "TensorEngine/OpsReal").rglob("*.lean"))
    paths += sorted((FORMAL / "TensorEngine/Proofs").rglob("*.lean"))
    for path in paths:
        scope = []
        for block in _blocks(path.read_text(encoding="utf-8")):
            if match := re.fullmatch(r"namespace\s+(\S+)", block):
                scope.append(match[1])
            elif re.fullmatch(r"(?:noncomputable\s+)?section(?:\s+\S+)?", block):
                scope.append("")
            elif re.fullmatch(r"end(?:\s+\S+)?", block) and scope:
                scope.pop()
            block = re.sub(r"^(?:@\[[^\]]*\]\s*|private\s+|protected\s+)+", "", block)
            if not re.match(r"(?:theorem|lemma)\b", block):
                continue
            _, name, binders, statement, body = _definition(block)
            # Other theorem shapes cannot certify an op's complete implementation.
            lhs = re.match(rf"\s*((?:(?:TensorEngine\.)?Ops\.)?{IDENT})\s+", statement)
            if not lhs:
                continue
            if not lhs[1].startswith("TensorEngine.Ops.") and ".".join(filter(None, scope)) != "TensorEngine.Ops":
                continue
            op = re.sub(r"^(?:TensorEngine\.)?Ops\.", "", lhs[1])
            if op not in ops or op in covered:
                continue
            try:
                left, right = _split(statement, "=")
            except AssertionError:
                continue
            # Require the complete original signature at ℝ, with no extra hypotheses.
            expected = [(opening, group) for opening, group in _binders(ops[op][2]) if opening != "["]
            actual = list(_binders(binders))

            def canonical(groups):
                return [(opening, re.sub(r"\s+", "", re.sub(r"\bα\b", "ℝ", re.sub(r"\bNat\b", "ℕ", group))))
                        for opening, group in groups]

            if canonical(actual) != canonical(expected):
                continue
            args = left[lhs.end(1):].split()
            explicit = [arg for opening, group in expected if opening == "(" for arg in _split(group, ":")[0].split()]
            variables = {arg for _, group in expected for arg in _split(group, ":")[0].split()}
            if args != explicit:
                continue
            right = re.sub(r"\b(?:TensorEngine\.)?Ops\.", "", right)
            tokens = NAME.findall(right)
            refs = _references(right, ops)
            residual = NAME.sub("", right)
            if refs and refs <= covered and set(tokens) <= covered | variables and re.fullmatch(r"[\s()]*", residual):
                assert not {"sorry", "admit"} & set(NAME.findall(body)), f"unfinished proof: {path}:{name}"
                proofs[op] = f"{path.relative_to(FORMAL)}:{name}"
    return proofs


def test_every_executable_op_has_primcheck_coverage():
    paths = [FORMAL / "TensorEngine/Ops.lean", *sorted((FORMAL / "TensorEngine/Ops").rglob("*.lean"))]
    ops, instances = {}, {}
    for path in paths:
        for declaration in _declarations(path):
            kind, name, _, _, body = declaration
            if kind in {"def", "abbrev"}:
                assert name not in ops, f"duplicate op: {name}"
                ops[name] = declaration
            elif kind == "instance":
                assert name not in instances, f"duplicate Float instance: {name}"
                instances[name] = body
    graph = {name: _references(decl[4], ops) for name, decl in ops.items()}
    for name, declaration in ops.items():
        for cls, body in instances.items():
            if any(token.startswith(cls + ".") for token in NAME.findall(declaration[4])):
                graph[name] |= _references(body, ops)

    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = [exe for exe in config["lean_exe"] if exe["name"].startswith("primcheck")]
    assert exes, "no primcheck executables registered in lakefile.toml"
    covered = set()
    for exe in exes:
        path = FORMAL.joinpath(*exe["root"].split(".")).with_suffix(".lean")
        definitions = [decl for decl in _declarations(path) if decl[0] in {"def", "abbrev"}]
        local = {decl[1]: decl for decl in definitions}
        assert len(local) == len(definitions), f"duplicate declaration in {path}"
        assert "main" in local and "run" in local, f"unsupported primcheck entry point: {path}"
        assert re.search(r'^\s*\|\s*""\s*=>', local["run"][4], re.M), f"no dispatch arms: {path}"
        assert not local.keys() & ops.keys(), f"shadowed op in {path}"
        calls = {name: _references(decl[4], local) for name, decl in local.items()}
        for name in _reachable(calls, {"main"}):
            covered |= _reachable(graph, _references(local[name][4], ops))
    while additions := _composition_proofs(ops, covered):
        covered.update(additions)
    missing = sorted(ops.keys() - covered)
    assert not missing, "Executable ops without a primcheck path or checked composition proof:\n" + "\n".join(missing)


def test_parser_keeps_equation_arms_and_ignores_binder_assignments():
    declaration = _definition("def run [C (α := α)] : String → Nat\n  | \"\" => let x := 1; x")
    assert declaration[2] == " [C (α := α)] "
    assert declaration[3].strip() == "String → Nat"
    assert declaration[4].lstrip().startswith('| "" =>')


def test_coverage_ignores_comments_strings_headers_and_unused_helpers():
    declarations = [_definition(block) for block in _blocks(
        'def unused : Nat := missing\n'
        'def run : String → Nat\n  | "missing" => 0 /- /- missing -/ missing -/\n'
        'def main : IO Unit := mainWith run -- missing\n')]
    graph = {decl[1]: _references(decl[4], {item[1] for item in declarations}) for decl in declarations}
    reached = _reachable(graph, {"main"})
    assert reached == {"main", "run"}
    assert not any(_references(decl[4], {"missing"}) for decl in declarations if decl[1] in reached)
    assert _definition("def f (h : missing) : Nat := 0")[4].strip() == "0"


def test_unsupported_executable_declaration_fails(tmp_path):
    path = tmp_path / "Unsupported.lean"
    path.write_text("opaque hidden : Nat := 0\n", encoding="utf-8")
    try:
        _declarations(path)
    except AssertionError as error:
        assert "unsupported Lean declaration" in str(error)
    else:
        raise AssertionError("opaque declaration was silently skipped")


def test_composition_requires_full_signature_and_only_covered_ops(tmp_path, monkeypatch):
    monkeypatch.setattr(f"{__name__}.FORMAL", tmp_path)
    folder = tmp_path / "TensorEngine/OpsReal"
    folder.mkdir(parents=True)
    path = folder / "Composition.lean"
    signature = "{m n : Nat} (x : Fin m → Fin n → α)"
    ops = {name: _definition(f"def {name} {signature} : Fin m → Fin n → α := x")
           for name in ("outer", "inner")}
    header = signature.replace("Nat", "ℕ").replace("α", "ℝ")
    for binders, right, accepted in (
        (header, "inner (inner x)", True),
        (header + " (h : True)", "inner x", False),
        (header.replace("Fin m", "Fin n"), "inner x", False),
        (header, "outer x", False),
        (header, "unknown x", False),
    ):
        path.write_text(f"namespace TensorEngine.Ops\ntheorem composed {binders} : outer x = {right} := by rfl\n"
                        "end TensorEngine.Ops\n", encoding="utf-8")
        assert bool(_composition_proofs(ops, {"inner"})) == accepted
