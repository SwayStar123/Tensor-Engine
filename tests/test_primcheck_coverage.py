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
                               r"(?:def|abbrev|theorem|lemma|class|structure|instance|opaque|axiom|inductive|"
                               r"namespace|section|end|open|variable|include)\b", line.lstrip())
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


def _scoped_blocks(source):
    # Each frame records its namespace, unrestricted Ops opening, and ambient binders.
    scope = [["", False, set()]]
    for block in _blocks(source):
        if match := re.fullmatch(r"namespace\s+(\S+)", block):
            scope.append([match[1], False, set()])
        elif re.fullmatch(r"(?:noncomputable\s+)?section(?:\s+\S+)?", block):
            scope.append(["", False, set()])
        elif re.fullmatch(r"end(?:\s+\S+)?", block):
            assert len(scope) > 1, f"unmatched end: {block}"
            scope.pop()
        elif re.match(r"(?:variable|include)\b", block):
            scope[-1][2].update(NAME.findall(block))
        elif re.fullmatch(rf"open\s+{IDENT}(?:\s+{IDENT})*", block):
            namespace = ".".join(frame[0] for frame in scope if frame[0])
            scope[-1][1] |= "TensorEngine.Ops" in block.split()[1:] or (
                namespace == "TensorEngine" and "Ops" in block.split()[1:])
        else:
            namespace = ".".join(frame[0] for frame in scope if frame[0])
            yield block, namespace == "TensorEngine.Ops" or any(frame[1] for frame in scope), set().union(
                *(frame[2] for frame in scope))


def _declarations(path):
    declarations = []
    for block, opened, ambient in _scoped_blocks(path.read_text(encoding="utf-8")):
        if re.fullmatch(r"import\s+[^\n]+", block):
            continue
        declarations.append((_definition(block), opened, ambient))
    assert declarations, f"no declarations parsed from {path}"
    return declarations


def _local_names(body):
    """Conservatively collect lexical binders; a conflict requires qualification in that arm."""
    names = set()
    for match in re.finditer(r"(?:\b(letI?|haveI?|obtain|fun|for|catch)|(λ))\s+", body):
        kind = match[1] or match[2]
        separators = ("=>", "↦") if kind in {"fun", "λ", "catch"} else " in " if kind == "for" else (":=", "←")
        header, _ = _split(body[match.end():], separators)
        names.update(NAME.findall(header))
    for pattern in (r"(?<!\|)\|(?!\|)\s*([^|\n]*?)=>", r"\bif\s+(\w+)\s*:"):
        for match in re.finditer(pattern, body):
            names.update(NAME.findall(match[1]))
    return names


def _references(body, names, binders="", *, ops=False, opened=True, ambient=()):
    """Resolve explicit Ops names and unshadowed names in the supported lexical scopes."""
    parameters = set(ambient)
    for _, group in _binders(binders):
        if match := re.match(rf"\s*((?:{IDENT}\s+)*{IDENT})\s*:(?!=)", group):
            parameters.update(NAME.findall(match[1]))
    # Sibling equation/match arms have independent bindings. Inside an arm, overapproximate
    # nested scopes rather than risk crediting a local; explicit Ops names remain available.
    indents = [len(match[1]) for match in re.finditer(r"(?m)^( *)\|", body)]
    regions = re.split(rf"(?m)(?=^ {{{min(indents)}}}\|)", body) if indents else [body]
    inherited = parameters | _local_names(regions[0])
    refs = set()
    for region in regions:
        shadowed = inherited | _local_names(region)
        for token in NAME.findall(region):
            qualified = re.match(r"^(?:TensorEngine\.)?Ops\.(.+)$", token) if ops else None
            if qualified:
                if qualified[1] in names:
                    refs.add(qualified[1])
            elif opened and token.split(".")[0] not in shadowed:
                if token in names:
                    refs.add(token)
            # Lean's receiver notation: x.get or (f ...).get, with one known method.
            if opened and not qualified and (("." in token and token[0].islower()) or re.search(
                    rf"(?<![\w.])\.\s*{re.escape(token)}\b", region)):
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
        for block, opened, contextual in _scoped_blocks(path.read_text(encoding="utf-8")):
            block = re.sub(r"^(?:@\[[^\]]*\]\s*|private\s+|protected\s+)+", "", block)
            if contextual or not re.match(r"(?:theorem|lemma)\b", block):
                continue
            _, name, binders, statement, body = _definition(block)
            # Other theorem shapes cannot certify an op's complete implementation.
            lhs = re.match(rf"\s*((?:(?:TensorEngine\.)?Ops\.)?{IDENT})\s+", statement)
            if not lhs:
                continue
            if not re.match(r"^(?:TensorEngine\.)?Ops\.", lhs[1]) and not opened:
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
            refs = _references(right, ops, binders, ops=True, opened=opened)
            right = re.sub(r"\b(?:TensorEngine\.)?Ops\.", "", right)
            tokens = NAME.findall(right)
            residual = NAME.sub("", right)
            if refs and refs <= covered and set(tokens) <= covered | variables and re.fullmatch(r"[\s()]*", residual):
                assert not {"sorry", "admit"} & set(NAME.findall(body)), f"unfinished proof: {path}:{name}"
                proofs[op] = f"{path.relative_to(FORMAL)}:{name}"
    return proofs


def test_every_executable_op_has_primcheck_coverage():
    paths = [FORMAL / "TensorEngine/Ops.lean", *sorted((FORMAL / "TensorEngine/Ops").rglob("*.lean"))]
    ops, instances, contexts = {}, {}, {}
    for path in paths:
        for declaration, opened, ambient in _declarations(path):
            kind, name, _, _, body = declaration
            if kind in {"def", "abbrev"}:
                assert name not in ops, f"duplicate op: {name}"
                ops[name] = declaration
                contexts[name] = (opened, ambient)
            elif kind == "instance":
                assert name not in instances, f"duplicate Float instance: {name}"
                instances[name] = (body, opened, ambient)
    graph = {name: _references(decl[4], ops, decl[2], ops=True, opened=contexts[name][0], ambient=contexts[name][1])
             for name, decl in ops.items()}
    for name, declaration in ops.items():
        for cls, (body, opened, ambient) in instances.items():
            if any(token.startswith(cls + ".") for token in NAME.findall(declaration[4])):
                graph[name] |= _references(body, ops, ops=True, opened=opened, ambient=ambient)

    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = [exe for exe in config["lean_exe"] if exe["name"].startswith("primcheck")]
    assert exes, "no primcheck executables registered in lakefile.toml"
    covered = set()
    for exe in exes:
        path = FORMAL.joinpath(*exe["root"].split(".")).with_suffix(".lean")
        definitions = [(decl, opened, ambient) for decl, opened, ambient in _declarations(path)
                       if decl[0] in {"def", "abbrev"}]
        local = {decl[1]: decl for decl, _, _ in definitions}
        assert len(local) == len(definitions), f"duplicate declaration in {path}"
        assert "main" in local and "run" in local, f"unsupported primcheck entry point: {path}"
        assert re.search(r'^\s*\|\s*""\s*=>', local["run"][4], re.M), f"no dispatch arms: {path}"
        assert not local.keys() & ops.keys(), f"shadowed op in {path}"
        contexts = {decl[1]: (opened, ambient) for decl, opened, ambient in definitions}
        calls = {name: _references(decl[4], local, decl[2], ambient=contexts[name][1]) for name, decl in local.items()}
        for name in _reachable(calls, {"main"}):
            roots = _references(local[name][4], ops, local[name][2], ops=True,
                                opened=contexts[name][0], ambient=contexts[name][1])
            covered |= _reachable(graph, roots)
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


def test_op_references_reject_local_bindings():
    arm = _definition('def run : String → Parser (List Float)\n'
                      '  | "fake" => do\n'
                      '    let gainVjpX ← float; pure [gainVjpX]')
    names = {"gainVjpX"}
    assert not _references(arm[4], names, ops=True)
    for body in ("fun gainVjpX => gainVjpX", "let (gainVjpX, x) := pair; gainVjpX",
                 "letI gainVjpX := instance; gainVjpX", "try float catch gainVjpX => pure gainVjpX",
                 "match x with\n  | gainVjpX => gainVjpX", "match x with | gainVjpX => gainVjpX"):
        assert not _references(body, names, ops=True)
    assert not _references("gainVjpX", names, " (gainVjpX : Float)", ops=True)
    assert not _references("gainVjpX dy w", names, ops=True, opened=False)
    for prefix in ("Ops.", "TensorEngine.Ops."):
        assert _references(f"let gainVjpX := 0; {prefix}gainVjpX dy w", names, ops=True, opened=False) == names
    # A shadow in one arm must not suppress a real call in its sibling.
    assert _references(arm[4] + '\n  | "real" => pure [gainVjpX dy w]', names, ops=True) == names


def test_op_openings_are_scoped():
    source = ('section\n  open TensorEngine.Ops\n'
              '  def inside : Float := gainVjpX 1 2\nend\n'
              'def outside : Float := gainVjpX 1 2\n'
              'def qualified : Float := Ops.gainVjpX 1 2\n')
    refs = [_references(_definition(block)[4], {"gainVjpX"}, ops=True, opened=opened, ambient=ambient)
            for block, opened, ambient in _scoped_blocks(source)]
    assert refs == [{"gainVjpX"}, set(), {"gainVjpX"}]
    source = 'open TensorEngine.Ops\nvariable (gainVjpX : Float)\ndef fake : Float := gainVjpX\n'
    for block, opened, ambient in _scoped_blocks(source):
        assert not _references(_definition(block)[4], {"gainVjpX"}, ops=True, opened=opened, ambient=ambient)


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


def test_composition_rejects_ambient_variables_and_includes(tmp_path, monkeypatch):
    monkeypatch.setattr(f"{__name__}.FORMAL", tmp_path)
    folder = tmp_path / "TensorEngine/OpsReal"
    folder.mkdir(parents=True)
    path = folder / "Ambient.lean"
    ops = {name: _definition(f"def {name} (x : α) : α := x") for name in ("outer", "inner")}
    bogus = 'theorem bogus (x : ℝ) : outer x = inner x := False.elim h\n'
    for commands in ("variable (h : False)\ninclude h\n", "variable (h : False)\n", "include h\n"):
        # The false hypothesis can live at file, namespace, or enclosing section scope.
        for before, after in ((commands + "namespace TensorEngine.Ops\n", "end TensorEngine.Ops\n"),
                              ("namespace TensorEngine.Ops\n" + commands, "end TensorEngine.Ops\n"),
                              ("namespace TensorEngine.Ops\nsection\n" + commands + "section Nested\n",
                               "end Nested\nend\nend TensorEngine.Ops\n")):
            path.write_text(before + bogus + after, encoding="utf-8")
            assert not _composition_proofs(ops, {"inner"})
    path.write_text('namespace TensorEngine.Ops\nsection\n'
                    'variable (h : False)\ninclude h\n' + bogus + 'end\n'
                    'theorem genuine (x : ℝ) : outer x = inner x := by rfl\n'
                    'end TensorEngine.Ops\n', encoding="utf-8")
    assert _composition_proofs(ops, {"inner"}) == {"outer": f"{path.relative_to(tmp_path)}:genuine"}
