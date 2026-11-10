"""A Python source file as the pieces a test's record is made of: its units (top-level functions and methods, whole, by
content), per module-level name the statements binding it (unit bodies blanked), and its skeleton (every statement in
order, unit bodies blanked: what importing it does). Contents are hashed position-free (`ast.dump`), so moving a
function body or editing a comment changes no unit; reordering statements changes the skeleton."""
import ast
import bisect
import hashlib
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

IDENTIFIER = re.compile(r"[A-Za-z_]\w*\Z")
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*DEFS, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def names_in(node) -> frozenset[str]:
    """Every identifier ``node`` can look up: names, attributes, imported names and identifier strings (getattr)."""
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.add(sub.attr)
        elif isinstance(sub, ast.alias):
            found.update(sub.name.split("."))
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and IDENTIFIER.match(sub.value):
            found.add(sub.value)
    return frozenset(found)


@contextmanager
def blanked(stmt):
    """``stmt`` with every unit's body as ``pass`` (its decorators, signature and defaults kept), restored after."""
    units = [node for _, node in _units(stmt)]
    bodies = [node.body for node in units]
    for node in units:
        node.body = [ast.Pass()]
    try:
        yield stmt
    finally:
        for node, body in zip(units, bodies):
            node.body = body


def bound_names(stmt) -> set[str]:
    """The module-level names ``stmt`` binds (assignment targets, imports, defs, classes; inside compound statements,
    never inside a function, class body or comprehension)."""
    if isinstance(stmt, (*DEFS, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, ast.Import):
        return {alias.asname or alias.name.split(".")[0] for alias in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        return {alias.asname or alias.name for alias in stmt.names if alias.name != "*"}
    found = set()
    stack = list(ast.iter_child_nodes(stmt))
    while stack:
        node = stack.pop()
        if isinstance(node, (*DEFS, ast.ClassDef, ast.Import, ast.ImportFrom)):
            found |= bound_names(node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            found.add(node.id)
        elif not isinstance(node, SCOPES):
            stack.extend(ast.iter_child_nodes(node))
    return found


def _units(node, prefix=""):
    """(qualified name, def node) of the units in a module-level statement: defs not inside another def."""
    if isinstance(node, DEFS):
        yield prefix + node.name, node
    elif isinstance(node, ast.ClassDef):
        for child in node.body:
            yield from _units(child, f"{prefix}{node.name}.")
    else:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case)):
                yield from _units(child, prefix)


def _imports(stmt):
    """The import statements binding module-level names in ``stmt`` (itself, or nested in compound statements)."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        yield stmt
    elif not isinstance(stmt, SCOPES):
        for node in ast.iter_child_nodes(stmt):
            if isinstance(node, (ast.stmt, ast.excepthandler, ast.match_case)):
                yield from _imports(node)


def import_bindings(node, module: str, package: bool):
    """(bound name, target) of an import statement: ``("module", m)`` or ``("from", m, name)``."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            target = alias.name if alias.asname else alias.name.split(".")[0]
            yield alias.asname or target, ("module", target)
        return
    base = absolute(module, package, node.module, node.level)
    for alias in node.names:
        if alias.name != "*":
            yield alias.asname or alias.name, ("from", base, alias.name)


def import_targets(node, module: str, package: bool):
    """The modules and names an import statement reaches (a star import: its module)."""
    if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
        yield "module", absolute(module, package, node.module, node.level)
    if isinstance(node, ast.Import):
        yield from (("module", alias.name) for alias in node.names)     # `import a.b`: a.b, not only a
        return
    yield from (target for _, target in import_bindings(node, module, package))


def first_line(node) -> int:
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", ())])


@dataclass(frozen=True)
class Piece:
    hash: str
    names: frozenset[str]


@dataclass
class Index:
    """One file's pieces. ``imports``: bound name -> its targets, ``("module", m)`` or ``("from", m, name)``."""
    module: str
    units: dict[str, Piece] = field(default_factory=dict)
    enclosing: dict[str, frozenset[str]] = field(default_factory=dict)    # unit -> names its statement binds
    local_imports: dict[str, list[tuple]] = field(default_factory=dict)   # unit -> the imports inside it
    bindings: dict[str, Piece] = field(default_factory=dict)
    effects: Piece = Piece(digest(""), frozenset())
    imports: dict[str, list[tuple]] = field(default_factory=dict)
    star: list[str] = field(default_factory=list)
    unit_spans: list[tuple[int, int, str]] = field(default_factory=list)
    statement_spans: list[tuple[int, int, frozenset[str]]] = field(default_factory=list)

    def locate(self, line: int):
        """``("u", unit)`` for code starting on ``line`` inside a unit, else ``("b", names)`` of its statement."""
        for spans, kind in ((self.unit_spans, "u"), (self.statement_spans, "b")):
            at = bisect.bisect_right(spans, (line, float("inf"))) - 1
            if at >= 0 and spans[at][0] <= line <= spans[at][1]:
                return kind, spans[at][2]
        return None


def module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def absolute(module: str, is_package: bool, target: str | None, level: int) -> str:
    if not level:
        return target or ""
    base = module.split(".") if is_package else module.split(".")[:-1]
    base = base[:len(base) - level + 1]
    return ".".join(base + ([target] if target else []))


def index(path: Path, root: Path) -> Index:
    tree = ast.parse(path.read_bytes(), str(path))
    found = Index(module_name(path, root))
    package = path.name == "__init__.py"
    statements: dict[str, list[str]] = {}
    statement_names: dict[str, set[str]] = {}
    effect_names, ordered = set(), []
    seen: dict[str, int] = {}
    for at, stmt in enumerate(tree.body):
        bound = bound_names(stmt)
        if at == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            bound = {"__doc__"}
        with blanked(stmt):
            text, names = ast.dump(stmt), names_in(stmt)
        ordered.append(text)
        if not bound:
            effect_names |= names
        for name in bound:
            statements.setdefault(name, []).append(text)
            statement_names.setdefault(name, set()).update(names)
        found.statement_spans.append((first_line(stmt), stmt.end_lineno, frozenset(bound)))
        for qualname, node in _units(stmt):
            count = seen[qualname] = seen.get(qualname, 0) + 1
            key = qualname if count == 1 else f"{qualname}#{count}"
            found.units[key] = Piece(digest(ast.dump(node)), names_in(node))
            found.enclosing[key] = frozenset(bound)
            found.local_imports[key] = [target for sub in ast.walk(node) if isinstance(sub, (ast.Import, ast.ImportFrom))
                                        for target in import_targets(sub, found.module, package)]
            found.unit_spans.append((first_line(node), node.end_lineno, key))
        for node in _imports(stmt):
            for alias in node.names:
                if alias.name == "*":
                    found.star.append(absolute(found.module, package, node.module, node.level))
            for name, target in import_bindings(node, found.module, package):
                found.imports.setdefault(name, []).append(target)
    found.bindings = {name: Piece(digest("\0".join(texts)), frozenset(statement_names[name]))
                      for name, texts in statements.items()}
    # the whole skeleton in order: a statement added, removed or moved changes what the module's import leaves
    found.effects = Piece(digest("\0".join([*ordered, *found.star])), frozenset(effect_names))
    found.unit_spans.sort()
    found.statement_spans.sort(key=lambda span: span[:2])
    return found
