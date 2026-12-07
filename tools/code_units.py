"""A module's code in the units a dependency map keys on: each function's definition, and the skeleton (what importing
the module does).

A unit is a function or method of the module or of a class (``f``, ``C.m``, ``C.D.m``; also one defined under a
block, ``if`` / ``try`` / ``for`` / ``with`` / ``match``), digested whole: decorators, signature, docstring, body. A code
object's unit is its qualified name up to its first ``.<locals>``; a lambda or comprehension outside every function
runs as part of the module's or a class's body, so the skeleton holds it.

The skeleton is the module's syntax tree with every function body cut to its docstring, which is what an import runs:
the bindings, class bodies, decorators, default values. An undecorated function at the top of the module leaves it
whole (only running it, a unit, or reading its name, `binding`, sees its code) when nothing can see the module's set
of names change or read it unrun: its name is bound by no other module-level statement nor read by the code an import
runs (a decorator, a default, a class body, a module-level statement), and the module neither reads its namespace
(`globals()`, `vars()`, `dir()`, `locals()`) nor is star-imported (``star``: the modules some repository file
star-imports).
"""
import ast
import hashlib

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
NAMESPACE_READS = frozenset({"globals", "vars", "dir", "locals"})


def unit_of(qualname: str) -> str | None:
    """The unit a code object of this qualified name belongs to; None for a module's or class's body."""
    unit = qualname.split(".<locals>", 1)[0]
    return None if "<" in unit else unit


def _digest(nodes) -> str:
    return hashlib.sha256("\0".join(ast.dump(node) for node in nodes).encode()).hexdigest()


def _statements(node):
    """The statements directly under a compound statement (its blocks, handlers' and cases' bodies)."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
        elif isinstance(child, (ast.excepthandler, ast.match_case)):
            yield from (item for item in ast.iter_child_nodes(child) if isinstance(item, ast.stmt))


def _defined(body, prefix: str = ""):
    """(unit name, node) of the functions in a module's or class's ``body``, entering its blocks."""
    for node in body:
        if isinstance(node, FUNCTIONS):
            yield prefix + node.name, node
        elif isinstance(node, ast.ClassDef):
            yield from _defined(node.body, f"{prefix}{node.name}.")
        else:
            yield from _defined(list(_statements(node)), prefix)


def _read_on_import(tree: ast.Module) -> set[str]:
    """The names the code an import runs reads (all but function bodies)."""
    found, stack = set(), list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, FUNCTIONS):
            stack.extend([*node.decorator_list, node.args, *([node.returns] if node.returns else [])])
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            found.add(node.id)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _binds(node):
    """The module-level names a statement binds (not entering function or class bodies)."""
    stack = [node]
    while stack:
        sub = stack.pop()
        if isinstance(sub, (*FUNCTIONS, ast.ClassDef)):
            yield sub.name
            stack.extend(sub.decorator_list)
            continue
        if isinstance(sub, ast.Lambda):
            continue
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            yield sub.id
        elif isinstance(sub, ast.alias):
            yield (sub.asname or sub.name).partition(".")[0]
        stack.extend(ast.iter_child_nodes(sub))


def _bound(tree: ast.Module) -> dict[str, int]:
    """How many module-level statements (and ``global`` declarations) bind each name."""
    counts: dict[str, int] = {}
    names = [name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names]
    for name in [*names, *(name for node in tree.body for name in _binds(node))]:
        counts[name] = counts.get(name, 0) + 1
    return counts


def _reads_namespace(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in NAMESPACE_READS
               for node in ast.walk(tree))


def _cut(node):
    """A function definition with its body cut to its docstring."""
    doc = node.body[:1] if node.body and isinstance(node.body[0], ast.Expr) and isinstance(
        getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str) else []
    return type(node)(**{**{field: getattr(node, field, None) for field in node._fields},
                         "body": doc or [ast.Pass()]})


class _Skeleton(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        return _cut(node)

    visit_AsyncFunctionDef = visit_FunctionDef


def units(source: str, star: bool = False) -> tuple[str, dict[str, str]]:
    """(skeleton digest, unit -> digest) of a module's source; ``star``: some repository file star-imports it."""
    tree = ast.parse(source)
    found: dict[str, list] = {}
    for name, node in _defined(tree.body):
        found.setdefault(name, []).append(node)
    digests = {name: _digest(nodes) for name, nodes in found.items()}
    counts, read = _bound(tree), _read_on_import(tree)
    loose = not star and not _reads_namespace(tree)
    kept = [node for node in tree.body
            if not (loose and isinstance(node, FUNCTIONS) and not node.decorator_list and counts.get(node.name) == 1
                    and node.name not in read)]
    skeleton = _Skeleton().visit(ast.Module(body=kept, type_ignores=[]))
    return _digest([skeleton]), digests


def binding(source: str, name: str) -> str:
    """The digest of every module-level statement binding ``name`` (a module attribute read: its whole definition)."""
    return _digest([node for node in ast.parse(source).body if name in set(_binds(node))])
