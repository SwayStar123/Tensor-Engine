"""Which primitive kinds' executed ops a Lean differential test runs (`tests/test_lean_differential*.py`), read from the
sources: a kind's ops are the public engine functions its `run` calls; a differential test runs the engine functions it
(or a helper of its module it calls) calls, if it takes the `lean` fixture and so compares them with a `primcheck`
executable. A kind is checked when every op of its `run` is run by some differential test. Conservative: a `run` that
executes torch directly (no engine function) or calls a public helper no test runs is unchecked; a test calling an op
on another branch than the kind's counts (it runs the op, not the kind's attributes)."""
from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = "tensor_engine"


def _resolve(func: ast.expr, names: dict):
    """The object a call's callee names (a name or a dotted attribute chain), else None."""
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in names:
        return None
    found = names[func.id]
    for part in reversed(parts):
        found = getattr(found, part, None)
    return found


def _imported(node: ast.AST, package: str | None) -> dict:
    """The names a def's own imports bind."""
    bound = {}
    for found in ast.walk(node):
        if isinstance(found, ast.ImportFrom):
            module = importlib.import_module("." * found.level + (found.module or ""), package)
            bound |= {alias.asname or alias.name: getattr(module, alias.name, None)
                      or importlib.import_module(f"{module.__name__}.{alias.name}") for alias in found.names}
        elif isinstance(found, ast.Import):
            bound |= {alias.asname or alias.name.split(".")[0]: importlib.import_module(alias.name)
                      for alias in found.names}
    return bound


def _calls(node: ast.AST, names: dict) -> list:
    return [_resolve(call.func, names) for call in ast.walk(node) if isinstance(call, ast.Call)]


def _engine(fn) -> bool:
    return (inspect.isfunction(fn) and fn.__module__.split(".")[0] == ENGINE
            and not fn.__name__.startswith("_"))


def ops(kind: str) -> frozenset:
    """The public engine functions `run` of ``kind`` calls."""
    from tensor_engine import primitives
    run = type(primitives.PRIMITIVES[kind]).run
    node = ast.parse(textwrap.dedent(inspect.getsource(run))).body[0]
    names = run.__globals__ | _imported(node, run.__module__.rpartition(".")[0])
    return frozenset(fn for fn in _calls(node, names) if _engine(fn))


@cache
def differential_runs() -> dict:
    """Engine function -> the differential tests (node ids without parameters) running it."""
    runs: dict = {}
    for path in sorted((ROOT / "tests").glob("test_lean_differential*.py")):
        module = importlib.import_module(f"tests.{path.stem}")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        helpers = {d.name: d for d in tree.body if isinstance(d, ast.FunctionDef) and not d.name.startswith("test_")}
        for test in tree.body:
            if not (isinstance(test, ast.FunctionDef) and test.name.startswith("test_")
                    and "lean" in (arg.arg for arg in test.args.args)):
                continue
            names = vars(module) | _imported(test, "tests")
            reached, pending = set(), [test]
            while pending:
                node = pending.pop()
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in helpers \
                            and call.func.id not in reached:
                        reached.add(call.func.id)
                        pending.append(helpers[call.func.id])
                for fn in _calls(node, names):
                    if _engine(fn):
                        runs.setdefault(fn, set()).add(f"tests/{path.name}::{test.name}")
    return runs


def checked(kind: str) -> tuple[str, ...]:
    """The differential tests running ``kind``'s ops, if they run every one of them, else ()."""
    found = ops(kind)
    runs = differential_runs()
    if not found or not found <= runs.keys():
        return ()
    return tuple(sorted(set().union(*(runs[fn] for fn in found))))
