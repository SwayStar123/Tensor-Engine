"""Every `from <repo module> import name` in experiments/ and tools/ names something that module defines."""
import ast
from functools import cache
from pathlib import Path

import pytest

import tensor_engine

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted([*(ROOT / "experiments").rglob("*.py"), *(ROOT / "tools").glob("*.py")])


def module_file(module: str) -> Path | None:
    base = ROOT.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def bound(statements) -> set[str]:
    """Names bound at module level, including inside top-level if / try / with blocks."""
    names = set()
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.If, ast.With, ast.For, ast.While)):
            names |= bound(node.body + node.orelse)
        elif isinstance(node, ast.Try):
            names |= bound(node.body + node.orelse + node.finalbody + [s for h in node.handlers for s in h.body])
    return names


@cache
def defined(module: str) -> set[str] | None:
    """The names `module` defines; None when it is not a repository module."""
    if module == "tensor_engine":
        return set(tensor_engine.__all__) | bound(ast.parse(module_file(module).read_text(encoding="utf-8")).body)
    path = module_file(module)
    if path is None:
        return set() if ROOT.joinpath(*module.split(".")).is_dir() else None   # a namespace package (tools)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = bound(tree.body)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.names[0].name == "*":
            names |= exported(f"{package}.{node.module}")
    return names


def exported(module: str) -> set[str]:
    """What `from module import *` binds: a literal `__all__`, else the public names (a superset of a computed
    `__all__`, so a name only the computed list drops goes unflagged)."""
    tree = ast.parse(module_file(module).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                return set(ast.literal_eval(node.value))
    return {name for name in defined(module) if not name.startswith("_")}


def missing(source: Path) -> list[str]:
    problems = []
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom) or node.level or node.module.split(".")[0] not in (
                "experiments", "tools", "tensor_engine"):
            continue
        names = defined(node.module)
        if names is None:
            problems.append(f"{source.name}:{node.lineno} imports from missing module {node.module}")
            continue
        for alias in node.names:
            if alias.name not in names and module_file(f"{node.module}.{alias.name}") is None:
                problems.append(f"{source.name}:{node.lineno} imports {alias.name} not defined in {node.module}")
    return problems


@pytest.mark.parametrize("source", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_imports_resolve(source):
    assert missing(source) == []
