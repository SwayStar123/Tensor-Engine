"""Entry-point scripts import the checkout they live in, not the editable install of another checkout."""
import ast
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ENTRY_POINT = re.compile(r"^if __name__ == .__main__.", re.MULTILINE)
PACKAGES = ("tensor_engine", "tests", "experiments")
INSTALLED_ON_PURPOSE = {"tools/package_check.py"}  # checks the built wheel in a venv


def _typing_branch(block: ast.If) -> list[ast.stmt]:
    """The branch of ``block`` that runs only under a type checker: the body of ``if TYPE_CHECKING``, the else of
    ``if not TYPE_CHECKING``; none for any other test."""
    test = ast.unparse(block.test)
    return block.body if test == "TYPE_CHECKING" else block.orelse if test == "not TYPE_CHECKING" else []


def _imports_repo(source: str) -> bool:
    """Whether ``source`` imports one of PACKAGES at run time (an import in a typing-only branch never runs)."""
    tree = ast.parse(source)
    typing_only = {id(node) for block in ast.walk(tree) if isinstance(block, ast.If)
                   for statement in _typing_branch(block) for node in ast.walk(statement)}
    roots = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) and id(node) not in typing_only
             for alias in node.names]
    roots += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and not node.level
              and node.module and id(node) not in typing_only]
    return any(root.split(".")[0] in PACKAGES for root in roots)


def _entry_points():
    for root in ("tools", "experiments"):
        for path in sorted((REPO / root).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if ENTRY_POINT.search(source) and _imports_repo(source):
                yield path.relative_to(REPO).as_posix()


SCRIPTS = [rel for rel in _entry_points() if rel not in INSTALLED_ON_PURPOSE]

# Runs each script's top level (its path prologue) in turn, then reports where `tensor_engine` resolves for it.
HARNESS = textwrap.dedent("""
    import importlib.util, json, os, runpy, sys
    path, found = list(sys.path), {}
    for script in sys.argv[1:]:
        sys.path[:] = [os.path.dirname(os.path.abspath(script)), *path[1:]]
        for name in [m for m in sys.modules if m.split(".")[0] in PACKAGES]:
            del sys.modules[name]
        try:
            runpy.run_path(script, run_name="not_main")
        except Exception:
            pass  # past the prologue: the sentinel packages are empty (submodules can reach the installed one)
        found[script] = importlib.util.find_spec("tensor_engine").origin
    print(json.dumps(found))
""").replace("PACKAGES", repr(PACKAGES))


@pytest.fixture(scope="module")
def resolved(tmp_path_factory):
    """{script: where `tensor_engine` resolves after its prologue}, each copied into one sentinel checkout."""
    checkout = tmp_path_factory.mktemp("checkout")
    for package in PACKAGES:
        (checkout / package).mkdir()
        (checkout / package / "__init__.py").write_text("")
    for script in SCRIPTS:
        copy = checkout / script
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text((REPO / script).read_text(encoding="utf-8"), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", HARNESS, *(str(checkout / s) for s in SCRIPTS)],
                         cwd=checkout.parent, capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    return checkout, {Path(k).relative_to(checkout).as_posix(): Path(v) for k, v in json.loads(out.stdout).items()}


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_imports_its_own_checkout(script, resolved):
    checkout, found = resolved
    assert found[script] == checkout / "tensor_engine" / "__init__.py"


@pytest.mark.parametrize("source, imports", [
    ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import tensor_engine\n", False),
    ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import numpy\nelse:\n    import tensor_engine\n", True),
    ("from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    import tensor_engine\n", True),
    ("from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    import numpy\nelse:\n    import tensor_engine\n",
     False),
    ("import sys\nif sys.version_info >= (3, 13):\n    import tensor_engine\n", True)],
    ids=["typing-only body", "runtime else", "not-typing body", "typing-only else", "other test"])
def test_only_a_typing_only_branch_is_left_out(source, imports):
    assert _imports_repo(source) is imports
