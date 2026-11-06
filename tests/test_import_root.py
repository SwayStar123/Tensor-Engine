"""Entry-point scripts import the checkout they live in, not the editable install of another checkout."""
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ENTRY_POINT = re.compile(r"^if __name__ == .__main__.", re.MULTILINE)
REPO_IMPORT = re.compile(r"^(from|import) (tensor_engine|tests|experiments)\b", re.MULTILINE)
INSTALLED_ON_PURPOSE = {"tools/package_check.py"}  # checks the built wheel in a venv


def _entry_points():
    for root in ("tools", "experiments"):
        for path in sorted((REPO / root).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if ENTRY_POINT.search(source) and REPO_IMPORT.search(source):
                yield path.relative_to(REPO).as_posix()


SCRIPTS = [rel for rel in _entry_points() if rel not in INSTALLED_ON_PURPOSE]

# Runs the script's top level (its path prologue), then reports where `tensor_engine` now resolves.
HARNESS = textwrap.dedent("""
    import importlib.util, os, runpy, sys
    script = sys.argv[1]
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    try:
        runpy.run_path(script, run_name="not_main")
    except ImportError:
        pass  # the sentinel package has no real contents
    print(importlib.util.find_spec("tensor_engine").origin)
""")


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_imports_its_own_checkout(script, tmp_path):
    checkout = tmp_path / "checkout"
    for package in ("tensor_engine", "tests", "experiments"):
        (checkout / package).mkdir(parents=True)
        (checkout / package / "__init__.py").write_text("")
    copy = checkout / script
    copy.parent.mkdir(exist_ok=True)
    copy.write_text((REPO / script).read_text(encoding="utf-8"), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", HARNESS, str(copy)], cwd=tmp_path, capture_output=True, text=True,
                         env=env)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()) == checkout / "tensor_engine" / "__init__.py"
