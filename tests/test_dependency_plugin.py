from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def write(root: Path, relative: str, contents: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def record(repo: Path, output: Path, *pytest_args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["TENSOR_ENGINE_DEPENDENCY_MAP"] = str(output)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT), environment.get("PYTHONPATH", ""))
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tools.pytest_dependency", "-q", *pytest_args],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.fixture
def plugin_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    write(repo, "package/__init__.py")
    write(repo, "package/leaf.py", "VALUE = 3\n")
    return repo


def test_records_collection_runtime_imports_and_computed_reads(
    plugin_repo: Path, tmp_path: Path
) -> None:
    write(plugin_repo, "package/middle.py", "from package import leaf\n")
    write(plugin_repo, "package/runtime.py")
    write(plugin_repo, "data/value.txt", "contents\n")
    write(
        plugin_repo,
        "tests/test_dependencies.py",
        """from importlib import *
import_module('package.middle')


def test_runtime_dependencies():
    __import__('package.runtime')
    from pathlib import Path
    name = 'value' + '.txt'
    assert (Path('data') / name).read_text() == 'contents\\n'
""",
    )
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output)

    assert result.returncode == 0, result.stdout + result.stderr
    dependencies = set(json.loads(output.read_text())["tests/test_dependencies.py"])
    assert {
        "package/__init__.py",
        "package/leaf.py",
        "package/middle.py",
        "package/runtime.py",
        "data/value.txt",
        "tests/test_dependencies.py",
    } <= dependencies


def test_xdist_workers_merge_their_maps(plugin_repo: Path, tmp_path: Path) -> None:
    write(plugin_repo, "data/one.txt", "one")
    write(plugin_repo, "data/two.txt", "two")
    write(plugin_repo, "tests/test_one.py", "def test_one():\n    open('data/one.txt').read()\n")
    write(plugin_repo, "tests/test_two.py", "def test_two():\n    open('data/two.txt').read()\n")
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output, "-n", "2", "--dist", "loadfile")

    assert result.returncode == 0, result.stdout + result.stderr
    dependencies = json.loads(output.read_text())
    assert "data/one.txt" in dependencies["tests/test_one.py"]
    assert "data/two.txt" in dependencies["tests/test_two.py"]
    assert not list(tmp_path.glob("*.part"))


def test_plugin_runs_on_repository_test(tmp_path: Path) -> None:
    output = tmp_path / "dependencies.json"

    result = record(ROOT, output, "tests/test_affected_tests.py")

    assert result.returncode == 0, result.stdout + result.stderr
    dependencies = json.loads(output.read_text())
    assert "tests/test_affected_tests.py" in dependencies
    assert "tools/affected_tests.py" in dependencies["tests/test_affected_tests.py"]
