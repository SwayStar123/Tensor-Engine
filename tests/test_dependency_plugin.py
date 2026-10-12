from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.affected_tests import select_tests


ROOT = Path(__file__).resolve().parents[1]


def write(root: Path, relative: str, contents: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def record(repo: Path, output: Path, *pytest_args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith("PYTEST_XDIST_"):
            environment.pop(name)
    environment["TENSOR_ENGINE_DEPENDENCY_MAP"] = str(output)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT), environment.get("PYTHONPATH", ""))
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tools.pytest_dependency",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(output.parent / "nested-pytest"),
            "-q",
            *pytest_args,
        ],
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
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=repo, check=True)
    return repo


def commit(repo: Path) -> None:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "test files"], cwd=repo, check=True)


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
    commit(plugin_repo)

    result = record(plugin_repo, output)

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(output.read_text())
    dependencies = set(payload["dependencies"]["tests/test_dependencies.py"])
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
    commit(plugin_repo)

    result = record(plugin_repo, output, "-n", "2", "--dist", "loadfile")

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(output.read_text())
    dependencies = payload["dependencies"]
    assert "data/one.txt" in dependencies["tests/test_one.py"]
    assert "data/two.txt" in dependencies["tests/test_two.py"]
    assert payload["incomplete_reasons"] == []
    assert not list(tmp_path.glob("*.part"))


def test_plugin_runs_on_repository_test(tmp_path: Path) -> None:
    output = tmp_path / "dependencies.json"

    result = record(ROOT, output, "tests/test_affected_tests.py")

    assert result.returncode == 0, result.stdout + result.stderr
    dependencies = json.loads(output.read_text())["dependencies"]
    assert "tests/test_affected_tests.py" in dependencies
    assert "tools/affected_tests.py" in dependencies["tests/test_affected_tests.py"]


def test_shared_cached_import_selects_both_and_excludes_caches(
    plugin_repo: Path, tmp_path: Path
) -> None:
    write(
        plugin_repo,
        "tests/test_one.py",
        "import importlib\nimportlib.import_module('package.leaf')\n\ndef test_one():\n    pass\n",
    )
    write(
        plugin_repo,
        "tests/test_two.py",
        "import importlib\nimportlib.import_module('.leaf', 'package')\n\ndef test_two():\n    pass\n",
    )
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output)

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(output.read_text())
    selected = select_tests(plugin_repo, ["package/leaf.py"], output)
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}
    recorded = set().union(*map(set, payload["dependencies"].values()))
    assert not any("__pycache__" in path or path.endswith(".pyc") for path in recorded)


def test_conftest_and_session_fixture_reads_are_suite_wide(
    plugin_repo: Path, tmp_path: Path
) -> None:
    write(plugin_repo, "shared.txt", "shared\n")
    write(
        plugin_repo,
        "conftest.py",
        """import pytest

IMPORTED = open('shared.txt').read()

@pytest.fixture(scope='session')
def shared():
    return open('shared.txt').read()
""",
    )
    write(
        plugin_repo,
        "tests/test_one.py",
        "def test_one():\n    assert open('shared.txt').read() == 'shared\\n'\n",
    )
    write(
        plugin_repo,
        "tests/test_two.py",
        "def test_two(shared):\n    assert shared == 'shared\\n'\n",
    )
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output)
    selected = select_tests(plugin_repo, ["shared.txt"], output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}


def test_dirty_recording_is_refused_after_tree_is_restored(
    plugin_repo: Path, tmp_path: Path
) -> None:
    write(plugin_repo, "package/other.py", "VALUE = 4\n")
    write(plugin_repo, "tests/test_one.py", "def test_one():\n    pass\n")
    write(
        plugin_repo,
        "tests/test_two.py",
        "import package.other\n\ndef test_two():\n    pass\n",
    )
    commit(plugin_repo)
    write(
        plugin_repo,
        "tests/test_two.py",
        "import package.leaf\n\ndef test_two():\n    pass\n",
    )
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output)
    subprocess.run(
        ["git", "restore", "tests/test_two.py"], cwd=plugin_repo, check=True
    )
    selected = select_tests(plugin_repo, ["package/other.py"], output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}
    assert all("tracked files were dirty" in reason for reason in selected.values())


def test_partial_run_map_is_refused(plugin_repo: Path, tmp_path: Path) -> None:
    body = "def test_ok():\n    assert True\n"
    write(plugin_repo, "tests/test_one.py", body)
    write(plugin_repo, "tests/test_two.py", body)
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output, "tests/test_one.py")
    selected = select_tests(plugin_repo, ["package/leaf.py"], output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}
    assert all("did not collect" in reason for reason in selected.values())


def test_keyword_filtered_map_is_refused(plugin_repo: Path, tmp_path: Path) -> None:
    write(plugin_repo, "shared.txt", "shared\n")
    write(
        plugin_repo,
        "tests/test_selected.py",
        "def test_selected():\n    assert open('shared.txt').read() == 'shared\\n'\n",
    )
    write(
        plugin_repo,
        "tests/test_filtered.py",
        "def test_filtered():\n    assert open('shared.txt').read() == 'shared\\n'\n",
    )
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output, "-k", "selected")
    payload = json.loads(output.read_text())
    selected = select_tests(plugin_repo, ["shared.txt"], output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "-k was active" in payload["incomplete_reasons"]
    assert set(selected) == {"tests/test_filtered.py", "tests/test_selected.py"}
    assert all("run was incomplete" in reason for reason in selected.values())


def test_collect_only_map_is_refused(plugin_repo: Path, tmp_path: Path) -> None:
    body = "def test_ok():\n    assert True\n"
    write(plugin_repo, "tests/test_one.py", body)
    write(plugin_repo, "tests/test_two.py", body)
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output, "--collect-only")
    payload = json.loads(output.read_text())
    selected = select_tests(plugin_repo, ["package/leaf.py"], output)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "--collect-only was active" in payload["incomplete_reasons"]
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}
    assert all("run was incomplete" in reason for reason in selected.values())


def test_failed_run_map_is_refused(plugin_repo: Path, tmp_path: Path) -> None:
    write(plugin_repo, "tests/test_one.py", "def test_bad():\n    assert False\n")
    write(plugin_repo, "tests/test_two.py", "def test_ok():\n    assert True\n")
    commit(plugin_repo)
    output = tmp_path / "dependencies.json"

    result = record(plugin_repo, output)
    selected = select_tests(plugin_repo, ["package/leaf.py"], output)

    assert result.returncode != 0
    assert json.loads(output.read_text())["exit_status"] != 0
    assert set(selected) == {"tests/test_one.py", "tests/test_two.py"}
    assert all("run failed" in reason for reason in selected.values())
