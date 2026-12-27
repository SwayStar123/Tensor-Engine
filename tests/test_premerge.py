"""The pre-merge selection (`tools/premerge.py`): the units a change reaches, and the whole suite when the change or the
map cannot be trusted. Each fallback has a planted case; the clean case selects only what the change reaches."""
import gzip
import json
import subprocess

import pytest

from tools import premerge

A = "def f(x):\n    return x + 1\n"
UNITS = {"tests/test_a.py": ["tensor_engine/a.py", "tests/test_a.py"], "tests/test_b.py": ["tests/test_b.py"]}


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, text=True, capture_output=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    files = {"tensor_engine/__init__.py": "", "tensor_engine/a.py": A, "tests/__init__.py": "",
             "tests/test_a.py": "from tensor_engine.a import f\n\ndef test_f():\n    assert f(1) == 2\n",
             "tests/test_b.py": "def test_b():\n    pass\n", "docs/notes.md": "notes\n"}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q", "-b", "master")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "base", "--allow-empty")
    git(tmp_path, "add", "-A")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    return tmp_path


def change(repo, name, text):
    (repo / name).write_text(text)
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", f"change {name}")
    return git(repo, "rev-parse", "HEAD")


def mapped(repo, mode="map"):
    return {"sha": git(repo, "rev-parse", "HEAD"), "mode": mode, "units": UNITS, "import_lines": {},
            "import_reads": {}}


def picked(chosen):
    return set(chosen.args()) - set(premerge.ALWAYS_FILES) - set(premerge.ALWAYS_NODES)


def test_a_body_change_selects_the_units_that_executed_it(repo):
    data = mapped(repo)
    head = change(repo, "tensor_engine/a.py", A.replace("x + 1", "1 + x"))
    chosen = premerge.select(repo, data, head)
    assert chosen.full is None
    assert picked(chosen) == {"tests/test_a.py"}
    assert set(premerge.ALWAYS_FILES) <= set(chosen.args())


def test_a_module_level_change_reaches_the_importers(repo):
    data = {**mapped(repo), "units": {**UNITS, "tests/test_a.py": ["tests/test_a.py"]}}  # executed nothing of a.py
    head = change(repo, "tensor_engine/a.py", "SCALE = 2\n" + A)
    assert picked(premerge.select(repo, data, head)) == {"tests/test_a.py"}


def test_a_body_line_run_at_import_counts_as_module_level(repo):
    data = {**mapped(repo), "units": {**UNITS, "tests/test_a.py": ["tests/test_a.py"]},
            "import_lines": {"tensor_engine/a.py": [2]}}
    head = change(repo, "tensor_engine/a.py", A.replace("x + 1", "1 + x"))
    assert picked(premerge.select(repo, data, head)) == {"tests/test_a.py"}


def test_an_unread_data_file_in_map_mode_selects_nothing(repo):
    data = mapped(repo)
    head = change(repo, "docs/notes.md", "other\n")
    chosen = premerge.select(repo, data, head)
    assert chosen.full is None and picked(chosen) == set()


@pytest.mark.parametrize("name,text,mode,gate,reason", [
    ("tests/conftest.py", "X = 1\n", "map", True, "decides how every test runs"),
    ("docs/notes.md", "other\n", "plain", False, "nothing is known to read it"),
    ("tensor_engine/a.py", A + "\n", "plain", True, "not recorded in map mode"),
])
def test_an_unmappable_change_or_map_runs_the_whole_suite(repo, name, text, mode, gate, reason):
    data = mapped(repo, mode)
    if not (repo / name).exists():
        (repo / name).write_text("")
        git(repo, "add", name)
    head = change(repo, name, text)
    assert reason in premerge.select(repo, data, head, gate=gate).full


def test_a_stale_or_missing_map_runs_the_whole_suite(repo, tmp_path_factory, monkeypatch):
    maps = tmp_path_factory.mktemp("maps")
    monkeypatch.setattr(premerge, "MAPS", maps)
    monkeypatch.setattr(premerge, "MAX_CHURN", 1)
    data = mapped(repo)
    (maps / f"{data['sha']}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    assert premerge.latest(repo, change(repo, "tests/test_b.py", "def test_b():\n    assert 1\n"))[0] == data
    head = change(repo, "tests/test_b.py", "def test_b():\n    assert 2\n")
    found, why = premerge.latest(repo, head)
    assert found is None and "no coverage map within 1 commits" in why
    assert premerge.select(repo, found, head, why).full == why


def test_an_insertion_into_a_function_run_at_import_counts_as_module_level(repo):
    data = {**mapped(repo), "units": {**UNITS, "tests/test_a.py": ["tests/test_a.py"]},
            "import_lines": {"tensor_engine/a.py": [1, 2]}}
    head = change(repo, "tensor_engine/a.py", A.replace("    return", "    x = x * 1\n    return"))
    assert picked(premerge.select(repo, data, head)) == {"tests/test_a.py"}


def test_a_forked_unit_and_a_core_runner_are_reached_by_a_lean_change(repo):
    (repo / "formal").mkdir()
    (repo / "formal/X.lean").write_text("def x := 1\n")
    git(repo, "add", "formal/X.lean")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "lean")
    data = {**mapped(repo), "units": {"tests/test_a.py": ["tensor_engine/core.py"], "tests/test_b.py": ["*"]}}
    head = change(repo, "formal/X.lean", "def x := 2\n")
    assert picked(premerge.select(repo, data, head)) == {"tests/test_a.py", "tests/test_b.py"}


def test_a_deleted_module_runs_the_whole_suite(repo):
    data = mapped(repo)
    (repo / "tensor_engine/a.py").unlink()
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "drop a")
    assert "is deleted" in premerge.select(repo, data, git(repo, "rev-parse", "HEAD")).full


def test_a_read_outside_any_test_is_its_reading_modules(monkeypatch):
    from tests import map_mode, read_stamp
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(map_mode, "_imports", {})
    data = str(read_stamp.REPO / "tests/golden/x.json")
    namespace = {"record": map_mode._Tee()}      # read_stamp's record, as its audit hook adds to it
    exec(compile(f"def read():\n    record.add({data!r})\n", str(read_stamp.REPO / "tensor_engine/reader.py"), "exec"),
         namespace)
    namespace["read"]()
    assert map_mode._imports == {"tensor_engine/reader.py": {"tests/golden/x.json"}}
