"""The test-result cache (`tests.result_cache`, `tests.result_record`, `tests.source_index`) on synthetic projects.

Each scenario runs pytest in a subprocess on a tiny project (package ``pkg``, tests in ``sample_tests``) rooted by
``RESULT_CACHE_ROOT`` with a directory as the blob store, and compares which tests ran or were reused with what the
edit made them depend on."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from tests import result_cache, source_index

REPO = Path(__file__).resolve().parent.parent
STATUS = re.compile(r"^(sample_tests/\S+::\S+) (PASSED|FAILED|CACHED)", re.MULTILINE)
SUMMARY = re.compile(r"^result cache: (\d+) ran, (\d+) cached \((.*)\)$", re.MULTILINE)

FILES = {
    "pytest.ini": "[pytest]\n",
    "pkg/__init__.py": "",
    "pkg/core.py": '''\
TABLE = {"a": 1}
OTHER = {"b": 2}


def helper(x):
    return x + 1


def used(x):
    return helper(x) * 2


def unused(x):
    return x - 1


def inner(x):
    return x + 5


def outer(x):
    return inner(x) * 2
''',
    "pkg/state_cache.py": '''\
import functools


def compute(x):
    return x + 1


@functools.cache
def f(x):
    return compute(x)
''',
    "pkg/state_prop.py": '''\
import functools


def compute(x):
    return x + 1


class Box:
    @functools.cached_property
    def value(self):
        return compute(7)


BOX = Box()
''',
    "pkg/state_dict.py": '''\
STORE = {}


def compute(x):
    return x + 1


def fill():
    STORE["k"] = compute(2)


def read():
    return STORE["k"]
''',
    "sample_tests/data.txt": "payload\n",
    "sample_tests/test_calls.py": '''\
from pkg import core


def test_used():
    assert core.used(1) == 4


def test_helper():
    assert core.helper(1) == 2


def test_plain():
    assert 1 + 1 == 2
''',
    "sample_tests/test_data.py": '''\
from pathlib import Path


def test_data():
    assert (Path(__file__).parent / "data.txt").read_text() == "payload\\n"
''',
    "sample_tests/test_rename.py": '''\
from pkg import core


def test_outer():
    assert core.outer(1) == 12
''',
    "sample_tests/test_state_a_cache.py": """\
from pkg import state_cache


def test_fill_cache():
    assert state_cache.f(1) == 2
""",
    "sample_tests/test_state_a_prop.py": """\
from pkg import state_prop


def test_fill_prop():
    assert state_prop.BOX.value == 8
""",
    "sample_tests/test_state_a_dict.py": """\
from pkg import state_dict


def test_fill_dict():
    state_dict.fill()
""",
    "sample_tests/test_state_b_cache.py": """\
from pkg import state_cache


def test_hit_cache():
    assert state_cache.f(1) == 2
""",
    "sample_tests/test_state_b_prop.py": """\
from pkg import state_prop


def test_hit_prop():
    assert state_prop.BOX.value == 8
""",
    "sample_tests/test_state_b_dict.py": """\
from pkg import state_dict


def test_hit_dict():
    assert state_dict.read() == 3
""",
    "sample_tests/test_table.py": '''\
from pkg.core import TABLE


def test_table():
    assert TABLE["a"] == 1
''',
}
TESTS = ["test_calls.py::test_used", "test_calls.py::test_helper", "test_calls.py::test_plain",
         "test_data.py::test_data", "test_rename.py::test_outer", "test_state_a_cache.py::test_fill_cache",
         "test_state_a_prop.py::test_fill_prop", "test_state_a_dict.py::test_fill_dict", "test_state_b_cache.py::test_hit_cache",
         "test_state_b_prop.py::test_hit_prop", "test_state_b_dict.py::test_hit_dict", "test_table.py::test_table"]


class Project(NamedTuple):
    root: Path
    store: Path


class Run(NamedTuple):
    ran: int
    cached: int
    why: str
    status: dict       # test id (relative to sample_tests) -> PASSED | FAILED | CACHED
    out: str


def write(root: Path, files: dict) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def edit(project: Project, name: str, old: str, new: str) -> None:
    path = project.root / name
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))


def run(project: Project, *args: str, store: bool = True) -> Run:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("R2_", "PYTEST_", "RESULT_CACHE")) and k != "COVERAGE_PROCESS_START"}
    env |= {"PYTHONPATH": f"{REPO}{os.pathsep}{project.root}", "RESULT_CACHE_ROOT": str(project.root),
            "PYTHONDONTWRITEBYTECODE": "1"}
    if store:
        env["RESULT_CACHE_STORE"] = str(project.store)
    done = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "-p", "no:randomly",
                           "-p", "tests.result_cache", "--basetemp", str(project.root / "bt"), *args, "sample_tests"],
                          cwd=project.root, env=env, capture_output=True, text=True, check=False)
    out = done.stdout + done.stderr
    found = SUMMARY.search(out)
    assert found, out
    status = {name.removeprefix("sample_tests/"): word for name, word in STATUS.findall(out)}
    return Run(int(found[1]), int(found[2]), found[3], status, out)


def ran_tests(result: Run) -> set:
    return {name for name, word in result.status.items() if word != "CACHED"}


def final_line(result: Run) -> str:
    return result.out.strip().splitlines()[-1]


def fresh(tmp_path: Path, files: dict) -> Project:
    root = (tmp_path / "project").resolve()
    write(root, files)
    return Project(root, tmp_path / "store")


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """The synthetic project after one run that recorded every test."""
    project = fresh(tmp_path_factory.mktemp("baseline"), FILES)
    first = run(project)
    assert (first.ran, first.cached, first.why) == (len(TESTS), 0, f"{len(TESTS)} no record")
    assert set(first.status.values()) == {"PASSED"}
    return project


@pytest.fixture
def work(baseline, tmp_path):
    """A copy of the baseline project and its store to edit and run."""
    root, store = tmp_path / "project", tmp_path / "store"
    shutil.copytree(baseline.root, root, ignore=shutil.ignore_patterns("__pycache__", "bt"))
    shutil.copytree(baseline.store, store)
    return Project(root, store)


def only_ran(result: Run, *names: str) -> None:
    """Exactly the tests ``names`` ran again, every other test was reused."""
    expected = {f"sample_tests/{n}".removeprefix("sample_tests/") for n in names}
    assert ran_tests(result) == expected
    assert (result.ran, result.cached) == (len(names), len(TESTS) - len(names))
    assert result.status.keys() == set(TESTS)


def test_unchanged_project_reuses_every_pass(work):
    result = run(work)
    assert (result.ran, result.cached, result.why) == (0, len(TESTS), "no misses")
    assert set(result.status.values()) == {"CACHED"}
    assert f"{len(TESTS)} cached" in final_line(result)


def test_editing_an_executed_function_reruns_its_tests(work):
    edit(work, "pkg/core.py", "    return x + 1\n", "    return 1 + x\n")
    result = run(work)
    only_ran(result, "test_calls.py::test_used", "test_calls.py::test_helper")
    assert result.why == "2 changed"
    assert "result cache: changed: 2 pkg/core.py" in result.out


def test_editing_an_unexecuted_function_keeps_everything_cached(work):
    edit(work, "pkg/core.py", "    return x - 1\n", "    return -1 + x\n")
    only_ran(run(work))


def test_comments_and_blank_lines_keep_everything_cached(work):
    edit(work, "pkg/core.py", "def helper(x):\n    return x + 1\n",
         "# a comment\n\n\n\ndef helper(x):\n    # inside\n\n    return x + 1  # trailing\n")
    only_ran(run(work))


def test_moving_a_function_keeps_the_tests_cached(work):
    edit(work, "pkg/core.py", "def helper(x):\n    return x + 1\n\n\n", "")
    (work.root / "pkg/core.py").write_text((work.root / "pkg/core.py").read_text() + "\n\ndef helper(x):\n    return x + 1\n")
    only_ran(run(work))


def test_renaming_a_function_reruns_the_tests_that_ran_it(work):
    edit(work, "pkg/core.py", "def inner(x):\n    return x + 5\n", "def renamed(x):\n    return x + 5\n\n\ninner = renamed\n")
    result = run(work)
    only_ran(result, "test_rename.py::test_outer")
    assert result.why == "1 changed"


def test_changing_a_table_a_test_reads_reruns_only_that_test(work):
    edit(work, "pkg/core.py", 'TABLE = {"a": 1}', 'TABLE = {"a": 1, "z": 0}')
    only_ran(run(work), "test_table.py::test_table")


def test_changing_an_unrelated_table_keeps_the_test_cached(work):
    edit(work, "pkg/core.py", 'OTHER = {"b": 2}', 'OTHER = {"b": 2, "z": 0}')
    only_ran(run(work))


@pytest.mark.parametrize("module, filler, reader", [
    ("state_cache", "test_state_a_cache.py::test_fill_cache", "test_state_b_cache.py::test_hit_cache"),
    ("state_prop", "test_state_a_prop.py::test_fill_prop", "test_state_b_prop.py::test_hit_prop"),
    ("state_dict", "test_state_a_dict.py::test_fill_dict", "test_state_b_dict.py::test_hit_dict")])
def test_state_left_by_an_earlier_test_is_a_dependency_of_the_one_that_reads_it(work, module, filler, reader):
    edit(work, f"pkg/{module}.py", "    return x + 1\n", "    return 1 + x\n")
    result = run(work)
    only_ran(result, filler, reader)
    assert [result.status[name] for name in (filler, reader)] == ["PASSED", "PASSED"]


def test_editing_a_file_a_test_reads_reruns_it(work):
    (work.root / "sample_tests/data.txt").write_text("payload\n")     # same content: nothing changes
    only_ran(run(work))
    (work.root / "sample_tests/data.txt").write_text("other\n")
    result = run(work)
    assert ran_tests(result) == {"test_data.py::test_data"}
    assert result.status["test_data.py::test_data"] == "FAILED"


MIXED = {
    "pytest.ini": "[pytest]\n",
    "sample_tests/test_mixed.py": '''\
import random
import subprocess
import sys


def test_ok():
    assert 1 + 1 == 2


def test_fail():
    assert 1 + 1 == 3


def test_subprocess():
    subprocess.run([sys.executable, "-c", "pass"], check=True)


def test_unseeded():
    random.random()


def test_seeded():
    random.seed(0)
    random.random()
''',
}


def test_failures_and_untrackable_tests_always_run(tmp_path):
    project = fresh(tmp_path, MIXED)
    first = run(project)
    assert (first.ran, first.cached, first.why) == (5, 0, "5 no record")
    second = run(project)
    assert ran_tests(second) == {f"test_mixed.py::test_{n}" for n in ("fail", "subprocess", "unseeded")}
    assert (second.ran, second.cached, second.why) == (3, 2, "2 untrackable, 1 failed")
    assert second.status["test_mixed.py::test_fail"] == "FAILED"
    untrackable = next(line for line in second.out.splitlines() if line.startswith("result cache: untrackable:"))
    assert sorted(untrackable.removeprefix("result cache: untrackable: ").split(", ")) == [
        "1 draws from the unseeded global random state", "1 runs a subprocess"]
    edit(project, "sample_tests/test_mixed.py", "1 + 1 == 3", "1 + 1 == 2")
    third = run(project)
    assert (third.ran, third.cached, third.why) == (3, 2, "2 untrackable, 1 changed")
    assert ran_tests(third) == ran_tests(second)
    assert third.status["test_mixed.py::test_fail"] == "PASSED"
    fourth = run(project)
    assert (fourth.ran, fourth.cached, fourth.why) == (2, 3, "2 untrackable")
    assert fourth.status["test_mixed.py::test_fail"] == "CACHED"
    assert fourth.status["test_mixed.py::test_seeded"] == "CACHED"


def test_no_result_cache_runs_everything(work):
    result = run(work, "--no-result-cache")
    assert (result.ran, result.cached, result.why) == (len(TESTS), 0, f"{len(TESTS)} --no-result-cache")
    assert set(result.status.values()) == {"PASSED"}


def test_without_a_store_every_test_runs_loudly(work):
    result = run(work, store=False)
    assert "RESULT CACHE: no store" in result.out
    assert (result.ran, result.cached, result.why) == (len(TESTS), 0, f"{len(TESTS)} no record")


def test_verify_hits_runs_the_reusable_tests_for_real(work):
    edit(work, "pkg/core.py", "    return x - 1\n", "    return -1 + x\n")
    result = run(work, "--result-cache-verify", "hits")
    assert (result.ran, result.cached) == (0, len(TESTS))
    assert set(result.status) == set(TESTS)
    assert set(result.status.values()) == {"PASSED"}
    assert "result cache verify: 0 hidden failures" in result.out


def test_verify_detects_a_record_missing_a_dependency(work):
    edit(work, "pkg/core.py", "    return helper(x) * 2\n", "    return helper(x) * 3\n")
    broken = "sample_tests/test_calls.py::test_used"
    blob = max(work.store.glob("test-results/*/*.npz"), key=lambda path: path.stat().st_mtime)
    segments = result_cache.load(blob.read_bytes())
    for segment in segments:
        if broken in segment.nodeids:
            segment.bits[segment.nodeids.index(broken)] = np.zeros(segment.bits.shape[1], dtype=np.uint8)
    blob.write_bytes(result_cache.dump({}, segments))
    result = run(work, "--result-cache-verify", "hits")
    assert result.status["test_calls.py::test_used"] == "FAILED"
    assert "result cache verify: 1 hidden failures" in result.out
    assert f"  HIDDEN {broken}" in result.out
    assert result.out.count("HIDDEN") == 1


# ---- tests.source_index
SOURCE = '''\
"""Doc."""
import os

LIMIT = 3
TABLE = {"a": LIMIT}


def top(x, scale=2):
    def inner(y):
        return y
    return inner(x) * scale


class Model:
    def forward(self, x):
        return x + 1

    def step(self):
        return 2
'''


def indexed(tmp_path: Path, source: str) -> source_index.Index:
    (tmp_path / "mod.py").write_text(source)
    return source_index.index(tmp_path / "mod.py", tmp_path)


def line_of(text: str) -> int:
    return SOURCE.splitlines().index(text) + 1


def test_units_are_top_level_functions_and_methods_by_qualified_name(tmp_path):
    found = indexed(tmp_path, SOURCE)
    assert set(found.units) == {"top", "Model.forward", "Model.step"}
    assert found.enclosing["Model.forward"] == {"Model"}


def test_locate_maps_a_line_to_its_unit_or_binding(tmp_path):
    found = indexed(tmp_path, SOURCE)
    assert found.locate(line_of("        return x + 1")) == ("u", "Model.forward")
    assert found.locate(line_of("        return y")) == ("u", "top")
    assert found.locate(line_of('TABLE = {"a": LIMIT}')) == ("b", frozenset({"TABLE"}))
    assert found.locate(len(SOURCE.splitlines()) + 5) is None


def test_bindings_blank_unit_bodies_but_keep_signatures(tmp_path):
    before = indexed(tmp_path, SOURCE)
    body = indexed(tmp_path, SOURCE.replace("inner(x) * scale", "inner(x) * scale + 0").replace("x + 1", "1 + x"))
    assert body.units["top"].hash != before.units["top"].hash
    assert body.units["Model.forward"].hash != before.units["Model.forward"].hash
    assert body.bindings["top"].hash == before.bindings["top"].hash
    assert body.bindings["Model"].hash == before.bindings["Model"].hash
    default = indexed(tmp_path, SOURCE.replace("scale=2", "scale=3"))
    assert default.bindings["top"].hash != before.bindings["top"].hash
    assert default.bindings["Model"].hash == before.bindings["Model"].hash


def test_hashes_ignore_comments_and_position(tmp_path):
    before = indexed(tmp_path, SOURCE)
    moved = indexed(tmp_path, SOURCE.replace("LIMIT = 3\n", "# note\n\n\nLIMIT = 3  # three\n"))
    assert moved.units == before.units
    assert moved.bindings == before.bindings
    assert moved.effects == before.effects
