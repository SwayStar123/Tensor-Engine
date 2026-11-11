"""The test-result cache (`tests.result_cache`, `tests.result_record`, `tests.source_index`) on synthetic projects.

Each scenario runs pytest in a subprocess on a tiny project (modules at its root or in a package ``pkg``, tests in ``sample_tests``) rooted by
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

from tests import result_blob, source_index

REPO = Path(__file__).resolve().parent.parent
STATUS = re.compile(r"^(sample_tests/\S+::\S+) (PASSED|FAILED|CACHED)", re.MULTILINE)
SUMMARY = re.compile(r"^result cache: (\d+) ran, (\d+) cached \((.*)\)$", re.MULTILINE)
VERIFY = re.compile(r"^result cache verify: (\d+) would-be hits ran for real, (\d+) other tests ran \((.*)\)$",
                    re.MULTILINE)

FILES = {
    "pytest.ini": "[pytest]\n",
    "calc.py": '''\
def helper(x):
    return x + 1


def used(x):
    return helper(x) * 2


def unused(x):
    return x - 1
''',
    "tabs.py": 'TABLE = {"a": 1}\n',
    "others.py": 'OTHER = {"b": 2}\n',
    "renamer.py": '''\
def inner(x):
    return x + 5


def outer(x):
    return inner(x) * 2
''',
    "state_cache.py": '''\
import functools


def compute(x):
    return x + 1


@functools.cache
def f(x):
    return compute(x)
''',
    "state_prop.py": '''\
import functools


def compute(x):
    return x + 1


class Box:
    @functools.cached_property
    def value(self):
        return compute(7)


BOX = Box()
''',
    "state_dict.py": '''\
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
import calc


def test_plain():
    assert 1 + 1 == 2


def test_used():
    assert calc.used(1) == 4


def test_helper():
    assert calc.helper(1) == 2
''',
    "sample_tests/test_data.py": '''\
from pathlib import Path


def test_data():
    assert (Path(__file__).parent / "data.txt").read_text() == "payload\\n"
''',
    "sample_tests/test_other.py": '''\
from others import OTHER


def test_other():
    assert OTHER["b"] == 2
''',
    "sample_tests/test_rename.py": '''\
import renamer


def test_outer():
    assert renamer.outer(1) == 12
''',
    "sample_tests/test_state_a_cache.py": '''\
import state_cache


def test_fill_cache():
    assert state_cache.f(1) == 2
''',
    "sample_tests/test_state_a_prop.py": '''\
import state_prop


def test_fill_prop():
    assert state_prop.BOX.value == 8
''',
    "sample_tests/test_state_a_dict.py": '''\
import state_dict


def test_fill_dict():
    state_dict.fill()
''',
    "sample_tests/test_state_b_cache.py": '''\
import state_cache


def test_hit_cache():
    assert state_cache.f(1) == 2
''',
    "sample_tests/test_state_b_prop.py": '''\
import state_prop


def test_hit_prop():
    assert state_prop.BOX.value == 8
''',
    "sample_tests/test_state_b_dict.py": '''\
import state_dict


def test_hit_dict():
    assert state_dict.read() == 3
''',
    "sample_tests/test_table.py": '''\
from tabs import TABLE


def test_table():
    assert TABLE["a"] == 1
''',
}
TESTS = {"test_calls.py::test_plain", "test_calls.py::test_used", "test_calls.py::test_helper",
         "test_data.py::test_data", "test_other.py::test_other", "test_rename.py::test_outer",
         "test_state_a_cache.py::test_fill_cache", "test_state_a_prop.py::test_fill_prop",
         "test_state_a_dict.py::test_fill_dict", "test_state_b_cache.py::test_hit_cache",
         "test_state_b_prop.py::test_hit_prop", "test_state_b_dict.py::test_hit_dict", "test_table.py::test_table"}
CALLS = {"test_calls.py::test_plain", "test_calls.py::test_used", "test_calls.py::test_helper"}


class Project(NamedTuple):
    root: Path
    store: Path


class Run(NamedTuple):
    """``ran`` / ``cached`` of the summary line (a verify run: the other tests / the would-be hits run for real)."""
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


def run(project: Project, *args: str, env: dict | None = None, store: bool = True, plain: bool = False) -> Run:
    """One pytest run on the project; ``plain``: a run without the cache (no summary line, ran = all)."""
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("R2_", "PYTEST_", "RESULT_CACHE")) and k != "COVERAGE_PROCESS_START"}
    base |= {"PYTHONPATH": f"{REPO}{os.pathsep}{project.root}", "RESULT_CACHE_ROOT": str(project.root),
             "PYTHONDONTWRITEBYTECODE": "1"} | (env or {})
    if store:
        base["RESULT_CACHE_STORE"] = str(project.store)
    done = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "-p", "no:randomly",
                           "-p", "tests.result_cache", "--basetemp", str(project.root.parent / "bt"), *args,
                           "sample_tests"], cwd=project.root, env=base, capture_output=True, text=True, check=False)
    out = done.stdout + done.stderr
    status = {name.removeprefix("sample_tests/"): word for name, word in STATUS.findall(out)}
    if plain:
        assert not SUMMARY.search(out) and not VERIFY.search(out), out
        return Run(len(status), 0, "", status, out)
    if found := VERIFY.search(out):
        return Run(int(found[2]), int(found[1]), found[3], status, out)
    found = SUMMARY.search(out)
    assert found, out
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
    shutil.copytree(baseline.root, root, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(baseline.store, store)
    return Project(root, store)


def only_ran(result: Run, ran: set) -> None:
    """Exactly the tests ``ran`` ran again, every other test was reused."""
    assert ran_tests(result) == ran
    assert (result.ran, result.cached) == (len(ran), len(TESTS) - len(ran))
    assert result.status.keys() == TESTS


def test_unchanged_project_reuses_every_pass(work):
    result = run(work)
    assert (result.ran, result.cached, result.why) == (0, len(TESTS), "no misses")
    assert set(result.status.values()) == {"CACHED"}
    assert f"{len(TESTS)} cached" in final_line(result)


def test_editing_an_executed_function_reruns_its_tests_and_their_files(work):
    edit(work, "calc.py", "    return x + 1\n", "    return 1 + x\n")
    result = run(work)
    only_ran(result, CALLS)     # test_plain never ran `helper`, but a file is reused whole or not at all
    assert result.why == "2 changed, 1 another test of its file runs"
    assert "result cache: changed: 2 calc.py" in result.out


def test_a_test_file_is_reused_whole_or_not_at_all(work):
    edit(work, "calc.py", "    return helper(x) * 2\n", "    return 2 * helper(x)\n")
    result = run(work)
    only_ran(result, CALLS)     # only test_used ran `used`; the other two are hits whose file must run
    assert result.why == "2 another test of its file runs, 1 changed"


def test_editing_an_unexecuted_function_keeps_everything_cached(work):
    edit(work, "calc.py", "    return x - 1\n", "    return -1 + x\n")
    only_ran(run(work), set())


def test_comments_and_blank_lines_keep_everything_cached(work):
    edit(work, "calc.py", "def helper(x):\n    return x + 1\n",
         "# a comment\n\n\n\ndef helper(x):\n    # inside\n\n    return x + 1  # trailing\n")
    only_ran(run(work), set())


def test_moving_a_function_reruns_the_tests_that_touch_its_module(work):
    edit(work, "calc.py", "def helper(x):\n    return x + 1\n\n\n", "")
    path = work.root / "calc.py"
    path.write_text(path.read_text() + "\n\ndef helper(x):\n    return x + 1\n")
    result = run(work)
    only_ran(result, CALLS)     # a touched module's skeleton is hashed in statement order
    assert result.why == "3 changed"


def test_adding_a_function_to_an_imported_module_reruns_the_importing_tests(work):
    path = work.root / "calc.py"
    path.write_text(path.read_text() + "\n\ndef extra(x):\n    return x\n")
    result = run(work)
    only_ran(result, CALLS)      # a module a test touches brings its whole import-time part
    assert result.why == "3 changed"


def test_renaming_a_function_reruns_the_tests_that_touch_its_module(work):
    edit(work, "renamer.py", "def inner(x):\n    return x + 5\n", "def renamed(x):\n    return x + 5\n\n\ninner = renamed\n")
    result = run(work)
    only_ran(result, {"test_rename.py::test_outer"})
    assert result.why == "1 changed"


def test_changing_a_table_reruns_the_tests_that_touch_its_module_only(work):
    edit(work, "tabs.py", '"a": 1', '"a": 1, "z": 0')
    only_ran(run(work), {"test_table.py::test_table"})
    edit(work, "others.py", '"b": 2', '"b": 2, "z": 0')
    # test_table ran after reused files of this serial run, so its new record was not stored: it runs again
    assert ran_tests(run(work)) == {"test_other.py::test_other", "test_table.py::test_table"}


@pytest.mark.parametrize("module, filler, reader", [
    ("state_cache", "test_state_a_cache.py::test_fill_cache", "test_state_b_cache.py::test_hit_cache"),
    ("state_prop", "test_state_a_prop.py::test_fill_prop", "test_state_b_prop.py::test_hit_prop"),
    ("state_dict", "test_state_a_dict.py::test_fill_dict", "test_state_b_dict.py::test_hit_dict")])
def test_state_left_by_an_earlier_test_is_a_dependency_of_the_one_that_reads_it(work, module, filler, reader):
    edit(work, f"{module}.py", "    return x + 1\n", "    return 1 + x\n")
    result = run(work)
    only_ran(result, {filler, reader})
    assert [result.status[name] for name in (filler, reader)] == ["PASSED", "PASSED"]


def test_editing_a_file_a_test_reads_reruns_it(work):
    (work.root / "sample_tests/data.txt").write_text("payload\n")     # same content: nothing changes
    only_ran(run(work), set())
    (work.root / "sample_tests/data.txt").write_text("other\n")
    result = run(work)
    assert ran_tests(result) == {"test_data.py::test_data"}
    assert result.status["test_data.py::test_data"] == "FAILED"


MIXED = {     # one file each: within a file, every test after one that runs runs too
    "pytest.ini": "[pytest]\n",
    "sample_tests/test_ok.py": "import random\n\n\ndef test_ok():\n    assert 1 + 1 == 2\n\n\n"
                               "def test_seeded():\n    random.seed(0)\n    random.random()\n",
    "sample_tests/test_fail.py": "def test_fail():\n    assert 1 + 1 == 3\n",
    "sample_tests/test_subprocess.py": "import subprocess\nimport sys\n\n\ndef test_subprocess():\n"
                                       "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n",
    "sample_tests/test_unseeded.py": "import random\n\n\ndef test_unseeded():\n    random.random()\n",
}


def test_failures_and_untrackable_tests_always_run(tmp_path):
    project = fresh(tmp_path, MIXED)
    first = run(project)
    assert (first.ran, first.cached, first.why) == (5, 0, "5 no record")
    second = run(project)
    always = {f"test_{n}.py::test_{n}" for n in ("fail", "subprocess", "unseeded")}
    assert ran_tests(second) == always
    assert (second.ran, second.cached, second.why) == (3, 2, "2 untrackable, 1 failed")
    assert second.status["test_fail.py::test_fail"] == "FAILED"
    untrackable = next(line for line in second.out.splitlines() if line.startswith("result cache: untrackable:"))
    assert sorted(untrackable.removeprefix("result cache: untrackable: ").split(", ")) == [
        "1 draws from an unseeded global generator", "1 runs a subprocess"]
    edit(project, "sample_tests/test_fail.py", "1 + 1 == 3", "1 + 1 == 2")
    third = run(project)
    assert (third.ran, third.cached, third.why) == (3, 2, "2 untrackable, 1 changed")
    assert third.status["test_fail.py::test_fail"] == "PASSED"
    fourth = run(project)
    assert (fourth.ran, fourth.cached, fourth.why) == (2, 3, "2 untrackable")
    assert fourth.status["test_fail.py::test_fail"] == "CACHED"


def test_no_result_cache_is_a_plain_run_that_stores_nothing(work):
    blobs = sorted(work.store.rglob("*.npz"))
    result = run(work, "--no-result-cache", plain=True)
    assert "result cache: off (a plain run)" in result.out
    assert (result.ran, result.cached) == (len(TESTS), 0)
    assert set(result.status.values()) == {"PASSED"}
    assert sorted(work.store.rglob("*.npz")) == blobs


def test_without_a_store_every_test_runs_loudly(work):
    result = run(work, store=False)
    assert "RESULT CACHE: no store" in result.out
    assert (result.ran, result.cached, result.why) == (len(TESTS), 0, f"{len(TESTS)} no record")


def test_verify_hits_runs_the_reusable_tests_for_real(work):
    edit(work, "calc.py", "    return x - 1\n", "    return -1 + x\n")
    result = run(work, "--result-cache-verify", "hits")
    assert (result.cached, result.ran, result.why) == (len(TESTS), 0, "none")
    assert result.status.keys() == TESTS
    assert set(result.status.values()) == {"PASSED"}
    assert "result cache verify: 0 hidden failures" in result.out


def test_verify_detects_a_record_missing_a_dependency(work):
    edit(work, "calc.py", "    return helper(x) * 2\n", "    return helper(x) * 3\n")
    broken = "sample_tests/test_calls.py::test_used"
    blob = max(work.store.glob("test-results/*/*.npz"), key=lambda path: path.stat().st_mtime)
    segments = result_blob.load(blob.read_bytes())
    for segment in segments:
        if broken in segment.nodeids:
            segment.bits[segment.nodeids.index(broken)] = np.zeros(segment.bits.shape[1], dtype=np.uint8)
    blob.write_bytes(result_blob.dump({}, segments))
    result = run(work, "--result-cache-verify", "hits")
    assert result.status["test_calls.py::test_used"] == "FAILED"
    assert "result cache verify: 1 hidden failures" in result.out
    assert f"  HIDDEN {broken}" in result.out
    assert result.out.count("HIDDEN") == 1


# ---- regressions: each edit must rerun the test (a recorder missing the named dependency kept it cached)
PKG = {"pytest.ini": "[pytest]\n", "pkg/__init__.py": ""}
CASES = {
    # a name looked up dynamically (getattr) in a module the test touches
    "dynamic lookup": (
        {"pkg/data.py": "LIMIT = 3\n", "sample_tests/test_a.py": '''\
from pkg import data


def test_x():
    assert getattr(data, "limit".upper()) > 0
'''}, "pkg/data.py", "= 3", "= 4", {"test_a.py::test_x"}),
    # a module-level statement of a test module that builds the test (`test_x = make(3)`)
    "generated test": (
        {"pkg/make.py": '''\
def make(n):
    def check():
        assert n > 0
    return check
''', "sample_tests/test_b.py": "from pkg.make import make\n\ntest_x = make(3)\n"},
        "sample_tests/test_b.py", "make(3)", "make(4)", {"test_b.py::test_x"}),
    # a module-level pytestmark changes what the test does
    "pytestmark": (
        {"sample_tests/test_c.py": '''\
import warnings

import pytest

pytestmark = pytest.mark.filterwarnings("ignore")


def test_x():
    warnings.warn("careful")
'''}, "sample_tests/test_c.py", '"ignore"', '"error"', {"test_c.py::test_x"}),
    # a registry filled by a module the package `__init__` imports for its side effect
    "registry": (
        {"pkg/__init__.py": "from pkg import reg, ops\n", "pkg/reg.py": "REGISTRY = {}\n",
         "pkg/ops.py": 'from pkg import reg\n\nreg.REGISTRY["x"] = 3\n', "sample_tests/test_d.py": '''\
from pkg.reg import REGISTRY


def test_x():
    assert REGISTRY["x"] > 0
'''}, "pkg/ops.py", "= 3", "= 4", {"test_d.py::test_x"}),
    # an instance attribute memoised by one test of a module-scoped fixture value and read by the next
    "instance memo": (
        {"pkg/memo.py": '''\
def compute():
    return 1 + 2


class Holder:
    def fill(self):
        self._v = compute()
''', "sample_tests/test_e.py": '''\
import pytest

from pkg.memo import Holder


@pytest.fixture(scope="module")
def holder():
    return Holder()


def test_a(holder):
    holder.fill()


def test_b(holder):
    assert holder._v == 3
'''}, "pkg/memo.py", "1 + 2", "2 + 1", {"test_e.py::test_a", "test_e.py::test_b"}),
    # a container nested in a module global, filled by a test of one file and read by a test of another
    "nested container": (
        {"pkg/nested.py": 'STORE = {"k": []}\n\n\ndef compute():\n    return 1 + 2\n',
         "sample_tests/test_a_fill.py": '''\
from pkg.nested import STORE, compute


def test_fill():
    STORE["k"].append(compute())
''', "sample_tests/test_b_read.py": '''\
from pkg.nested import STORE


def test_read():
    assert STORE["k"] == [3]
'''}, "pkg/nested.py", "1 + 2", "2 + 1", {"test_a_fill.py::test_fill", "test_b_read.py::test_read"}),
    # the environment a test leaves, read by a test of another file
    "leaked environment": (
        {"sample_tests/test_a_leak.py": '''\
import os

import pytest


@pytest.fixture(scope="module")
def mode():
    return 1


def test_set(mode):
    os.environ["MODE"] = "x"
''', "sample_tests/test_b_read.py": '''\
import os


def test_read():
    assert os.environ["MODE"] in ("x", "y")
'''}, "sample_tests/test_a_leak.py", '= "x"', '= "y"', {"test_a_leak.py::test_set", "test_b_read.py::test_read"}),
    # the environment a conftest sets when pytest is configured
    "conftest environment": (
        {"sample_tests/conftest.py": 'import os\n\n\ndef pytest_configure(config):\n    os.environ["MODE"] = "x"\n',
         "sample_tests/test_h.py": 'import os\n\n\ndef test_x():\n    assert os.environ["MODE"] in ("x", "y")\n'},
        "sample_tests/conftest.py", '= "x"', '= "y"', {"test_h.py::test_x"}),
    # a file written under the run's temporary directory by one test and read by another
    "temporary file": (
        {"pkg/writer.py": 'def content():\n    return "a"\n', "sample_tests/test_a_write.py": '''\
from pkg.writer import content


def test_write(tmp_path_factory):
    (tmp_path_factory.getbasetemp() / "h.txt").write_text(content())
''', "sample_tests/test_b_read.py": '''\
def test_read(tmp_path_factory):
    assert (tmp_path_factory.getbasetemp() / "h.txt").read_text() in ("a", "b")
'''}, "pkg/writer.py", '"a"', '"b"', {"test_a_write.py::test_write", "test_b_read.py::test_read"}),
    # a module global rebound by a test of one file (a scalar) and read by a test of another
    "scalar rebinding": (
        {"pkg/cfg.py": 'MODE = "a"\nOPTS = {"k": 1}\n',
         "sample_tests/test_a_set.py": 'from pkg import cfg\n\n\ndef test_set():\n    cfg.MODE = "b"\n',
         "sample_tests/test_b_read.py": 'from pkg import cfg\n\n\ndef test_read():\n    assert cfg.MODE in ("a", "b", "c")\n'},
        "sample_tests/test_a_set.py", '"b"', '"c"', {"test_a_set.py::test_set", "test_b_read.py::test_read"}),
    # a value of a module-level dict replaced by a test (the length is unchanged)
    "dict value": (
        {"pkg/cfg.py": 'MODE = "a"\nOPTS = {"k": 1}\n',
         "sample_tests/test_a_set.py": 'from pkg import cfg\n\n\ndef test_set():\n    cfg.OPTS["k"] = 2\n',
         "sample_tests/test_b_read.py": 'from pkg import cfg\n\n\ndef test_read():\n    assert cfg.OPTS["k"] in (1, 2, 3)\n'},
        "sample_tests/test_a_set.py", "= 2", "= 3", {"test_a_set.py::test_set", "test_b_read.py::test_read"}),
    # a session fixture value mutated by a test of one file and read by a test of another
    "session fixture": (
        {"sample_tests/conftest.py": 'import pytest\n\n\n@pytest.fixture(scope="session")\ndef box():\n    return {}\n',
         "sample_tests/test_a_set.py": 'def test_set(box):\n    box["v"] = 1\n',
         "sample_tests/test_b_read.py": 'def test_read(box):\n    assert box["v"] in (1, 2)\n'},
        "sample_tests/test_a_set.py", "= 1", "= 2", {"test_a_set.py::test_set", "test_b_read.py::test_read"}),
    # a package data file read through pkgutil.get_data
    "package data": (
        {"pkg/data.txt": "x\n", "sample_tests/test_p.py": '''\
import pkgutil


def test_x():
    assert pkgutil.get_data("pkg", "data.txt") in (b"x\\n", b"y\\n")
'''}, "pkg/data.txt", "x", "y", {"test_p.py::test_x"}),
    # a file's size (stat) read by a test; the file grows
    "file size": (
        {"sample_tests/size.txt": "ab\n", "sample_tests/test_f.py": '''\
from pathlib import Path


def test_x():
    assert (Path(__file__).parent / "size.txt").stat().st_size > 0
'''}, "sample_tests/size.txt", "ab", "abc", {"test_f.py::test_x"}),
    # a module reloaded by one test (its import-time read of a file) and read by a test of another file
    "reload": (
        {"pkg/data.txt": "x\n", "pkg/m.py": '''\
from pathlib import Path


def _load():
    return (Path(__file__).parent / "data.txt").read_text()


TABLE = (_load(),)
''', "sample_tests/test_a_reload.py": "import importlib\n\nfrom pkg import m\n\n\ndef test_a():\n    importlib.reload(m)\n",
         "sample_tests/test_b_read.py": 'from pkg import m\n\n\ndef test_t():\n    assert m.TABLE[0] in ("x\\n", "y\\n")\n'},
        "pkg/data.txt", "x", "y", {"test_a_reload.py::test_a", "test_b_read.py::test_t"}),
    # a nested dict item set by a test (the top-level fingerprint of the container does not change)
    "nested dict": (
        {"pkg/nested3.py": 'STORE = {"k": {"x": 0}}\n',
         "sample_tests/test_a_fill.py": 'from pkg.nested3 import STORE\n\n\ndef test_fill():\n    STORE["k"]["x"] = 1\n',
         "sample_tests/test_b_read.py": 'from pkg.nested3 import STORE\n\n\ndef test_read():\n    assert STORE["k"]["x"] in (1, 2)\n'},
        "sample_tests/test_a_fill.py", "= 1", "= 2", {"test_a_fill.py::test_fill", "test_b_read.py::test_read"}),
    # a tensor changed in place (same object, same shape)
    "tensor in place": (
        {"pkg/tens.py": "import torch\n\nT = torch.zeros(2)\n",
         "sample_tests/test_a_fill.py": "from pkg import tens\n\n\ndef test_fill():\n    tens.T.add_(1)\n",
         "sample_tests/test_b_read.py": "from pkg import tens\n\n\ndef test_read():\n    assert tens.T[0].item() in (1.0, 2.0)\n"},
        "sample_tests/test_a_fill.py", "add_(1)", "add_(2)", {"test_a_fill.py::test_fill", "test_b_read.py::test_read"}),
    # a numpy array changed in place (same object, same shape)
    "array in place": (
        {"pkg/arr.py": "import numpy as np\n\nARR = np.zeros(2)\n",
         "sample_tests/test_a_fill.py": "from pkg import arr\n\n\ndef test_fill():\n    arr.ARR += 1\n",
         "sample_tests/test_b_read.py": "from pkg import arr\n\n\ndef test_read():\n    assert arr.ARR[0] in (1.0, 2.0)\n"},
        "sample_tests/test_a_fill.py", "+= 1", "+= 2", {"test_a_fill.py::test_fill", "test_b_read.py::test_read"}),
}


@pytest.mark.parametrize("files, name, old, new, expected", CASES.values(), ids=CASES)
def test_an_edit_reruns_the_test_that_depends_on_it(tmp_path, files, name, old, new, expected):
    project = fresh(tmp_path, PKG | files)
    first = run(project)
    assert first.why == f"{len(first.status)} no record"
    edit(project, name, old, new)
    second = run(project)
    assert (ran_tests(second), second.ran) == (expected, len(expected))
    # each reran because a dependency changed, or (within its file) a test before it reran
    assert {reason.split(" ", 1)[1] for reason in second.why.split(", ")} <= {"changed", "an earlier test of its file ran"}
    assert second.cached == len(first.status) - len(expected)


STRICT = {"pytest.ini": "[pytest]\n", "sample_tests/test_i.py": '''\
import os


def test_x():
    assert os.environ.get("STRICT") in (None, "1")
'''}


def test_a_variable_a_test_read_changing_reruns_it(tmp_path):
    project = fresh(tmp_path, STRICT)
    assert run(project).why == "1 no record"
    again = run(project)
    assert (again.ran, again.cached) == (0, 1)
    strict = run(project, env={"STRICT": "1"})
    assert (strict.ran, strict.cached, strict.why) == (1, 0, "1 changed")


WARNS = {"pytest.ini": "[pytest]\n", "sample_tests/test_j.py": '''\
import warnings


def test_plain():
    assert 1 + 1 == 2


def test_warns():
    warnings.warn("old", DeprecationWarning)
'''}


def test_a_changed_pytest_option_is_a_new_environment(tmp_path):
    project = fresh(tmp_path, WARNS)
    assert run(project).why == "2 no record"
    again = run(project)
    assert (again.ran, again.cached) == (0, 2)
    strict = run(project, "-W", "error::DeprecationWarning")
    assert (strict.ran, strict.cached, strict.why) == (2, 0, "2 no record")
    assert strict.status == {"test_j.py::test_plain": "PASSED", "test_j.py::test_warns": "FAILED"}


def test_an_interrupted_session_stores_nothing(tmp_path):
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_k.py": '''\
def test_ok():
    assert 1 + 1 == 2


def test_interrupt():
    raise KeyboardInterrupt
'''})
    for _ in range(2):
        result = run(project)
        assert result.status == {"test_k.py::test_ok": "PASSED"}
        assert (result.ran, result.cached, result.why) == (2, 0, "2 no record")
        assert not list(project.store.rglob("*.npz"))


def test_a_conftest_of_constants_and_a_session_fixture_requested_late_do_not_crash(tmp_path):
    project = fresh(tmp_path, PKG | {"pkg/consts.py": "A = 1\n", "sample_tests/conftest.py": '''\
import pytest

X = 1


@pytest.fixture(scope="session")
def sess():
    return 1
''', "sample_tests/test_m.py": '''\
def test_a(request):
    import pkg.consts
    assert request.getfixturevalue("sess") == pkg.consts.A
'''})
    first = run(project)
    assert first.status == {"test_m.py::test_a": "PASSED"}
    assert "INTERNALERROR" not in first.out
    again = run(project)
    assert (again.ran, again.cached) == (0, 1)


def test_a_conftest_holding_only_a_constant_does_not_crash(tmp_path):
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/conftest.py": "X = 1\n",
                               "sample_tests/test_m.py": "def test_a():\n    assert 1 + 1 == 2\n"})
    first = run(project)
    assert first.status == {"test_m.py::test_a": "PASSED"}
    assert "INTERNALERROR" not in first.out
    again = run(project)
    assert (again.ran, again.cached) == (0, 1)


def test_an_unseeded_random_generator_is_untrackable(tmp_path):
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_n.py": '''\
import random


def test_seeded():
    random.Random(0).random()


def test_unseeded():
    random.Random().random()
'''})
    assert run(project).why == "2 no record"
    second = run(project)
    assert (second.ran, second.cached, second.why) == (2, 0, "1 another test of its file runs, 1 untrackable")
    assert second.status == {"test_n.py::test_seeded": "PASSED", "test_n.py::test_unseeded": "PASSED"}
    assert "result cache: untrackable: 1 draws unseeded randomness" in second.out


SELECT = {"pytest.ini": "[pytest]\n", "pkg/__init__.py": "", "pkg/m.py": "X = 0\n", "sample_tests/test_sel.py": '''\
from pkg import m


def test_a():
    m.X = 1


def test_t():
    assert m.X in (0, 1)
'''}


def test_a_selection_that_changes_the_tests_before_it_is_a_new_start(tmp_path):
    # guards: a pass recorded with other tests of its file before it (or none) is reused only after the same ones
    project = fresh(tmp_path, SELECT)
    alone = run(project, "-k", "test_t")
    assert (alone.ran, alone.cached, alone.why) == (1, 0, "1 no record")
    full = run(project)
    assert (full.ran, full.cached, full.why) == (2, 0, "1 no record, 1 start differs")
    assert set(full.status.values()) == {"PASSED"}
    again = run(project)
    assert (again.ran, again.cached) == (0, 2)
    selected = run(project, "-k", "test_t")
    assert (selected.ran, selected.cached, selected.why) == (1, 0, "1 start differs")
    assert selected.status == {"test_sel.py::test_t": "PASSED"}


def test_a_hook_adding_a_marker_reruns_the_test(tmp_path):
    # guards: markers (a conftest hook may add xfail, skip, ...) are part of what a pass was recorded with
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/conftest.py": '''\
import pytest

XFAIL = []


def pytest_collection_modifyitems(items):
    for item in items:
        if item.name in XFAIL:
            item.add_marker(pytest.mark.xfail(strict=True))
''', "sample_tests/test_h.py": "def test_x():\n    assert 1 + 1 == 2\n"})
    assert run(project).why == "1 no record"
    edit(project, "sample_tests/conftest.py", "XFAIL = []", 'XFAIL = ["test_x"]')
    result = run(project)
    assert (result.ran, result.cached, result.why) == (1, 0, "1 changed")   # the hook's frame is a dependency
    assert result.status == {"test_h.py::test_x": "FAILED"}      # the strict xfail of a passing test


def test_a_pytest_run_started_by_a_test_is_a_plain_run(tmp_path):
    # guards: a nested run inherits the environment but must neither record nor reuse
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_n.py": '''\
import subprocess
import sys


def test_x(tmp_path):
    (tmp_path / "test_inner.py").write_text("def test_i():\\n    pass\\n")
    out = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "tests.result_cache",
                          str(tmp_path / "test_inner.py")], capture_output=True, text=True, cwd=tmp_path).stdout
    assert "result cache: off (a plain run)" in out
    assert "1 passed" in out
'''})
    result = run(project)
    assert (result.ran, result.cached, result.why) == (1, 0, "1 no record")
    assert result.status == {"test_n.py::test_x": "PASSED"}


def test_secrets_and_the_formatted_clock_are_untrackable(tmp_path):
    # guards: randomness from the operating system and a clock read without a time argument
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n",
                               "sample_tests/test_s.py": "import secrets\n\n\ndef test_s():\n    secrets.token_hex()\n",
                               "sample_tests/test_t.py": 'import time\n\n\ndef test_t():\n    time.strftime("%H")\n'})
    assert run(project).why == "2 no record"
    second = run(project)
    assert (second.ran, second.cached, second.why) == (2, 0, "2 untrackable")
    assert set(second.status.values()) == {"PASSED"}


def test_an_untrackable_record_vetoes_the_older_pass_after_a_revert(tmp_path):
    # guards: reverting the edit that made a test untrackable must not revive the older pass on identical sources
    plain = {"pytest.ini": "[pytest]\n", "sample_tests/test_w.py": "def test_w():\n    assert 1 + 1 == 2\n",
             "sample_tests/test_v.py": "def test_v():\n    assert 1 + 1 == 2\n"}
    project = fresh(tmp_path, plain)
    assert run(project).why == "2 no record"
    edit(project, "sample_tests/test_v.py", "    assert", "    import random\n    random.random()\n    assert")
    drawn = run(project)
    assert (drawn.ran, drawn.cached, drawn.why) == (1, 1, "1 changed")
    (project.root / "sample_tests/test_v.py").write_text(plain["sample_tests/test_v.py"])
    reverted = run(project)
    assert (reverted.ran, reverted.cached, reverted.why) == (1, 1, "1 untrackable")
    assert reverted.status == {"test_v.py::test_v": "PASSED", "test_w.py::test_w": "CACHED"}


# ---- regressions of the independent review (each fails on the head it reviewed, a0a4812)
def test_a_cached_run_runs_the_tests_before_a_changed_one(tmp_path):
    # guards review 1: a changed test needs the state the earlier tests of its file leave, so they run too
    project = fresh(tmp_path, PKG | {"pkg/s.py": "STATE = 0\n", "sample_tests/test_f1.py": '''\
from pkg import s


def test_a():
    s.STATE = 1


def test_b():
    assert s.STATE == 1
'''})
    assert run(project).why == "2 no record"
    edit(project, "sample_tests/test_f1.py", "== 1", "== 0")
    result = run(project)
    assert (result.ran, result.cached, result.why) == (2, 0, "1 another test of its file runs, 1 changed")
    assert result.status == {"test_f1.py::test_a": "PASSED", "test_f1.py::test_b": "FAILED"}
    assert run(project, "--no-result-cache", plain=True).status == result.status


def test_reordering_module_statements_reruns_the_tests_that_touch_the_module(tmp_path):
    # guards review 2: `A = 1; B = A; A = 2` and `A = 1; A = 2; B = A` bind the same names to different values
    project = fresh(tmp_path, PKG | {"pkg/order.py": "A = 1\nB = A\nA = 2\n", "sample_tests/test_o.py": '''\
from pkg import order


def test_b():
    assert order.B == 1
'''})
    assert run(project).why == "1 no record"
    edit(project, "pkg/order.py", "B = A\nA = 2\n", "A = 2\nB = A\n")
    result = run(project)
    assert (result.ran, result.cached, result.why) == (1, 0, "1 changed")
    assert result.status == {"test_o.py::test_b": "FAILED"}


def test_state_left_by_an_untrackable_test_makes_its_reader_untrackable(tmp_path):
    # guards review 4: a producer's flag (here a subprocess) reaches the test that reads what it left
    project = fresh(tmp_path, PKG | {"pkg/shared.py": 'VALUE = {"v": 0}\n', "sample_tests/test_a_prod.py": '''\
import subprocess
import sys

from pkg import shared


def test_prod():
    subprocess.run([sys.executable, "-c", "pass"], check=True)
    shared.VALUE["v"] = 1
''', "sample_tests/test_b_cons.py": '''\
from pkg import shared


def test_cons():
    assert shared.VALUE["v"] == 1
'''})
    assert run(project).why == "2 no record"
    second = run(project)
    assert (second.ran, second.cached, second.why) == (2, 0, "2 untrackable")
    assert set(second.status.values()) == {"PASSED"}


def test_a_generator_is_seeded_before_its_own_draws_only(tmp_path):
    # guards review 5: seeding python's generator does not validate an earlier draw from numpy's
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_flagged.py": '''\
import random

import numpy as np


def test_flagged():
    np.random.random()
    random.seed(0)
''', "sample_tests/test_clean.py": '''\
import random


def test_clean():
    random.seed(0)
    random.random()
'''})
    assert run(project).why == "2 no record"
    second = run(project)
    assert (second.ran, second.cached, second.why) == (1, 1, "1 untrackable")
    assert second.status == {"test_flagged.py::test_flagged": "PASSED", "test_clean.py::test_clean": "CACHED"}
    assert "result cache: untrackable: 1 draws from an unseeded global generator" in second.out


def test_a_credential_like_variable_is_a_keyed_input(tmp_path):
    # guards review 6: every variable is hashed (keyed, so a stored digest reveals nothing); a new value reruns
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_t.py": '''\
import os


def test_x():
    assert os.environ.get("TOKEN_LIMIT") in (None, "1", "2")
'''})
    assert run(project, env={"TOKEN_LIMIT": "1"}).why == "1 no record"
    assert run(project, env={"TOKEN_LIMIT": "1"}).why == "no misses"
    second = run(project, env={"TOKEN_LIMIT": "2"})
    assert (second.ran, second.cached, second.why) == (1, 0, "1 changed")


def test_a_hook_marker_from_a_variable_reruns_on_a_new_value(tmp_path):
    # guards review 7: a hook adding `data(expected=N)` from a variable: the hook frame and the variable are dependencies
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\nmarkers =\n    data: a datum\n",
                               "sample_tests/conftest.py": '''\
import os

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.data(expected=int(os.environ["DATA_N"])))


@pytest.fixture
def expected(request):
    return request.node.get_closest_marker("data").kwargs["expected"]
''', "sample_tests/test_d.py": "def test_x(expected):\n    assert expected in (1, 2)\n"})
    assert run(project, env={"DATA_N": "1"}).why == "1 no record"
    same = run(project, env={"DATA_N": "1"})
    assert (same.ran, same.cached) == (0, 1)
    changed = run(project, env={"DATA_N": "2"})
    assert (changed.ran, changed.cached, changed.why) == (1, 0, "1 changed")   # the variable the hook read
    assert changed.status == {"test_d.py::test_x": "PASSED"}


def test_reading_a_file_time_is_untrackable(tmp_path):
    # guards review 8: a stat time changes without the file's content, size or mode changing
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_m.py": '''\
from pathlib import Path


def test_x():
    assert Path(__file__).stat().st_mtime > 0
'''})
    assert run(project).why == "1 no record"
    second = run(project)
    assert (second.ran, second.cached, second.why) == (1, 0, "1 untrackable")
    assert "result cache: untrackable: 1 reads a file time" in second.out



def test_an_expected_failure_is_reused_and_a_skip_is_not(tmp_path):
    # an xfail that fails is an outcome like a pass; a skip may rest on what the record cannot see (a tool on PATH)
    project = fresh(tmp_path, {"pytest.ini": "[pytest]\n", "sample_tests/test_x.py": '''\
import pytest


@pytest.mark.xfail(strict=True)
def test_expected():
    assert 1 == 2


def test_plain():
    pass
''', "sample_tests/test_s.py": "import pytest\n\n\ndef test_skip():\n    pytest.skip('no tool')\n"})
    assert run(project).why == "3 no record"
    again = run(project)
    assert (again.ran, again.cached, again.why) == (1, 2, "1 no record")

# ---- reviews 3, 4 and 5: each case hid a plain failure behind a cached pass (`change` is made after the recording run)
def _utime(seconds):
    return lambda root, outside: os.utime(root / "sample_tests/data.txt", (seconds, seconds))


def _write_outside(text):
    return lambda root, outside: outside.write_text(text)


CYCLE = "import functools\n\n\n@functools.cache\ndef h():\n    return 1\n\n\n@functools.cache\ndef g():\n    return h() + 10\n"
HOOK = "def pytest_collection_modifyitems(items):\n    for item in items:\n        item.expected = 1\n"
FRACTION = """\
from fractions import Fraction

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.data(v=Fraction(1, 2)))
"""
STATE = {   # module state written through compute() by a test of one file, read by a test of another
    "class attribute": ("class C:\n    cache = {}\n", "st.C.cache['k'] = st.compute()", "C", "C.cache['k']"),
    "four levels deep": ("STORE = {'a': {'b': {'c': {'d': 0}}}}\n", "st.STORE['a']['b']['c']['d'] = st.compute()",
                         "STORE", "STORE['a']['b']['c']['d']"),
    "slots": ("class Box:\n    __slots__ = ('v',)\n\n\nBOX = Box()\n", "st.BOX.v = st.compute()", "BOX", "BOX.v"),
    "closure cell": ("def make():\n    box = []\n    return box.append, lambda: box\n\n\nADD, GET = make()\n",
                     "st.ADD(st.compute())", "GET", "GET()[0]"),
}
REVIEW3 = {
    # 1: a filler deferred while it closed (an lru cycle through a late module fixture) keeps its deferral
    "cycle": ({"cm.py": CYCLE, "sample_tests/test_t.py": """\
import pytest

import cm


@pytest.fixture
def early(request):
    cm.h()
    return request.getfixturevalue("late")


@pytest.fixture(scope="module")
def late():
    return cm.g()


def test_t(early):
    assert cm.g() == early
""", "sample_tests/test_u.py": "import cm\n\n\ndef test_u():\n    assert cm.g() == 11\n"},
        {"cm.py": CYCLE.replace("return 1\n", "return 2\n")}, set()),
    # 2: a cache filled by a frame that inherits a flag when it closes (a variable an untrackable test wrote)
    "flags through a cache": (
        {"cm.py": "import functools\nimport os\n\n\n@functools.cache\ndef f():\n    return os.environ['RESP']\n",
         "sample_tests/test_a.py": "import os\n\n\ndef test_a():\n    os.environ['RESP'] = open(OUTSIDE).read()\n",
         "sample_tests/test_b.py": "import cm\n\n\ndef test_b():\n    cm.f()\n",
         "sample_tests/test_c.py": "import cm\n\n\ndef test_c():\n    assert cm.f() == 'x'\n"},
        _write_outside("y"), {"test_c.py::test_c"}),
    # 3: a session fixture drawing from the unseeded global generator flags its readers
    "unseeded fixture": (
        {"sample_tests/conftest.py": "import random\n\nimport pytest\n\n\n@pytest.fixture(scope='session')\n"
                                     "def draw():\n    return random.random()\n",
         "sample_tests/test_1.py": "def test_1(draw):\n    pass\n",
         "sample_tests/test_2.py": "def test_2(draw):\n    assert 0 <= draw < 1\n"},
        {}, {"test_2.py::test_2"}),
    # 4: configure and collection hooks are a dependency of every test
    "collection hook": ({"sample_tests/conftest.py": HOOK,
                         "sample_tests/test_h.py": "def test_x(request):\n    assert request.node.expected == 1\n"},
                        {"sample_tests/conftest.py": HOOK.replace("= 1", "= 2")}, set()),
    "hook marker": ({"sample_tests/conftest.py": FRACTION, "sample_tests/test_f.py": """\
from fractions import Fraction


def test_f(request):
    assert request.node.get_closest_marker("data").kwargs["v"] == Fraction(1, 2)
"""}, {"sample_tests/conftest.py": FRACTION.replace("Fraction(1, 2)", "Fraction(1, 3)")}, set()),
    # 5: module state past the old fingerprints, and a submodule changed through its package
    **{name: ({"st.py": state + "\n\ndef compute():\n    return 1\n",
               "sample_tests/test_a.py": f"import st\n\n\ndef test_a():\n    {write}\n",
               "sample_tests/test_b.py": f"from st import {read}\n\n\ndef test_b():\n    assert {expression} == 1\n"},
              {"st.py": state + "\n\ndef compute():\n    return 2\n"}, set())
       for name, (state, write, read, expression) in STATE.items()},
    "submodule": ({"pkg/sub.py": "STORE = {}\n", "hh.py": "def compute():\n    return 1\n",
                   "sample_tests/test_a.py": "import hh\nimport pkg.sub\n\n\ndef test_a():\n"
                                             "    pkg.sub.STORE['k'] = hh.compute()\n",
                   "sample_tests/test_b.py": "from pkg.sub import STORE\n\n\ndef test_b():\n    assert STORE['k'] == 1\n"},
                  {"hh.py": "def compute():\n    return 2\n"}, set()),
    # 6: a file outside the repository and the installed system
    "outside file": ({"sample_tests/test_o.py": "def test_o():\n    assert open(OUTSIDE).read() == 'x'\n"},
                     _write_outside("y"), set()),
    # 7: a process multiprocessing spawns
    "spawn": ({"mpm.py": "def f(x):\n    return x + 1\n", "sample_tests/test_p.py": """\
import multiprocessing

import mpm


def test_p():
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.map(mpm.f, [1]) == [2]
"""}, {"mpm.py": "def f(x):\n    return x + 2\n"}, set()),
    # 8: a module reached by name
    "import by name": (
        {"tables.py": "TABLE = {'a': 1}\n",
         "sample_tests/test_a.py": "import tables\n\n\ndef test_a():\n    assert tables is not None\n",
         "sample_tests/test_b.py": "import importlib\n\n\ndef test_b():\n"
                                   "    assert importlib.import_module('tables').TABLE['a'] == 1\n"},
        {"tables.py": "TABLE = {'a': 2}\n"}, set()),
    # 9: a file time read through os.path
    "file time": ({"sample_tests/data.txt": "x\n", "sample_tests/test_m.py": """\
import os


def test_m():
    assert os.path.getmtime(os.path.join(os.path.dirname(__file__), "data.txt")) == 1e9
"""}, _utime(2e9), set()),
    # 10: a source read again through linecache (a comment of the same length changes no unit)
    "linecache": ({"m.py": "def f(x):\n    # doubles\n    return 2 * x\n",
                   "sample_tests/test_a.py": "import inspect\n\nimport m\n\n\ndef test_a():\n"
                                             "    assert 'return' in inspect.getsource(m.f)\n",
                   "sample_tests/test_b.py": "import inspect\n\nimport m\n\n\ndef test_b():\n"
                                             "    assert 'doubles' in inspect.getsource(m.f)\n"},
                  {"m.py": "def f(x):\n    # trebles\n    return 2 * x\n"}, set()),
    # 11: a serial run's test that ran after a reused file (it missed that file's state)
    "skipped producer": ({"reg.py": "REG = []\n",
                          "sample_tests/test_a.py": "import reg\n\n\ndef test_a():\n    reg.REG.append(1)\n",
                          "sample_tests/test_b.py": "import reg\n\n\ndef test_b():\n    assert len(reg.REG) == 1\n"},
                         {"sample_tests/test_b.py": "import reg\n\n\ndef test_b():\n    assert len(reg.REG) <= 0\n"},
                         set()),
}


REVIEW4 = {     # (files, change, tests that must run, the environment of the runs after the change)
    # 1: a module whose code did not run in the frame that changed its state (a local import)
    "local import": ({"st.py": "REG = {}\n", "sample_tests/test_0.py": "import st\n\n\ndef test_0():\n    assert st.REG == {}\n",
                      "sample_tests/test_a.py": "def test_a():\n    from st import REG\n    REG['k'] = 1\n",
                      "sample_tests/test_b.py": "def test_b():\n    from st import REG\n    assert REG['k'] == 1\n"},
                     {"sample_tests/test_a.py": "def test_a():\n    from st import REG\n    REG['k'] = 2\n"}, set(), None),
    # 2: an immutable rebound to an equal-sized object at a reused address
    "reused id": ({"st.py": "X = int('5000')\n",
                   "sample_tests/test_a.py": "import st\n\n\ndef test_a():\n    st.X = int('6000')\n    st.X = int('7000')\n",
                   "sample_tests/test_b.py": "import st\n\n\ndef test_b():\n    assert st.X == 7000\n"},
                  {"sample_tests/test_a.py": "import st\n\n\ndef test_a():\n    st.X = int('6000')\n    st.X = int('8000')\n"},
                  set(), None),
    # 3: a new conftest.py above a test
    "new conftest": ({"sample_tests/test_a.py": "def test_a():\n    assert True\n"},
                     {"sample_tests/conftest.py": "import pytest\n\n\n@pytest.fixture(autouse=True)\ndef boom():\n"
                                                  "    raise RuntimeError('x')\n"}, set(), None),
    # 4: a new module that shadows or satisfies an import, and (5) os.access
    "shadowing module": ({"sample_tests/test_a.py": "import tabnanny\n\n\ndef test_a():\n"
                                                    "    assert hasattr(tabnanny, 'check')\n"},
                         {"sample_tests/tabnanny.py": "X = 1\n"}, set(), None),
    "optional import": ({"sample_tests/test_b.py": "def test_b():\n    try:\n        import optmod\n    except ImportError:\n"
                                                   "        return\n    assert False\n",
                         "sample_tests/test_c.py": "import os\n\n\ndef test_c():\n    assert not os.access('optmod.py', os.F_OK)\n"},
                        {"optmod.py": "X = 1\n"}, set(), None),
    "optional submodule": ({"sample_tests/test_b.py": "def test_b():\n    try:\n        import pkg.opt\n    except ImportError:\n"
                                                      "        return\n    assert False\n"},
                           {"pkg/opt.py": "X = 1\n"}, set(), None),
    # 6: os.environb and len(os.environ)
    "bytes environment": ({"sample_tests/test_a.py": "import os\n\n\ndef test_a():\n    assert os.environb.get(b'ZZ_VAR') is None\n",
                           "sample_tests/test_d.py": "import os\n\n\ndef test_d():\n    assert os.getenvb(b'ZZ_VAR') is None\n"},
                          {}, set(), {"ZZ_VAR": "1"}),
    # 7: the ini file's own settings; 8: the interpreter's warning options
    "ini setting": ({"sample_tests/test_w.py": "import warnings\n\n\ndef test_w():\n    warnings.warn('x')\n"},
                    {"pytest.ini": "[pytest]\nfilterwarnings = error\n"}, set(), None),
    "interpreter warnings": ({"sample_tests/test_w.py": "import warnings\n\n\ndef test_w():\n    warnings.warn('x', UserWarning)\n"},
                             {}, set(), {"PYTHONWARNINGS": "error"}),
}
FROZEN = """\
from dataclasses import dataclass


@dataclass(frozen=True)
class C:
    x: int = 0


C0 = C()


def bump(v):
    object.__setattr__(C0, "x", v)
"""
REVIEW5 = {
    # M1: state repository code keeps on one of pytest's own fixtures
    "pytest config state": ({"sample_tests/conftest.py": "def pytest_configure(config):\n    config.shared = {}\n",
                             "sample_tests/test_a.py": "def test_a(pytestconfig):\n    pytestconfig.shared['x'] = 1\n",
                             "sample_tests/test_b.py": "def test_b(pytestconfig):\n    assert pytestconfig.shared['x'] == 1\n"},
                            {"sample_tests/test_a.py": "def test_a(pytestconfig):\n    pytestconfig.shared['x'] = 2\n"},
                            set(), None),
    # M2: a frozen dataclass changed in place
    "frozen dataclass": ({"cfg.py": FROZEN, "sample_tests/test_a.py": "import cfg\n\n\ndef test_a():\n    cfg.bump(1)\n",
                          "sample_tests/test_b.py": "import cfg\n\n\ndef test_b():\n    assert cfg.C0.x == 1\n"},
                         {"sample_tests/test_a.py": "import cfg\n\n\ndef test_a():\n    cfg.bump(2)\n"}, set(), None),
    # M3: a module reached through __import__
    "dunder import": ({"cfg.py": "LIST = []\n", "w.py": "def add(v):\n    __import__('cfg').LIST.append(v)\n",
                       "sample_tests/test_a.py": "import w\n\n\ndef test_a():\n    w.add(1)\n",
                       "sample_tests/test_b.py": "import cfg\n\n\ndef test_b():\n    assert cfg.LIST == [1]\n"},
                      {"sample_tests/test_a.py": "import w\n\n\ndef test_a():\n    w.add(2)\n"}, set(), None),
}
REVIEWED = {name: (*case, None) for name, case in REVIEW3.items()} | REVIEW4 | REVIEW5


@pytest.mark.parametrize("files, change, runs, env", REVIEWED.values(), ids=REVIEWED)
def test_a_cached_pass_never_hides_a_plain_failure(tmp_path, files, change, runs, env):
    # record, change, then two cached runs (the second reads what the first stored), each against a plain run
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    project = fresh(tmp_path, PKG | {name: text.replace("OUTSIDE", repr(str(outside))) for name, text in files.items()})
    if "sample_tests/data.txt" in files:
        _utime(1e9)(project.root, outside)
    first = run(project)
    assert first.why == f"{len(first.status)} no record"
    if callable(change):
        change(project.root, outside)
    else:
        write(project.root, change)
    plain = run(project, "--no-result-cache", plain=True, env=env).status
    for cached in (run(project, env=env), run(project, env=env)):
        assert runs <= ran_tests(cached)
        assert [name for name, word in cached.status.items() if word == "CACHED" and plain.get(name) != "PASSED"] == []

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


SEEDED_TORCH = {"pytest.ini": "[pytest]\n", "sample_tests/test_t.py": '''\
import pytest
import torch


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


def test_draw():
    assert torch.rand(1).item() == 0.49625658988952637     # the first draw after manual_seed(0)
'''}


def test_a_function_fixtures_seed_reaches_the_test_in_plain_and_recorded_runs(tmp_path):
    # torch's generator is reset before setup only (a reset before the call would wipe the fixture's seed)
    project = fresh(tmp_path, SEEDED_TORCH)
    assert run(project).status == {"test_t.py::test_draw": "PASSED"}
    assert run(project, "--no-result-cache", plain=True).status == {"test_t.py::test_draw": "PASSED"}


MODULE_SETTING = {"pytest.ini": "[pytest]\n", "sample_tests/test_d.py": '''\
import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def double():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def test_first():
    assert torch.zeros(1).dtype == torch.float64


def test_second():
    assert torch.zeros(1).dtype == torch.float64
'''}


def test_a_setting_a_module_fixture_holds_does_not_unsettle_its_files_later_tests(tmp_path):
    # settings are compared at a file's first test only: the later ones start from what the file's fixtures hold
    project = fresh(tmp_path, MODULE_SETTING)
    assert run(project).why == "2 no record"
    again = run(project)
    assert (again.ran, again.cached, again.why) == (0, 2, "no misses")
