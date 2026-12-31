"""The pre-merge selection (`tools/premerge.py`) and the map recorder (`tests/map_mode.py`): the units a change reaches
by the name rule, the importer closure when a statement does more than bind, and the whole suite when the change or
the map cannot be trusted (each fallback planted beside a clean case)."""
import gzip
import json
import os
import subprocess
import sys

import pytest

from tests.child_process import REPO, child_env
from tools import premerge

A = "K = 1\n\n\ndef f(x):\n    return x + K\n"
FILES = {
    "tensor_engine/__init__.py": "",
    "tensor_engine/a.py": A,
    "tensor_engine/b.py": "from tensor_engine.a import K\n\nDOUBLE = K * 2\n\n\ndef g():\n    return DOUBLE\n",
    "tensor_engine/c.py": "def h():\n    return 3\n",
    "tensor_engine/noisy.py": "print('imported')\n",
    "tests/__init__.py": "",
    "tests/test_a.py": "from tensor_engine.a import f\n\n\ndef test_f():\n    assert f(1) == 2\n",
    "tests/test_b.py": "from tensor_engine.b import g\n\n\ndef test_g():\n    assert g() == 2\n",
    "tests/test_c.py": "from tensor_engine.c import h\n\n\ndef test_h():\n    assert h() == 3\n",
    "docs/notes.md": "notes\n",
}
# what each unit executed: test_b reads DOUBLE through b alone, never running a line of a
UNITS = {"tests/test_a.py": ["tensor_engine/a.py", "tests/test_a.py"],
         "tests/test_b.py": ["tensor_engine/b.py", "tests/test_b.py"],
         "tests/test_c.py": ["tensor_engine/c.py", "tests/test_c.py"]}


def git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                          text=True, capture_output=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q", "-b", "master")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def change(repo, name, text):
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-qm", f"change {name}")
    return git(repo, "rev-parse", "HEAD")


def mapped(repo, **rows):
    return {"sha": git(repo, "rev-parse", "HEAD"), "units": UNITS, "import_lines": {}, "import_reads": {}, **rows}


def picked(repo, data, head):
    chosen = premerge.select(repo, data, head)
    assert chosen.full is None, chosen.full
    assert set(premerge.ALWAYS) <= set(chosen.args())
    return set(chosen.args()) - set(premerge.ALWAYS)


@pytest.mark.parametrize("text,expected", [
    (A.replace("x + K", "K + x"), {"tests/test_a.py"}),                             # a function body
    (A.replace("K = 1", "K = 2"), {"tests/test_a.py", "tests/test_b.py"}),          # a constant b copies
    (A + "\n\ndef fresh():\n    return 0\n", {"tests/test_a.py"}),                  # a new function
    (A.replace("K = 1", "import tensor_engine.c\nK = 1"), {"tests/test_a.py"}),     # importing a quiet module
], ids=["body", "copied-constant", "new-function", "quiet-import"])
def test_the_name_rule_reaches_the_readers_of_what_changed(repo, text, expected):
    data = mapped(repo)
    assert picked(repo, data, change(repo, "tensor_engine/a.py", text)) == expected


@pytest.mark.parametrize("text,rows", [
    (A + "\nTABLE = f(2)\n", {}),                                           # a call at import
    (A.replace("K = 1", "import tensor_engine.noisy\nK = 1"), {}),          # an import that runs code
    (A.replace("x + K", "K + x"), {"import_lines": {"tensor_engine/a.py": [5]}}),   # a body that ran at import
], ids=["call", "noisy-import", "ran-at-import"])
def test_a_statement_doing_more_than_binding_reaches_the_importer_closure(repo, text, rows):
    data = mapped(repo, **rows)
    assert picked(repo, data, change(repo, "tensor_engine/a.py", text)) == {"tests/test_a.py", "tests/test_b.py"}


def reads(name):
    return f"from tensor_engine.a import {name}\n\n\ndef g():\n    return {name}\n"


AB = {"tests/test_a.py", "tests/test_b.py"}


@pytest.mark.parametrize("files,path,old,new,rows,expected", [
    ({"tensor_engine/a.py": "T = {}\n", "tensor_engine/b.py": reads("T"),
      "tensor_engine/c.py": "import tensor_engine.a as a\n\na.T['x'] = 1\n"},
     "tensor_engine/c.py", "= 1", "= 2", {}, AB | {"tests/test_c.py"}),                 # mutates another's value
    ({"tensor_engine/a.py": "R = {}\n\n\nclass C:\n    R['a'] = 1\n", "tensor_engine/b.py": reads("R")},
     "tensor_engine/a.py", "= 1", "= 2", {}, AB),                                       # from a class body
    ({"tensor_engine/a.py": "K = 1\n\n\ndef _f(x):\n    return x + K\n\n\nT = tuple(map(_f, [0]))\n",
      "tensor_engine/b.py": reads("T")},
     "tensor_engine/a.py", "K = 1", "K = 2", {"import_lines": {"tensor_engine/a.py": [5]}}, AB),  # via a function
    ({"tensor_engine/a.py": "from contextvars import ContextVar\n\nVAR = ContextVar('v')\n_t = VAR.set(1)\n",
      "tensor_engine/b.py": reads("VAR")},
     "tensor_engine/a.py", "set(1)", "set(2)", {}, AB),                                 # a method that acts
    ({"tensor_engine/a.py": 'S = """\n# v=1\n"""\n', "tensor_engine/b.py": reads("S")},
     "tensor_engine/a.py", "v=1", "v=2", {}, AB),                                       # a comment-like string line
    ({"tensor_engine/a.py": 'if __name__ != "__main__":\n    K = 1\n', "tensor_engine/b.py": reads("K")},
     "tensor_engine/a.py", "K = 1", "K = 2", {}, AB),                                   # a branch that runs
    ({"tensor_engine/a.py": "K = 1\n", "tensor_engine/b.py":
      "import tensor_engine.a as a\n\nmod = a\n\n\ndef g():\n    return [getattr(mod, x) for x in dir(mod)]\n"},
     "tensor_engine/a.py", "K = 1", "K = 2", {}, AB),                                   # read by computed names
    ({"tensor_engine/a.py": "T = {}\n", "tensor_engine/b.py": reads("T"),
      "tensor_engine/c.py": "import tensor_engine.a\n\ntensor_engine.a.T['x'] = 1\n"},
     "tensor_engine/c.py", "= 1", "= 2", {}, AB | {"tests/test_c.py"}),                 # through a dotted import
    ({"tensor_engine/a.py": "T = {}\n", "tensor_engine/b.py": reads("T"),
      "tensor_engine/c.py": "from tensor_engine.a import T\n\nX = T\nX['x'] = 1\n"},
     "tensor_engine/c.py", "= 1", "= 2", {}, AB | {"tests/test_c.py"}),                 # through a local alias
    ({"tensor_engine/a.py": "K = 1\n\n\ndef _f(x):\n    return x + K\n\n\nT = tuple(map(_f, [0]))\n",
      "tensor_engine/b.py": reads("T")},
     "tensor_engine/a.py", "K = 1", "# moved\n# down\nK = 2", {"import_lines": {"tensor_engine/a.py": [5]}},
     AB),                                                                               # lines moved since the map
    ({"tensor_engine/a.py": "K = 1\n", "tensor_engine/b.py":
      "import tensor_engine.a\n\n\ndef g():\n    return vars(tensor_engine.a)\n"},
     "tensor_engine/a.py", "K = 1", "K = 2", {}, AB),                                   # computed read, dotted
], ids=["foreign-mutation", "class-body", "through-function", "acting-method", "string", "not-main", "dynamic",
        "dotted-mutation", "alias-mutation", "moved-lines", "dotted-dynamic"])
def test_a_change_reaching_a_unit_indirectly_selects_it(repo, files, path, old, new, rows, expected):
    for name, text in files.items():
        change(repo, name, text)
    data = mapped(repo, **rows)
    assert picked(repo, data, change(repo, path, files[path].replace(old, new))) == expected


def test_a_data_file_reaches_its_readers_and_an_unread_one_nothing(repo):
    units = {**UNITS, "tests/test_c.py": [*UNITS["tests/test_c.py"], "docs/notes.md"]}
    data = mapped(repo, units=units)
    assert picked(repo, data, change(repo, "docs/notes.md", "other\n")) == {"tests/test_c.py"}
    data = mapped(repo, units=units)
    assert picked(repo, data, change(repo, "docs/other.md", "x\n")) == set()


def test_a_forked_unit_and_a_core_runner_are_reached_by_a_lean_change(repo):
    data = mapped(repo, units={**UNITS, "tests/test_a.py": ["tensor_engine/core.py"], "tests/test_b.py": ["*"]})
    assert picked(repo, data, change(repo, "formal/X.lean", "def x := 2\n")) == {"tests/test_a.py", "tests/test_b.py"}


@pytest.mark.parametrize("name,reason", [
    ("tests/conftest.py", "decides how every test runs"),
    ("tensor_engine/a.py", "is deleted"),
    ("tensor_engine/c.py", "neither created nor imported by name"),
])
def test_an_unmappable_change_runs_the_whole_suite(repo, name, reason):
    if name.endswith("c.py"):       # a mutation of a value the index cannot trace to its owner
        change(repo, name, "from tensor_engine.a import f\n\nX = f(1)\nX.k = 1\n")
        data = mapped(repo)
        head = change(repo, name, "from tensor_engine.a import f\n\nX = f(1)\nX.k = 2\n")
        assert reason in premerge.select(repo, data, head).full
        return
    data = mapped(repo)
    if name.endswith("a.py"):
        (repo / name).unlink()
        git(repo, "commit", "-qam", "drop")
        head = git(repo, "rev-parse", "HEAD")
    else:
        head = change(repo, name, "X = 1\n")
    assert reason in premerge.select(repo, data, head).full


def test_a_stale_or_missing_map_runs_the_whole_suite(repo, tmp_path_factory, monkeypatch):
    """No map within `MAX_CHURN` commits: the whole suite. The post-merge run maps (`due`) once master is `REFRESH`
    commits past its map or the map selects the whole suite."""
    maps = tmp_path_factory.mktemp("maps")
    monkeypatch.setattr(premerge, "MAPS", maps)
    monkeypatch.setattr(premerge, "MAX_CHURN", 1)
    monkeypatch.setattr(premerge, "REFRESH", 2)
    data = mapped(repo)
    (maps / f"{data['sha']}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    assert premerge.due(repo, data["sha"]) is None
    head = change(repo, "tests/conftest.py", "X = 1\n")
    assert "decides how every test runs" in premerge.due(repo, head)
    monkeypatch.setattr(premerge, "REFRESH", 1)
    assert premerge.due(repo, head) == "no coverage map within 1 commits"
    assert premerge.latest(repo, head)[0] == data
    head = change(repo, "docs/notes.md", "2\n")
    found, why = premerge.latest(repo, head)
    assert found is None and "no coverage map within 1 commits" in why
    assert premerge.select(repo, found, head, why).full == why


def test_map_mode_writes_no_record_of_a_unit_cut_short(tmp_path):
    """A session ending inside a unit (an abort; its rerun may crash before writing) writes no record of it, so the
    unit stays unmapped rather than mapped with what it ran before the cut."""
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_a.py").write_text("def test_whole():\n    pass\n")
    (suite / "test_b.py").write_text("import pytest\n\n\ndef test_ran():\n    pass\n\n\n"
                                     "def test_cut():\n    pytest.exit('abort')\n")
    records = tmp_path / "records"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.map_mode",
                           "--rootdir", str(suite), "-c", os.devnull, str(suite)], cwd=REPO, text=True,
                          capture_output=True, env=child_env(TE_COVERAGE_MAP=str(records)))
    assert "abort" in done.stdout + done.stderr, done.stdout + done.stderr
    data = premerge.build(records, "sha", collected={"test_a.py", "test_b.py"})
    assert list(data["units"]) == ["test_a.py"] and data["unmapped"] == ["test_b.py"]


def test_map_mode_records_each_unit_whole_and_fixtures_for_their_users(tmp_path):
    """Under the suite's conftest (which freezes survivors and clears `tests.cached` at each module's end): two units
    running the same function each record its file (one sysmon session per unit), a module fixture's files reach its
    users, and a unit hitting a cache another filled records what filling it executed (a module-level cache filled in
    an earlier module, one it hit and then cleared, a `tests.cached` cache), the unit running at `cached.clear` gaining
    no hit from it; a dead `weakref.proxy` on the heap (whose ``__class__`` raises) does not stop the recorder."""
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "memo.py").write_text("import functools\nfrom tests import cached, slope_null, sweep_context\n\n"
                                   "slope = functools.cache(slope_null.log_slope)\n"
                                   "context = cached.cache(lambda: sweep_context.SweepContext())\n"
                                   "import weakref\n\n\nclass Gone:\n    pass\n\n\ndead = weakref.proxy(Gone())\n")
    shared = ("import pytest\nfrom tests import schedule\n\n\n@pytest.fixture(scope='module')\ndef table():\n"
              "    from tests import child_process\n    return child_process.cores()\n\n\n")
    shared += "from memo import slope\n\n\n"
    unit_of, memo = "    assert schedule.unit_of('x::y') == 'x'\n", "    assert slope((1.0, 2.0), (1.0, 2.0)) > 0\n"
    (suite / "test_one.py").write_text(shared + "def test_one(table):\n" + unit_of + memo)
    (suite / "test_two.py").write_text(shared + "def test_two():\n" + unit_of)
    (suite / "test_three.py").write_text(shared + "def test_three():\n" + memo)     # hits test_one's entry
    (suite / "test_zclear.py").write_text(shared + "def test_clear():\n" + memo + "    slope.cache_clear()\n")
    (suite / "tests" / "test_lineage.py").write_text(     # a `schedule.PER_TEST` file: a unit per test
        "from memo import context\n\n\ndef test_fill():\n    assert context() is not None\n\n\n"
        "def test_hit():\n    assert context() is not None\n\n\ndef test_last():\n    pass\n")
    records = tmp_path / "records"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.conftest",
                           "-p", "tests.map_mode", "--rootdir", str(suite), "-c", os.devnull, str(suite)], cwd=REPO,
                          text=True, capture_output=True, env=child_env(TE_COVERAGE_MAP=str(records)))
    assert done.returncode == 0, done.stdout + done.stderr
    units = premerge.build(records, "sha")["units"]
    one, two, three, clear = (units[f"test_{name}.py"] for name in ("one", "two", "three", "zclear"))
    assert "tests/schedule.py" in one and "tests/schedule.py" in two
    assert "tests/child_process.py" in one and "tests/child_process.py" not in two
    assert "tests/slope_null.py" in one and "tests/slope_null.py" in three and "tests/slope_null.py" in clear
    assert "tests/sweep_context.py" not in one + units["tests/test_lineage.py::test_last"]
    assert "tests/sweep_context.py" in units["tests/test_lineage.py::test_hit"]


def test_a_read_outside_any_unit_is_its_reading_modules(monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(map_mode, "_import_reads", {})
    monkeypatch.setattr(map_mode, "_stack", [])
    data = str(REPO / "tests/golden/x.json")
    namespace = {"record": map_mode._Tee()}      # read_stamp's record, as its audit hook adds to it
    exec(compile(f"def read():\n    record.add({data!r})\n", str(REPO / "tensor_engine/reader.py"), "exec"), namespace)
    namespace["read"]()
    assert map_mode._import_reads == {"tensor_engine/reader.py": {"tests/golden/x.json"}}
