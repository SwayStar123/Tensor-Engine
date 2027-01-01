"""The pre-merge selection (`tools/premerge.py`) and the map recorder (`tests/map_mode.py`): the units a change reaches
by the function rule and the name rule, the importer closure when a statement does more than bind, and the whole suite
when the change or the map cannot be trusted (each fallback planted beside a clean case)."""
import gzip
import json
import os
import subprocess
import sys
import threading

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
# what each unit executed: test_b reads DOUBLE through b alone, never running code of a
UNITS = {"tests/test_a.py": ["tensor_engine/a.py::f", "tests/test_a.py::test_f"],
         "tests/test_b.py": ["tensor_engine/b.py::g", "tests/test_b.py::test_g"],
         "tests/test_c.py": ["tensor_engine/c.py::h", "tests/test_c.py::test_h"]}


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
    return {"format": premerge.FORMAT, "sha": git(repo, "rev-parse", "HEAD"), "units": UNITS, "import_code": [],
            "import_reads": {}, **rows}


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


SCOPED = '''K = 1


def f(x):
    def inner():
        return x
    return inner() + K


def f2():
    """Doc."""
    return (lambda: 2)()


def f3(k=1): return k


def f4():
    yield 1
'''
# test_a ran f but not inner, test_b only code nested in f and f2, test_c read a.py as data
SCOPED_UNITS = {"tests/test_a.py": ["tensor_engine/a.py::f"],
                "tests/test_b.py": ["tensor_engine/a.py::f.<locals>.inner", "tensor_engine/a.py::f2.<locals>.<lambda>"],
                "tests/test_c.py": ["tensor_engine/a.py"]}
ABC = {"tests/test_a.py", "tests/test_b.py", "tests/test_c.py"}


@pytest.mark.parametrize("old,new,rows,expected", [
    ("inner() + K", "K + inner()", {}, ABC),                                    # code nested in it ran too
    ("return x\n", "return x + 0\n", {}, {"tests/test_b.py", "tests/test_c.py"}),     # a nested body alone
    ("(lambda: 2)", "(lambda: 3)", {}, {"tests/test_b.py", "tests/test_c.py"}),       # a lambda in a body
    ("    return inner", "    # note\n    return inner", {}, {"tests/test_c.py"}),   # a comment: the readers only
    ('"""Doc."""', '"""Docs."""', {}, ABC),                                     # a docstring runs at the def
    ("k=1", "k=2", {}, ABC),                                                    # a default on the body's line
    ("(lambda: 2)", "(lambda: 3)", {"import_code": ["tensor_engine/a.py::f2"]}, ABC),     # ran at import
    ("return x\n", "return x + 0\n", {"import_code": ["tensor_engine/a.py"]}, ABC),       # import code not keyed
    ("    yield 1", "    return 1", {}, ABC),        # no longer a generator: a call now runs what no unit ran
], ids=["outer-body", "nested-body", "lambda", "comment", "docstring", "one-line-default", "ran-at-import",
        "unkeyed-import", "generator"])
def test_a_function_body_change_reaches_the_units_that_ran_it(repo, old, new, rows, expected):
    """A body change selects the units that executed the function or code nested in it and those reading its file;
    a header change (docstring, default), a function that ran at import or one that stops or starts deferring its body
    (a generator) keeps the name rule or the closure."""
    change(repo, "tensor_engine/a.py", SCOPED)
    data = mapped(repo, units=SCOPED_UNITS, **rows)
    assert picked(repo, data, change(repo, "tensor_engine/a.py", SCOPED.replace(old, new))) == expected


@pytest.mark.parametrize("text,rows", [
    (A + "\nTABLE = f(2)\n", {}),                                           # a call at import
    (A.replace("K = 1", "import tensor_engine.noisy\nK = 1"), {}),          # an import that runs code
    (A.replace("x + K", "K + x"), {"import_code": ["tensor_engine/a.py::f"]}),      # a body that ran at import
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
     "tensor_engine/a.py", "K = 1", "K = 2", {"import_code": ["tensor_engine/a.py::_f"]}, AB),  # via a function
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
     "tensor_engine/a.py", "K = 1", "# moved\n# down\nK = 2", {"import_code": ["tensor_engine/a.py::_f"]},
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


IMPURE = "\nX = print('b')\n"
STAR = "from tensor_engine.a import *\n" + IMPURE
OPERATOR = "import tensor_engine.a\nimport operator\n\n\nclass C:\n    pass\n\n\nfor n in ['add']:\n    " \
    "setattr(C, n, getattr(operator, n))\n"
LAZY = "from tensor_engine.a import K\n\n\ndef deco(f):\n    print(f)\n    return f\n\n\n@deco\ndef g(x: K): pass\n"
FIELD = "from dataclasses import dataclass, field\nfrom tensor_engine.a import K\n\n\n@dataclass\nclass D:\n" \
    "    x: object = field(default_factory=K)\n"
NAMESPACE = "import tensor_engine.a\n\nT = frozenset(k for k, v in vars(tensor_engine.a).items() if callable(v))\n" \
    "X = [print(k) for k in vars(object())]\n"
USES_B = "import tensor_engine.b\n"


def read_from_b(name):
    return f"from tensor_engine.b import {name}\n\n\ndef h():\n    return {name}\n"


@pytest.mark.parametrize("a,b,c,old,new,expected", [
    ("K = 1\n", STAR, USES_B, "K = 1", "K = 2", AB),                                   # a star import copies names
    ("K = 1\n", STAR, read_from_b("K"), "K = 1", "K = 2", ABC),
    ("__all__ = ['K']\nK = 1\nJ = 2\n", STAR, USES_B, "['K']", "['K', 'J']", ABC),     # which names it copies
    ("K = 1\n", OPERATOR, USES_B, "K = 1", "K = 2", {"tests/test_a.py"}),             # a third-party namespace
    ("K = 1\n", OPERATOR + "\n\ndef p():\n    operator.x = K\n", USES_B, "K = 1", "K = 2", ABC),    # one set here
    ("class K:\n    pass\n", "from __future__ import annotations\n" + LAZY, USES_B, "pass", "x = 1",
     ABC),                                                          # a postponed annotation (`get_type_hints` reads it)
    ("class K:\n    pass\n", LAZY, USES_B, "pass", "x = 1", ABC),                     # an evaluated annotation
    ("class K:\n    pass\n", LAZY.replace("x: K", "*x: K"), USES_B, "pass", "x = 1", ABC),
    ("class K:\n    pass\n", FIELD, USES_B, "pass", "x = 1", AB),                     # a stored factory
    ("class K:\n    pass\n", FIELD.replace("field(default_factory=K)", "defaultdict(K)").replace(
        "dataclass, field", "dataclass\nfrom collections import defaultdict"), USES_B, "pass", "x = 1", ABC),
    ("K = 1\n", NAMESPACE, USES_B, "K = 1", "K = 2", AB),                              # computed reads of a module
    ("K = 1\n", NAMESPACE, read_from_b("T"), "K = 1", "K = 2", ABC),
], ids=["star", "star-read", "star-all", "third-party", "third-party-set", "postponed-annotation", "annotation",
        "vararg-annotation", "field-factory", "defaultdict-factory", "module-namespace", "module-namespace-read"])
def test_the_name_rule_bounds_what_only_binds_beside_its_reading_case(repo, a, b, c, old, new, expected):
    """Each bounded case (a top-level statement that cannot read the change stays out of it) beside the case where it
    does read it, or where the statement doing more than bind must take the importer closure."""
    for name, text in {"tensor_engine/a.py": a, "tensor_engine/b.py": b, "tensor_engine/c.py": c}.items():
        change(repo, name, text)
    data = mapped(repo)
    assert picked(repo, data, change(repo, "tensor_engine/a.py", a.replace(old, new))) == expected


def test_a_data_file_reaches_its_readers_and_an_unread_one_nothing(repo):
    units = {**UNITS, "tests/test_c.py": [*UNITS["tests/test_c.py"], "docs/notes.md"]}
    data = mapped(repo, units=units)
    assert picked(repo, data, change(repo, "docs/notes.md", "other\n")) == {"tests/test_c.py"}
    data = mapped(repo, units=units)
    assert picked(repo, data, change(repo, "docs/other.md", "x\n")) == set()


CORE_SOURCES = (REPO / "tensor_engine" / "core_sources.py").read_text()


@pytest.mark.parametrize("path,core", [("formal/TensorEngine/Core/X.lean", True), ("formal/TensorEngine/P.lean", False),
                                       ("formal/core/lakefile.toml", True)])
def test_a_lean_change_reaches_the_core_users_only_through_what_the_core_is_built_from(repo, path, core):
    for name, text in {"tensor_engine/core_sources.py": CORE_SOURCES, "formal/lean-toolchain": "v\n",
                       "formal/TensorEngine/Core/Api.lean": "import TensorEngine.Core.X\n",
                       "formal/TensorEngine/Core/X.lean": "def x := 1\n", "formal/TensorEngine/Core/shim.c": "",
                       "formal/TensorEngine/P.lean": "theorem p : True := trivial\n", "formal/core/lakefile.toml": "",
                       "tensor_engine/build.py": "import subprocess\n\n\ndef build():\n    subprocess.run(['lake'])\n",
                       "tests/test_d.py": "from tensor_engine.build import build\n"}.items():
        change(repo, name, text)
    units = {**UNITS, "tests/test_a.py": ["tensor_engine/core.py"], "tests/test_b.py": ["*"],
             "tests/test_d.py": ["tensor_engine/build.py", "tests/test_d.py"]}
    data = mapped(repo, units=units)
    expected = {"tests/test_b.py", "tests/test_d.py"} | ({"tests/test_a.py"} if core else set())
    assert picked(repo, data, change(repo, path, "-- changed\n")) == expected


@pytest.mark.parametrize("name,reason,text", [
    ("tests/conftest.py", "decides how every test runs", None),
    ("tensor_engine/a.py", "is deleted", None),
    ("tensor_engine/c.py", "neither created nor imported by name",
     "from tensor_engine.a import f\n\nX = f(1)\nX.k = 1\n"),
    ("tensor_engine/c.py", "neither created nor imported by name",
     "import tensor_engine.a\n\nX = vars(tensor_engine.a)\nX['k'] = 1\n"),        # an alias, not a value it made
], ids=["conftest", "deleted", "untraced-mutation", "aliased-namespace"])
def test_an_unmappable_change_runs_the_whole_suite(repo, name, reason, text):
    if text:        # a mutation of a value the index cannot trace to its owner
        change(repo, name, text)
        data = mapped(repo)
        head = change(repo, name, text.replace("= 1\n", "= 2\n"))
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


def test_a_stale_missing_or_other_format_map_runs_the_whole_suite(repo, tmp_path_factory, monkeypatch):
    maps = tmp_path_factory.mktemp("maps")
    monkeypatch.setattr(premerge, "MAPS", maps)
    monkeypatch.setattr(premerge, "MAX_CHURN", 1)
    data = mapped(repo)
    (maps / f"{data['sha']}.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
    head = change(repo, "docs/notes.md", "1\n")
    assert premerge.latest(repo, head)[0] == data
    older = {**data, "format": premerge.FORMAT - 1, "sha": head}
    (maps / f"{head}.json.gz").write_bytes(gzip.compress(json.dumps(older).encode()))
    assert premerge.latest(repo, head)[0] == data       # (the newer map's layout is not this one's)
    head = change(repo, "docs/notes.md", "2\n")
    found, why = premerge.latest(repo, head)
    assert found is None and "no coverage map of format" in why
    assert premerge.select(repo, found, head, why).full == why


def test_a_unit_without_a_record_is_always_selected(tmp_path):
    """A unit the run finished but no worker's record holds (its worker died, its line cut short) is unmapped."""
    line = {"unit": "tests/test_premerge.py", "deps": ["tensor_engine/a.py::f"], "hits": [], "fills": [],
            "span": [1, 2], "fixtures": []}
    cut = json.dumps({**line, "unit": "tests/test_train.py"})[:-9]
    (tmp_path / "gw0-1.jsonl").write_text(json.dumps({"import_code": ["tensor_engine/a.py"]}) + "\n" +
                                          json.dumps(line) + "\n" + cut)
    data = premerge.build(tmp_path, "sha", finished={"tests/test_premerge.py", "tests/test_train.py"})
    assert data["unmapped"] == ["tests/test_train.py"] and data["import_code"] == ["tensor_engine/a.py"]
    assert data["units"] == {"tests/test_premerge.py": ["tensor_engine/a.py::f"]}


def bucket(name, deps, span, hits=(), fixtures=(), kind="unit", carrier=False, inert=True):
    extra = {"fixture": {"carrier": carrier}, "fill": {"inert": inert}, "unit": {"fixtures": list(fixtures)}}[kind]
    return {kind: name, **extra, "deps": list(deps), "hits": list(hits), "span": list(span)}


def test_a_unit_shares_the_fills_of_a_cache_before_it_closed_and_what_its_fixtures_hold():
    """A hitter gets the fills of its caches that opened before it closed (transitively: a fill hitting another cache),
    not a later one nor the rest of the filling unit; a fixture's users get each of its setups before them (a
    parametrized wider fixture sets up again), and each other's code when it holds state; a cache whose value can hold
    state gives its hitters every earlier toucher too (a memo filled on a cached value)."""
    buckets = [bucket("f@m", ["f"], (1, 2), kind="fixture"),
               bucket(8, ["inner"], (4, 5), kind="fill"),
               bucket(7, ["outer"], (3, 6), hits=[8], kind="fill"),
               bucket("fill", ["fill"], (2, 7), hits=[7, 8], fixtures=["f@m"]),
               bucket("hit", ["hit"], (8, 11), hits=[7]),
               bucket("s@", ["s"], (12, 13), kind="fixture", carrier=True),
               bucket("one", ["one"], (14, 15), fixtures=["s@"]),
               bucket("two", ["two"], (16, 17), fixtures=["s@"]),
               bucket("f@m", ["f2"], (18, 19), kind="fixture"),
               bucket("three", ["three"], (20, 21), fixtures=["f@m"]),
               bucket(7, ["late"], (22, 23), kind="fill"),
               bucket(9, ["held"], (24, 25), kind="fill", inert=False),
               bucket("memo", ["memo"], (26, 27), hits=[9]),
               bucket("reader", ["reader"], (28, 29), hits=[9]),
               bucket("before", ["before"], (30, 31), hits=[7])]
    found = premerge.shared(buckets)
    assert found["hit"] == {"hit", "outer", "inner"}
    assert found["fill"] == {"fill", "f", "outer", "inner"}
    assert found["one"] == found["two"] == {"s", "one", "two"}
    assert found["three"] == {"three", "f", "f2"}
    assert found["reader"] == {"reader", "held", "memo"}
    assert found["before"] == {"before", "outer", "inner", "late"}      # an inert cache: its fills alone


def test_map_mode_records_each_unit_whole_and_fixtures_for_their_users(tmp_path):
    """Under the suite's conftest (which freezes survivors and clears `tests.cached` at each module's end): two units
    running the same function each record its code object (each re-enables the events), a module fixture's code
    reaches its users, a unit hitting a cache another filled records what filling it executed (a module-level cache
    filled in an earlier module, one it hit and then cleared, a `tests.cached` cache; the unit running at
    `cached.clear` gains no hit from it), the users of a session fixture holding state share their code (one holding
    an atom shares nothing), two units reading the same source each record the read, code run by an import inside a
    unit or by a conftest's import is import code, a unit reading a `functools.cached_property` another filled
    computes it again, own rows are read without a fork, and a worker that dies keeps the units it finished; a dead
    `weakref.proxy` on the heap (whose ``__class__`` raises) does not stop the recorder."""
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "memo.py").write_text("import functools\nfrom tests import cached, defn_corpus, slope_null\n\n"
                                   "slope = functools.cache(slope_null.log_slope)\n"
                                   "context = cached.cache(defn_corpus.scans)\n"
                                   "import weakref\n\n\nclass Gone:\n    pass\n\n\ndead = weakref.proxy(Gone())\n"
                                   "from tests import schedule\n\n\nclass Lazy:\n    @functools.cached_property\n"
                                   "    def value(self):\n        return schedule.file_of('a::b')\n\n\nlazy = Lazy()\n")
    (suite / "conftest.py").write_text("import pytest\nimport tests.first_step_mhc_cases\n\n\n"
                                       "@pytest.fixture(scope='session')\ndef store():\n    return {}\n\n\n"
                                       "@pytest.fixture(scope='session')\ndef label():\n    return 'atom'\n")
    shared = ("import inspect\nimport pytest\nfrom tests import schedule\n\n\n@pytest.fixture(scope='module')\n"
              "def table():\n    from tests import child_process\n    return child_process.cores()\n\n\n")
    shared += "from memo import slope\n\n\n"
    unit_of, memo = "    assert schedule.unit_of('x::y') == 'x'\n", "    assert slope((1.0, 2.0), (1.0, 2.0)) > 0\n"
    source = "    assert inspect.getsource(schedule.file_of)\n"
    serial = "    from tensor_engine import validate\n    assert validate._forks_fitting() == 1\n"     # no fork
    read = f"    assert open({str(REPO / 'README.md')!r}).read()\n"     # an in-process read
    (suite / "test_one.py").write_text(shared + "def test_one(table, label):\n" + unit_of + memo)
    (suite / "test_three.py").write_text(shared + "def test_three(store):\n" + memo +      # hits test_one's entry
                                         "    store.setdefault('k', schedule.file_of('a::b'))\n")
    (suite / "test_two.py").write_text(shared + "def test_two(store, label):\n" + unit_of + serial + read +
                                       "    assert store['k'] == 'a'\n")             # reads test_three's
    (suite / "test_zclear.py").write_text(shared + "def test_clear():\n" + memo + "    slope.cache_clear()\n")
    for name in ("test_five.py", "test_four.py"):       # the same source, read in turn
        (suite / name).write_text(shared + "def test_source():\n" + source)
    (suite / "test_six.py").write_text(shared + "def test_lazy():\n    from tests import coverage_replica\n"
                                       "    assert coverage_replica.MODELS is not None\n")
    for name in ("test_a_fill.py", "test_b_read.py"):     # one fills the property, the next reads it
        (suite / name).write_text("from memo import lazy\n\n\ndef test_lazy():\n    assert lazy.value == 'a'\n")
    (suite / "tests" / "test_lineage.py").write_text(     # a `schedule.PER_TEST` file: a unit per test
        "from memo import context\n\n\ndef test_fill():\n    assert context() is not None\n\n\n"
        "def test_hit():\n    assert context() is not None\n\n\ndef test_last():\n    pass\n\n\n"
        "def test_crash():\n    import os\n    os._exit(3)\n")     # the worker dies: what it finished stays recorded
    records = tmp_path / "records"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.map_mode",
                           "-p", "tests.conftest", "--rootdir", str(suite), "-c", os.devnull, str(suite)], cwd=REPO,
                          text=True, capture_output=True, env=child_env(TE_COVERAGE_MAP=str(records)))
    assert done.returncode == 3, done.stdout + done.stderr
    data = premerge.build(records, "sha")
    units = data["units"]
    assert "tests/test_lineage.py::test_crash" not in units
    one, two, three, four, five, clear = (units[f"test_{name}.py"]
                                          for name in ("one", "two", "three", "four", "five", "zclear"))
    assert "README.md" in two and "README.md" not in one
    # (conftest)
    assert data["import_reads"]["formal/TensorEngine/Core/Api.lean"] == ["tensor_engine/core_sources.py"]
    assert "tests/schedule.py::unit_of" in one and "tests/schedule.py::unit_of" in two
    assert "tests/child_process.py::cores" in one and "tests/child_process.py::cores" not in two
    assert all("tests/slope_null.py::log_slope" in deps for deps in (one, three, clear))
    assert "tests/schedule.py::file_of" in two
    assert "tests/schedule.py" in four and "tests/schedule.py" in five and "tests/schedule.py" not in one
    for at_import in ("tests/coverage_replica.py::_replicas", "tests/known_misses.py::listed"):     # top-level calls
        assert at_import in data["import_code"]
    assert "tests/slope_null.py::log_slope" not in data["import_code"]
    assert "tests/schedule.py::file_of" in units["test_b_read.py"]
    context = "tests/defn_corpus.py::scans"
    assert context not in one + units["tests/test_lineage.py::test_last"]
    assert context in units["tests/test_lineage.py::test_hit"]


def recording(monkeypatch):
    """`tests.map_mode` inside a unit, with no fills yet; returns the module."""
    from tests import map_mode, read_stamp
    monkeypatch.setattr(map_mode, "_stack", [("import", set()), ("unit:u", set())])
    monkeypatch.setattr(map_mode, "_counts", [{}, {}])
    monkeypatch.setattr(map_mode, "_opened", [1, 2])
    monkeypatch.setattr(map_mode, "_files", {"unit:u": set()})
    monkeypatch.setattr(map_mode, "_fills", [])
    monkeypatch.setattr(map_mode, "_caches", {})
    monkeypatch.setattr(map_mode, "_journals", [])
    monkeypatch.setattr(map_mode, "_watching", True)
    monkeypatch.delenv(read_stamp.JOURNAL, raising=False)
    return map_mode


def cached(map_mode, module, source, name):
    """The cache `tests.map_mode` makes over the function ``name`` that ``source`` defines in ``module``."""
    namespace = {"__name__": module}
    exec(source, namespace)
    namespace[name] = map_mode._tracked(map_mode._lru_cache(None), namespace[name])
    return namespace[name]


def test_map_mode_records_each_fill_of_a_recursive_cache(monkeypatch):
    """A repository cache's miss inside a unit is a fill of its own, one within another of the same cache (recursion)
    too; the cache's ``__wrapped__`` is its function."""
    map_mode = recording(monkeypatch)
    down = cached(map_mode, "tensor_engine.fake", "def down(n):\n    return n and down(n - 1)\n", "down")
    assert down(2) == 0 and down.__wrapped__.__name__ == "down"
    assert [fill["fill"] for fill in map_mode._fills] == [id(down)] * 3
    spans = [fill["span"] for fill in map_mode._fills]      # innermost first, each within the next
    assert all(a[0] < b[0] < b[1] < a[1] for b, a in zip(spans, spans[1:]))


def test_map_mode_gives_a_fill_its_childrens_reads_and_whether_its_value_holds_state(monkeypatch):
    """What a child started during a fill read is the fill's (and its unit's); a fill whose value can hold state (a
    dict a later hitter may memoise into) is not inert, one returning a number is."""
    map_mode = recording(monkeypatch)
    child = "import json, os\ndef spawn(n):\n    with open(os.environ['DISK_CACHE_JOURNAL'], 'a') as f:\n" \
        f"        f.write(json.dumps({{'files': [{str(REPO / 'README.md')!r}], 'versions': {{}}}}) + '\\n')\n" \
        "    return {}\n"
    assert cached(map_mode, "tensor_engine.fake", child, "spawn")(1) == {}
    assert cached(map_mode, "tensor_engine.fake", "def count(n):\n    return n\n", "count")(1) == 1
    spawned, counted = map_mode._fills
    assert "README.md" in spawned["deps"] and "README.md" in map_mode._files["unit:u"]
    assert (spawned["inert"], counted["inert"]) == (False, True)
    assert "README.md" not in counted["deps"]


def test_map_mode_tracks_the_machinerys_caches_and_marks_a_miss_on_another_thread(monkeypatch):
    """A cache over the suite's machinery (`tests.disk_cache`'s entries) is tracked, one over a third-party function is
    not; a miss on another thread is a fill whose code went unseen."""
    map_mode = recording(monkeypatch)
    machinery = cached(map_mode, "tests.disk_cache", "def entry(n):\n    return n\n", "entry")
    outside = cached(map_mode, "json.fake", "def entry(n):\n    return n\n", "entry")
    assert id(machinery) in map_mode._caches and id(outside) not in map_mode._caches
    worker = threading.Thread(target=machinery, args=(1,))
    worker.start()
    worker.join()
    assert [(fill["fill"], fill["deps"]) for fill in map_mode._fills] == [(id(machinery), {premerge.FORKED})]
    hitter = bucket("hitter", ["hitter"], (0, 1 << 62), hits=[id(machinery)])
    assert premerge.shared([*map_mode._fills, hitter])["hitter"] == {"hitter", premerge.FORKED}


def test_map_mode_keys_a_code_object_only_by_a_scope_of_its_file():
    """A code object whose ``co_qualname`` has no scope around its first line (``global`` in a nested def, code
    compiled under the file's name) depends on its whole file."""
    from tests import map_mode
    code = premerge.select.__code__
    assert map_mode._dependency(code.co_filename, "select", code.co_firstlineno) == "tools/premerge.py::select"
    assert map_mode._dependency(code.co_filename, "select", 1) == "tools/premerge.py"
    assert map_mode._dependency(code.co_filename, "nowhere", code.co_firstlineno) == "tools/premerge.py"


def test_a_read_outside_any_unit_is_its_reading_modules(monkeypatch):
    """A read the run's machinery relays is its caller's; one by the machinery alone (the scheduler's tables, here a
    thread whose stack holds no other repository module) is not recorded."""
    from tests import map_mode
    monkeypatch.setattr(map_mode, "_import_reads", {})
    monkeypatch.setattr(map_mode, "_stack", [])
    data = str(REPO / "tests/golden/x.json")
    namespace = {"record": map_mode._Tee()}      # read_stamp's record, as its audit hook adds to it
    exec(compile(f"def relay():\n    record.add({data!r})\n", str(REPO / "tests/disk_cache.py"), "exec"), namespace)
    exec(compile("def read():\n    relay()\n", str(REPO / "tensor_engine/reader.py"), "exec"), namespace)
    namespace["read"]()
    alone = threading.Thread(target=namespace["relay"])
    alone.start()
    alone.join()
    assert map_mode._import_reads == {"tensor_engine/reader.py": {"tests/golden/x.json"}}
