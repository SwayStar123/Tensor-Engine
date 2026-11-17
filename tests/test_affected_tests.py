"""The affected-test selection (`tools/affected_tests.py`) and the recorder behind its map (`tools/test_trace.py`)."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import affected_tests
from tools.affected_tests import (assemble, changed_scopes, drift, environment, full_reason, ignored_state, load,
                                  machine, module_names, plan, save, scoped_change, select)

TRACE = Path(__file__).resolve().parents[1] / "tools" / "test_trace.py"


def make_map(tests: dict, commit: str = "c", environment: dict | None = None) -> dict:
    """A map from {file: (seconds, {kind: [entries]})}, the entries interned."""
    strings: list[str] = []
    for _, kinds in tests.values():
        strings += [e for v in kinds.values() for e in v if e not in strings]
    return {"version": 4, "commit": commit, "seconds": 0, "strings": strings,
            "environment": environment or {**machine(), "plugins": affected_tests.plugins(), "distributions": {},
                                           "absent": [], "ignored": {}},
            "tests": {f: {"seconds": s, "records": {k: [strings.index(e) for e in v] for k, v in kinds.items()}}
                      for f, (s, kinds) in tests.items()}}


UNIVERSE = [("code", "pkg/foo.py::f"), ("code", "pkg/__init__.py::<module>")] \
    + [(kind, entry) for kind in ("open", "probe") for entry in ("pkg/foo.py", "pkg/__init__.py", "d.txt")] \
    + [("list", entry) for entry in ("pkg", ".", "other")] \
    + [("import", entry) for entry in ("pkg.foo", "foo", "pkg", "bar")]
FOO = {("code", "pkg/foo.py::f"), ("open", "pkg/foo.py"), ("probe", "pkg/foo.py"), ("list", "pkg"), ("list", "."),
       ("import", "pkg.foo"), ("import", "foo")}


@pytest.mark.parametrize("path, status, hit", [
    ("pkg/foo.py", "M", {("code", "pkg/foo.py::f"), ("open", "pkg/foo.py"), ("probe", "pkg/foo.py")}),
    ("d.txt", "M", {("open", "d.txt"), ("probe", "d.txt")}),
    ("pkg/foo.py", "A", FOO),
    ("pkg/__init__.py", "A", {("code", "pkg/__init__.py::<module>"), ("open", "pkg/__init__.py"),
                              ("probe", "pkg/__init__.py"), ("list", "pkg"), ("list", "."), ("import", "pkg")}),
    ("d.txt", "A", {("open", "d.txt"), ("probe", "d.txt"), ("list", ".")}),
    ("pkg/foo.py", "D", FOO),
])
def test_records_a_change_hits(path, status, hit):
    """One file per record, so the selected files name exactly the records the change hits."""
    data = make_map({f"tests/test_{i}.py": (1.0, {kind: [entry]}) for i, (kind, entry) in enumerate(UNIVERSE)})
    selected, chosen, total = select(data, {path: status}, {}, set())
    assert {UNIVERSE[int(n[len("tests/test_"):-len(".py")])] for n in selected} == hit
    assert (len(selected), chosen, total) == (len(hit), float(len(hit)), float(len(UNIVERSE)))


def test_module_names():
    assert module_names("tools/foo.py") == {"tools.foo", "foo"}
    assert module_names("pkg/__init__.py") == {"pkg"}


def scoped_map() -> dict:
    return make_map({"tests/test_f.py": (1.0, {"code": ["m.py::f"]}), "tests/test_g.py": (2.0, {"code": ["m.py::g"]}),
                     "tests/test_o.py": (4.0, {"open": ["m.py"]})})


@pytest.mark.parametrize("scoped, expected", [
    ({}, (["tests/test_f.py", "tests/test_g.py", "tests/test_o.py"], 7.0)),
    ({"m.py": None}, (["tests/test_f.py", "tests/test_g.py", "tests/test_o.py"], 7.0)),
    ({"m.py": {"f"}}, (["tests/test_f.py", "tests/test_o.py"], 5.0)),
    ({"m.py": {"g", "h"}}, (["tests/test_g.py", "tests/test_o.py"], 6.0)),
    ({"m.py": {"h"}}, (["tests/test_o.py"], 4.0)),
    ({"m.py": set()}, (["tests/test_o.py"], 4.0)),
], ids=["unscoped", "none", "f", "g and unknown", "unknown", "empty"])
def test_modified_py_hits_only_its_changed_scopes_and_every_open(scoped, expected):
    selected, chosen, total = select(scoped_map(), {"m.py": "M"}, scoped, set())
    assert ((selected, chosen), total) == (expected, 7.0)


def test_deleted_py_hits_every_code_object_whatever_the_scopes():
    assert select(scoped_map(), {"m.py": "D"}, {"m.py": set()}, set()) == \
        (["tests/test_f.py", "tests/test_g.py", "tests/test_o.py"], 7.0, 7.0)


def test_opaque_file_is_selected_by_any_change():
    data = make_map({"tests/test_a.py": (2.0, {"opaque": ["runs true"], "code": ["x.py::f"]}),
                     "tests/test_b.py": (8.0, {"opaque": ["1 processes ended without their report"]}),
                     "tests/test_c.py": (1.0, {"code": ["y.py::f"]})})
    assert select(data, {"unnamed.txt": "A"}, {}, set()) == (["tests/test_a.py", "tests/test_b.py"], 10.0, 11.0)
    assert select(data, {"unnamed.txt": "M"}, {}, {"tests/test_a.py"}) == (["tests/test_b.py"], 8.0, 11.0)


def test_unaffected_file_is_not_selected():
    data = make_map({"tests/test_a.py": (3.0, {"code": ["m.py::f"]})})
    assert select(data, {"other.py": "M"}, {}, set()) == ([], 0.0, 3.0)


def test_touched_files_are_left_out_and_other_changed_test_files_are_selected():
    data = make_map({"tests/test_a.py": (1.0, {"code": ["m.py::f"]}), "tests/test_b.py": (2.0, {"code": ["m.py::f"]})})
    assert select(data, {"m.py": "M", "tests/test_a.py": "M"}, {}, {"tests/test_a.py"}) == (["tests/test_b.py"], 2.0, 3.0)
    assert select(data, {"tests/test_b.py": "M"}, {}, set()) == (["tests/test_b.py"], 2.0, 3.0)
    assert select(data, {"tests/test_new.py": "A", "tests/test_z.py": "M"}, {}, {"tests/test_z.py"}) == \
        (["tests/test_new.py"], 0.0, 3.0)
    assert select(data, {"tests/test_new.py": "A", "tests/test_a.py": "M"}, {}, set()) == \
        (["tests/test_a.py", "tests/test_new.py"], 1.0, 3.0)


def test_deleted_test_file_is_not_selected():
    data = make_map({"tests/test_a.py": (1.0, {})})
    assert select(data, {"tests/test_old.py": "D"}, {}, set()) == ([], 0.0, 1.0)


SRC = """\
import os
X = 1


def f(a=1):
    \"\"\"doc\"\"\"
    def g(b=1):
        return 1
    return (lambda: 1)() + a


@deco
def h():
    return 1


class C:
    k = 1

    def m(self):
        return 1
"""


@pytest.mark.parametrize("old, new, expected", [
    ("def m(self):\n        return 1", "def m(self):\n        return 2", {"C.m"}),
    ('"""doc"""', '"""other"""', {"<module>"}),
    ("def f(a=1)", "def f(a=2)", {"<module>"}),
    ("@deco\n", "@other\n", {"<module>"}),
    ("        return 1\n    return (", "        return 2\n    return (", {"f.<locals>.g"}),
    ("def g(b=1)", "def g(b=2)", {"f"}),
    ("def f(a=1)", "Y = 2\n\n\n# note\n\ndef f(a=1)", {"<module>"}),
    ("def f(a=1)", "\n\n# moved\n\ndef f(a=1)", set()),
    ("X = 1\n", "X = 1  # note\n", set()),
    ("(lambda: 1)()", "(lambda: 2)()", {"f"}),
    ("    k = 1\n", "    k = 2\n", {"C"}),
], ids=["method body", "docstring", "default", "decorator", "nested body", "nested header", "inserted statement",
        "moved down", "comment", "lambda", "class attribute"])
def test_changed_scopes_names_exactly_the_code_objects_whose_own_source_changed(old, new, expected):
    assert changed_scopes(SRC.encode(), SRC.replace(old, new).encode()) == expected


def test_changed_scopes_of_a_nested_def_declared_global_is_none():
    old = b"def f():\n    global g\n\n    def g():\n        return 1\n"
    assert changed_scopes(old, old.replace(b"1", b"2")) is None
    assert changed_scopes(b"", old) is None


def test_changed_scopes_of_a_function_turned_into_a_generator_includes_its_enclosing_scope():
    old = "def h():\n    return 1\n"
    assert changed_scopes(SRC.encode(), SRC.replace(old, old + "    yield\n").encode()) == {"<module>", "h"}
    assert changed_scopes(SRC.encode(), SRC.replace(old, old + "    return (yield)\n").encode()) == {"<module>", "h"}
    assert changed_scopes(SRC.encode(), SRC.replace(old, "def h():\n    return (lambda: (yield))\n").encode()) == {"h"}


def test_changed_scopes_of_an_unparsable_version_is_none():
    assert changed_scopes(SRC.encode(), (SRC + "def (:\n").encode()) is None
    assert changed_scopes(b"def (:\n", SRC.encode()) is None


def test_changed_scopes_of_an_added_or_removed_function_and_file():
    assert changed_scopes(b"X = 1\n", b"X = 1\n\n\ndef h():\n    return 1\n") == {"<module>", "h"}
    assert changed_scopes(b"X = 1\n\n\ndef f():\n    return 1\n", b"X = 1\n") == {"<module>", "f"}
    assert changed_scopes(None, b"def f():\n    return 1\n") == {"<module>", "f"}
    assert changed_scopes(b"def f():\n    return 1\n", None) == {"<module>", "f"}


def test_scoped_change_is_the_union_over_later_sides_and_none_if_any_is_none():
    one, two, three = (f"def f():\n    return 1\n\n\ndef g():\n    return {a}\n".replace("1\n\n", f"{b}\n\n", 1).encode()
                       for a, b in ((1, 1), (1, 2), (2, 2)))
    assert scoped_change([one, two, three]) == {"f", "g"}
    assert scoped_change([one, one]) == set()
    assert scoped_change([one, two, b"def (:\n"]) is None
    assert scoped_change([one, None]) == {"<module>", "f", "g"}


@pytest.mark.parametrize("path", ["conftest.py", "tests/conftest.py", "pyproject.toml", "setup.py", "setup.cfg",
                                  "pytest.ini", "tox.ini", "MANIFEST.in", "requirements.txt", "requirements-dev.txt"])
def test_full_reason_of_configuration_and_requirements(path):
    assert full_reason(path, [b"x = 1\n", b"x = 2\n"]) == "configuration or requirements"


def test_full_reason_of_goldens():
    assert full_reason("tests/golden/x/y.json", [b"{}", b"[]"]) == "goldens"


@pytest.mark.parametrize("sides", [
    [b"-- Generated by tool\n", b"theorem t\n"], [None, b"-- DO NOT EDIT\n"], [b"-- do not edit\n", None],
    [b"x" * 200 + b"generated by", b"y"],
])
def test_full_reason_of_a_generated_header_on_either_side(sides):
    assert full_reason("formal/TensorEngine/Generated/A.lean", sides) == "a generated file"


@pytest.mark.parametrize("path, sides", [
    ("formal/TensorEngine/Rules/Other.lean", [b"theorem t : 1 = 1 := rfl\n", b"theorem t : 2 = 2 := rfl\n"]),
    ("formal/TensorEngine/Generated/A.lean", [b"theorem t\n", None]),
    ("tests/test_x.py", [None, b"def test_x():\n    pass\n"]),
    ("requirements.md", [b"# generate by hand\n" + b" " * 300 + b"generated by", b"b"]),
    ("docs/todo.md", [None, None]),
])
def test_full_reason_is_none_for_other_files(path, sides):
    assert full_reason(path, sides) is None


def process(out: Path, pid: int, records: dict | None = None) -> None:
    """A process' marker and, if ``records``, its report."""
    (out / f"{pid}-ab.start").touch()
    if records is not None:
        (out / f"{pid}-ab.json").write_text(json.dumps(records))


def test_assemble_merges_the_reports_of_a_files_processes(tmp_path):
    process(tmp_path, 1, {"code": ["a.py::f"], "open": ["x"]})
    process(tmp_path, 2, {"code": ["b.py::f", "a.py::f"], "probe": ["y"]})
    assert assemble(tmp_path, 0, 1) == {"code": {"a.py::f", "b.py::f"}, "open": {"x"}, "probe": {"y"}}


@pytest.mark.parametrize("starts, note", [(1, "1 processes ended without their report"),
                                          (2, "2 processes ended without their report")])
def test_assemble_marks_processes_without_a_report_opaque(tmp_path, starts, note):
    process(tmp_path, 1, {"open": ["x"]})
    for pid in range(10, 10 + starts):
        process(tmp_path, pid)
    assert assemble(tmp_path, 0, 1) == {"open": {"x"}, "opaque": {note}}


def test_assemble_marks_a_file_whose_pytest_process_left_no_report_opaque(tmp_path):
    process(tmp_path, 2, {"open": ["x"]})
    assert assemble(tmp_path, 0, 1) == {"open": {"x"}, "opaque": {"the pytest process left no report"}}
    assert assemble(tmp_path, 0, 2) == {"open": {"x"}}


@pytest.mark.parametrize("status, opaque", [(0, None), (5, None), (1, "pytest exit status 1"),
                                            (2, "pytest exit status 2"), (-9, "pytest exit status -9"),
                                            (None, "pytest exit status None")])
def test_assemble_marks_an_exit_status_other_than_pass_or_nothing_selected_opaque(tmp_path, status, opaque):
    process(tmp_path, 1, {"open": ["x"]})
    assert assemble(tmp_path, status, 1) == {"open": {"x"}, **({"opaque": {opaque}} if opaque else {})}


def test_assemble_matches_each_spawned_pid_with_a_marker_of_that_pid_and_drops_the_spawn_kind(tmp_path):
    process(tmp_path, 1, {"spawn": ["2", "3"], "open": ["x"]})
    process(tmp_path, 2, {})
    assert assemble(tmp_path, 0, 1) == {"open": {"x"}, "opaque": {"a python child expected to report never started"}}
    process(tmp_path, 3, {})
    assert assemble(tmp_path, 0, 1) == {"open": {"x"}}


def test_assemble_does_not_take_a_marker_of_another_pid_for_the_spawned_child(tmp_path):
    process(tmp_path, 1, {"spawn": ["5"]})
    process(tmp_path, 25, {})
    assert assemble(tmp_path, 0, 1) == {"opaque": {"a python child expected to report never started"}}


# the recorder, end to end: a real process started with the recorder (no .pth)

BOOT = ("import importlib.util, os, sys, subprocess\n"
        "spec = importlib.util.spec_from_file_location('test_trace', os.environ['TE_TRACE_MODULE'])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "module.start()\n"
        "root = os.environ['TE_TRACE_ROOT']\n"
        "sys.path.insert(0, root)\n")
MOD = """\
import importlib
import os

ROOT = os.environ['TE_TRACE_ROOT']


class C:
    def m(self):
        return 1


def f():
    return 1


def read():
    return open(ROOT + '/data.txt').read()


def probe():
    return os.path.exists(ROOT + '/missing')


def listing():
    return os.listdir(ROOT)


def lookup():
    try:
        importlib.import_module('absent')
    except ModuleNotFoundError:
        pass


def relative():
    os.chdir(ROOT + '/sub')
    return open('inner.txt').read()
"""


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "sub").mkdir(parents=True)
    (root / "mod.py").write_text(MOD)
    (root / "later.py").write_text("def g():\n    return 2\n")
    (root / "data.txt").write_text("data")
    (root / "sub" / "inner.txt").write_text("inner")
    (tmp_path / "out").mkdir()
    return root


def trace(repo: Path, script: str) -> Path:
    """Run ``script`` in a process under the recorder; its out directory."""
    out = repo.parent / "out"
    env = {**os.environ, "TE_TRACE_OUT": str(out), "TE_TRACE_MODULE": str(TRACE), "TE_TRACE_ROOT": str(repo.resolve())}
    # -S: no site, so no .pth of an enclosing map build; through sh, so that build's recorder leaves the call alone
    subprocess.run(["sh", "-c", 'exec "$@"', "sh", sys.executable, "-S", "-c", BOOT + script], env=env, check=True)
    return out


def only_report(out: Path) -> dict:
    [path] = out.glob("*.json")
    assert (out / f"{path.stem}.start").exists()
    return json.loads(path.read_text())


def test_recorder_records_code_opens_probes_listings_and_lookups(repo):
    records = only_report(trace(repo, """
import mod
mod.f()
mod.C().m()
mod.read()
mod.probe()
mod.listing()
mod.lookup()
import later
later.g()
mod.relative()
"""))
    assert records["code"] == ["later.py::<module>", "later.py::g", "mod.py::<module>", "mod.py::C",
                               "mod.py::C.m", "mod.py::f", "mod.py::listing", "mod.py::lookup", "mod.py::probe",
                               "mod.py::read", "mod.py::relative"]
    assert records["open"] == ["data.txt", "sub/inner.txt"]
    assert records["probe"] == ["missing"]
    assert records["list"] == ["."]
    assert {"mod", "later", "absent"} <= set(records["import"])
    assert "opaque" not in records


@pytest.mark.parametrize("child, note", [
    ("subprocess.run([sys.executable, '-c', 'pass'], env={k: v for k, v in os.environ.items() if k != 'TE_TRACE_OUT'})",
     "a python child without the trace"),
    ("subprocess.run([sys.executable, '-S', '-c', 'pass'], env=os.environ)", "a python child without the trace"),
    ("subprocess.run(['true'])", "runs true"),
    ("subprocess.run(['uname'], capture_output=True)", None),
])
def test_recorder_marks_what_it_cannot_see_opaque(repo, child, note):
    records = only_report(trace(repo, child + "\n"))
    assert records.get("opaque") == ([note] if note else None)


FAKE_RUNNER = ("fake = {}\n"
               "exec(compile('def run(call):\\n    return call()\\n', '/site/_pytest/fake.py', 'exec'), fake)\n")


@pytest.mark.parametrize("script, expected", [
    ("import threading, pathlib\n"
     "t = threading.Thread(target=pathlib.Path(root, 'data.txt').read_text)\nt.start()\nt.join()\n",
     ["data.txt"]),
    ("import atexit, pathlib\natexit.register(pathlib.Path(root, 'data.txt').read_text)\n", ["data.txt"]),
    ("import linecache\n" + FAKE_RUNNER + "fake['run'](lambda: linecache.getline(root + '/data.txt', 1))\n",
     ["data.txt"]),
    (FAKE_RUNNER + "fake['run'](lambda: open(root + '/data.txt').read())\n", []),
    ("import pathlib\n" + FAKE_RUNNER + "fake['run'](pathlib.Path(root, 'data.txt').read_text)\n", []),
], ids=["thread target", "atexit handler", "source cache under the runner", "runner read", "runner path read"])
def test_recorder_skips_a_read_only_when_the_runner_alone_makes_it(repo, script, expected):
    records = only_report(trace(repo, script))
    assert records.get("open", []) == expected


def test_recorder_records_a_read_under_the_runner_when_repository_code_is_on_the_stack(repo):
    records = only_report(trace(repo, FAKE_RUNNER + "import mod\nfake['run'](mod.read)\n"))
    assert records["open"] == ["data.txt"]


@pytest.mark.parametrize("env", ["os.environ", "dict(os.environ)", "None"])
def test_a_traced_python_child_writes_its_own_report_and_a_marker_named_by_the_pid_its_parent_recorded(repo, env):
    child = BOOT + "import mod\nmod.read()\n"
    out = trace(repo, f"subprocess.run([sys.executable, '-c', {child!r}], env={env}, check=True)\n")
    reports = {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}
    assert {p.stem for p in out.glob("*.start")} == set(reports) and len(reports) == 2
    [(parent, mine)] = [(s, r) for s, r in reports.items() if "open" not in r]
    [(kid, theirs)] = [(s, r) for s, r in reports.items() if "open" in r]
    assert theirs["open"] == ["data.txt"]
    assert theirs["code"] == ["mod.py::<module>", "mod.py::C", "mod.py::read"]
    assert "opaque" not in theirs and "opaque" not in mine
    assert mine["spawn"] == [kid.split("-")[0]]
    assert (out / f"{kid}.start").read_text() == ""
    merged = assemble(out, 0, int(parent.split("-")[0]))
    assert merged["open"] == {"data.txt"} and "opaque" not in merged and "spawn" not in merged


def test_a_python_child_that_does_not_trace_itself_leaves_its_pid_unmet(repo, tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text("def start():\n    pass\n")
    env = f"{{**os.environ, 'TE_TRACE_MODULE': {str(stub)!r}}}"
    out = trace(repo, f"subprocess.run([sys.executable, '-c', 'pass'], env={env}, check=True)\n")
    [path] = out.glob("*.json")
    assert len(json.loads(path.read_text())["spawn"]) == 1 and len(list(out.glob("*.start"))) == 1
    assert assemble(out, 0, int(path.stem.split("-")[0])) == {
        "opaque": {"a python child expected to report never started"}}


@pytest.mark.parametrize("env", ["os.environ", "mine", "None"])
def test_the_recorder_leaves_the_environment_of_a_python_child_alone(repo, env):
    script = ("mine = dict(os.environ)\nbefore = dict(os.environ), dict(mine)\n"
              f"subprocess.run([sys.executable, '-c', 'pass'], env={env}, check=True)\n"
              "assert (dict(os.environ), mine) == before\n"
              "assert 'TE_TRACE_EXPECT' not in os.environ and 'TE_TRACE_EXPECT' not in mine\n")
    trace(repo, script)


# plan, end to end in a temporary git repository

M_PY = "X = 1\n\n\ndef f():\n    return 1\n\n\ndef g():\n    return 2\n"
MAP = {"tests/test_f.py": (1.5, {"code": ["m.py::<module>", "m.py::f"]}),
       "tests/test_g.py": (2.5, {"code": ["m.py::<module>", "m.py::g"]})}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(root: Path, files: dict[str, str]) -> str:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "c")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A git repository with a map at its first commit; (root, that commit)."""
    root = tmp_path / "project"
    root.mkdir()
    git(root, "init", "-q")
    first = commit(root, {"m.py": M_PY, "tests/test_f.py": "", "tests/test_g.py": "", "tests/test_claims_a.py": "",
                          "tests/test_lean_differential_a.py": "", "formal/Basic.lean": "theorem t : 1 = 1 := rfl\n"})
    monkeypatch.setattr(affected_tests, "ROOT", root)
    monkeypatch.setattr(affected_tests, "LOCAL", tmp_path / "maps")
    monkeypatch.setattr(affected_tests, "remote_commits", lambda: [])
    save(make_map(MAP, first))
    return root, first


def test_plan_selects_exactly_the_files_that_ran_the_edited_function(project):
    root, first = project
    head = commit(root, {"m.py": M_PY.replace("return 1", "return 10")})
    assert plan(first, head, None, 50) == {"selected": ["tests/test_f.py"], "touched": [], "lean": False, "reasons": [],
                                           "seconds": (1.5, 4.0), "map": first, "distance": 0}


def test_plan_of_a_configuration_change_is_the_full_tier_with_its_reason(project):
    root, first = project
    head = commit(root, {"conftest.py": "x = 1\n"})
    assert plan(first, head, None, 50) == {"selected": None, "touched": [], "lean": False,
                                           "reasons": ["conftest.py (configuration or requirements)"]}


def test_plan_of_a_far_map_is_the_full_tier(project):
    root, first = project
    commit(root, {"a.txt": "1"})
    base = commit(root, {"a.txt": "2"})
    assert plan(base, base, None, 1)["reasons"] == [f"the map {first[:12]} is 2 commits from the base (limit 1)"]
    assert plan(base, base, None, 2)["distance"] == 2


def test_plan_of_an_unrelated_map_is_the_full_tier(project, tmp_path):
    root, first = project
    orphan = git(root, "commit-tree", "HEAD^{tree}", "-m", "x")
    path = save(make_map(MAP, orphan))
    assert plan(first, first, path, 50) == {"selected": None, "touched": [], "lean": False,
                                            "reasons": [f"the map {orphan[:12]} is unrelated to the base"]}
    (path.parent / f"{first}.json.gz").unlink()
    path.rename(path.parent / "x.json.gz")
    assert plan(first, first, None, 50)["reasons"] == ["no map at a commit related to the base"]


def test_plan_of_an_environment_other_than_the_maps_is_the_full_tier(project):
    root, first = project
    save(make_map(MAP, first, {**machine(), "python": "0.0.0", "plugins": affected_tests.plugins(),
                               "distributions": {"no-such-distribution": "1.0"}, "absent": [], "ignored": {}}))
    assert plan(first, first, None, 50)["reasons"] == [
        f"the environment differs from the map's (python 0.0.0 -> {machine()['python']}, "
        "no-such-distribution 1.0 -> None; pip install no-such-distribution==1.0)"]


def test_plan_leaves_out_a_selected_file_that_does_not_exist_at_head(project):
    root, first = project
    save(make_map({**MAP, "tests/test_gone.py": (1.0, {"code": ["m.py::f"]})}, first))
    head = commit(root, {"m.py": M_PY.replace("return 1", "return 10")})
    assert plan(first, head, None, 50)["selected"] == ["tests/test_f.py"]


def test_plan_of_a_change_under_formal_adds_the_lean_tests(project):
    root, first = project
    head = commit(root, {"formal/Basic.lean": "theorem t : 2 = 2 := rfl\n"})
    assert plan(first, head, None, 50) == {
        "selected": [], "touched": ["tests/test_claims_a.py", "tests/test_lean_differential_a.py"], "lean": True,
        "reasons": [], "seconds": (0.0, 4.0), "map": first, "distance": 0}


def test_plan_counts_the_changes_between_the_map_and_the_base(project):
    root, first = project
    base = commit(root, {"m.py": M_PY.replace("return 2", "return 20")})
    head = commit(root, {"docs/x.md": "note\n"})
    assert plan(base, base, None, 50)["selected"] == ["tests/test_g.py"]
    assert plan(base, head, None, 50) == {"selected": ["tests/test_g.py"], "touched": [], "lean": False, "reasons": [],
                                          "seconds": (2.5, 4.0), "map": first, "distance": 1}


def test_plan_passes_over_a_nearer_map_of_another_version_to_the_next(project):
    root, first = project
    base = commit(root, {"m.py": M_PY.replace("return 2", "return 20")})
    stale = affected_tests.local_path(base)
    save({**make_map(MAP, base), "version": affected_tests.VERSION - 1})
    assert plan(base, base, None, 50)["map"] == first
    assert not stale.exists()       # a local copy that cannot be used is dropped


def test_environment_lists_the_plugins_the_modules_not_findable_and_the_state_of_the_ignored_paths(monkeypatch):
    monkeypatch.setattr(affected_tests, "plugins", lambda: ["a", "b"])
    monkeypatch.setattr(affected_tests, "findable", lambda name: name != "ghost")
    monkeypatch.setattr(affected_tests, "ignored_state", lambda paths: {p: "state" for p in sorted(paths)})
    assert environment({"json.decoder", "ghost.sub", "ghost"}, {"y", "x"}) == {
        **machine(), "plugins": ["a", "b"], "distributions": {}, "absent": ["ghost"],
        "ignored": {"x": "state", "y": "state"}}


@pytest.fixture
def recorded():
    return {**machine(), "plugins": ["a"], "distributions": {}, "absent": ["ghost"], "ignored": {}}


def test_drift_is_empty_for_the_same_environment(recorded, monkeypatch):
    monkeypatch.setattr(affected_tests, "plugins", lambda: ["a"])
    monkeypatch.setattr(affected_tests, "findable", lambda name: False)
    assert drift(recorded) == []


def test_drift_reports_a_changed_plugin_set_and_an_absent_module_now_findable(recorded, monkeypatch):
    monkeypatch.setattr(affected_tests, "plugins", lambda: ["a", "b"])
    monkeypatch.setattr(affected_tests, "findable", lambda name: True)
    assert drift(recorded) == ["plugins ['a'] -> ['a', 'b']", "ghost now installed"]


@pytest.fixture
def ignoring(tmp_path, monkeypatch):
    """A git repository ignoring a file, a directory and a missing path; its root."""
    root = tmp_path / "ignoring"
    (root / "ignored_dir").mkdir(parents=True)
    git(root, "init", "-q")
    (root / ".gitignore").write_text("ignored.txt\nignored_dir/\ngone.txt\n")
    (root / "ignored.txt").write_text("hello")
    (root / "ignored_dir" / "b").write_text("")
    (root / "ignored_dir" / "a").write_text("")
    (root / "tracked.txt").write_text("t")
    monkeypatch.setattr(affected_tests, "ROOT", root)
    return root


def test_ignored_state_is_the_digest_of_a_file_the_listing_of_a_directory_and_none_for_a_missing_path(ignoring):
    assert ignored_state({"ignored.txt", "ignored_dir", "gone.txt", "tracked.txt", "unlisted.txt"}) == {
        "ignored.txt": hashlib.sha256(b"hello").hexdigest(), "ignored_dir": "a\0b", "gone.txt": None}


def test_ignored_state_of_no_paths_is_empty(ignoring):
    assert ignored_state(set()) == {}


@pytest.fixture
def ignored_recorded(ignoring):
    return {**machine(), "plugins": affected_tests.plugins(), "distributions": {}, "absent": [],
            "ignored": ignored_state({"ignored.txt", "ignored_dir", "gone.txt"})}


def test_drift_is_empty_while_the_ignored_paths_keep_their_state(ignored_recorded):
    assert drift(ignored_recorded) == []


@pytest.mark.parametrize("change, differs", [
    (lambda root: (root / "ignored.txt").write_text("changed"), ["ignored.txt differs"]),
    (lambda root: (root / "ignored_dir" / "c").write_text(""), ["ignored_dir differs"]),
    (lambda root: (root / "gone.txt").write_text("now here"), ["gone.txt differs"]),
    (lambda root: (root / ".gitignore").write_text("ignored_dir/\ngone.txt\n"), ["ignored.txt differs"]),
    (lambda root: (root / ".gitignore").write_text("ignored.txt\ngone.txt\n"), ["ignored_dir differs"]),
    (lambda root: (root / ".gitignore").write_text("ignored.txt\nignored_dir/\n"), ["gone.txt differs"]),
], ids=["file changed", "directory listing changed", "missing path appears", "file no longer ignored",
        "directory no longer ignored", "missing path no longer ignored"])
def test_drift_reports_a_changed_ignored_path_and_a_path_no_longer_ignored(ignoring, ignored_recorded, change, differs):
    change(ignoring)
    assert drift(ignored_recorded) == differs


@pytest.mark.parametrize("where, kept", [("maps", False), ("elsewhere", True)])
@pytest.mark.parametrize("content", [b"not gzip", gzip.compress(b'{"version": 0}')], ids=["unreadable", "version"])
def test_load_of_an_unusable_map_removes_it_only_from_the_local_directory(tmp_path, monkeypatch, where, kept, content):
    monkeypatch.setattr(affected_tests, "LOCAL", tmp_path / "maps")
    path = tmp_path / where / "x.json.gz"
    path.parent.mkdir()
    path.write_bytes(content)
    assert load(path) is None
    assert path.exists() is kept
