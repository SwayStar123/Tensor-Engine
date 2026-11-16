"""The affected-test selection (`tools/affected_tests.py`) and the recorder behind its map (`tools/test_trace.py`)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools.affected_tests import STARTER, assemble, changed_scopes, full_reason, merged, module_names, select

TRACE = Path(__file__).resolve().parents[1] / "tools" / "test_trace.py"


def make_map(tests: dict) -> dict:
    """A map from {file: [(context, {kind: [entries]}, seconds)]}, the entries interned."""
    strings: list[str] = []
    return {"strings": strings,
            "tests": {f: [[c, {k: [_intern(strings, e) for e in v] for k, v in kinds.items()}, s] for c, kinds, s in contexts]
                      for f, contexts in tests.items()}}


def _intern(strings: list, entry: str) -> int:
    if entry not in strings:
        strings.append(entry)
    return strings.index(entry)


def test_modified_py_selects_the_suffix_from_its_first_hit():
    data = make_map({"tests/test_a.py": [("", {"code": ["m.py::f"]}, 1.0), ("tests/test_a.py::z", {}, 1.0),
                                         ("tests/test_a.py::a", {"code": ["n.py::f"]}, 2.0),
                                         ("tests/test_a.py::b", {"open": ["m.py"]}, 4.0),
                                         ("tests/test_a.py::c", {}, 8.0)]})
    assert select(data, {"n.py": "M"}, {}, set()) == (["tests/test_a.py::a", "tests/test_a.py::b", "tests/test_a.py::c"], 14.0, 16.0)
    assert select(data, {"m.py": "M"}, {}, set()) == (["tests/test_a.py"], 16.0, 16.0)
    data["tests"]["tests/test_a.py"][0][1] = {}
    assert select(data, {"m.py": "M"}, {}, set()) == (["tests/test_a.py::b", "tests/test_a.py::c"], 12.0, 16.0)


def test_hit_in_the_first_node_selects_the_whole_file():
    data = make_map({"tests/test_a.py": [("", {}, 1.0), ("tests/test_a.py::a", {"open": ["d.txt"]}, 2.0),
                                         ("tests/test_a.py::b", {}, 4.0)]})
    assert select(data, {"d.txt": "M"}, {}, set()) == (["tests/test_a.py"], 6.0, 7.0)


def test_unaffected_file_is_not_selected():
    data = make_map({"tests/test_a.py": [("", {"code": ["m.py"]}, 1.0), ("tests/test_a.py::a", {}, 2.0)]})
    assert select(data, {"other.py": "M"}, {}, set()) == ([], 0.0, 3.0)


UNIVERSE = [("code", "pkg/foo.py::f"), ("code", "pkg/__init__.py::<module>")] \
    + [(kind, entry) for kind in ("open", "probe") for entry in ("pkg/foo.py", "pkg/__init__.py", "d.txt")] \
    + [("list", entry) for entry in ("pkg", ".", "other")] \
    + [("import", entry) for entry in ("pkg.foo", "foo", "pkg", "bar")]
ADDED = {("probe", "pkg/foo.py"), ("list", "pkg"), ("list", "."), ("import", "pkg.foo"), ("import", "foo")}


@pytest.mark.parametrize("path, status, hit", [
    ("pkg/foo.py", "M", {("code", "pkg/foo.py::f"), ("open", "pkg/foo.py")}),
    ("d.txt", "M", {("open", "d.txt")}),
    ("pkg/foo.py", "A", ADDED),
    ("pkg/__init__.py", "A", {("probe", "pkg/__init__.py"), ("list", "pkg"), ("list", "."), ("import", "pkg")}),
    ("d.txt", "A", {("probe", "d.txt"), ("list", ".")}),
    ("pkg/foo.py", "D", ADDED | {("code", "pkg/foo.py::f"), ("open", "pkg/foo.py")}),
])
def test_records_a_change_hits(path, status, hit):
    """One file per record, so the selected files name exactly the records the change hits."""
    data = make_map({f"tests/test_{i}.py": [("", {}, 1.0), (f"{i}::a", {}, 1.0), (f"{i}::b", {kind: [entry]}, 1.0),
                                            (f"{i}::c", {}, 1.0)]
                     for i, (kind, entry) in enumerate(UNIVERSE)})
    selected = select(data, {path: status}, {}, set())[0]
    assert {UNIVERSE[int(n.split("::")[0])] for n in selected} == hit
    assert len(selected) == 2 * len(hit)


def test_module_names():
    assert module_names("tools/foo.py") == {"tools.foo", "foo"}
    assert module_names("pkg/__init__.py") == {"pkg"}


def test_opaque_context_is_selected_by_any_change():
    data = make_map({"tests/test_a.py": [("", {}, 1.0), ("tests/test_a.py::a", {"opaque": ["runs true"]}, 2.0),
                                         ("tests/test_a.py::b", {}, 4.0)],
                     "tests/test_b.py": [("", {"opaque": ["1 root reports"]}, 8.0)]})
    assert select(data, {"unnamed.txt": "A"}, {}, set()) == (["tests/test_a.py", "tests/test_b.py"], 14.0, 15.0)
    data["tests"]["tests/test_a.py"][0][1] = {"code": ["x.py::f"]}
    assert select(data, {"unnamed.txt": "M"}, {}, set()) == (["tests/test_a.py", "tests/test_b.py"], 14.0, 15.0)


def test_changed_test_file_is_left_out_of_the_selection():
    data = make_map({"tests/test_a.py": [("", {"code": ["m.py::f"]}, 1.0)],
                     "tests/test_b.py": [("", {"code": ["m.py::f"]}, 2.0)]})
    changed = {"m.py": "M", "tests/test_a.py": "M"}
    assert select(data, changed, {}, {"tests/test_a.py"}) == (["tests/test_b.py"], 2.0, 3.0)


def test_changed_test_file_outside_touched_is_selected_whole_even_without_a_map_entry():
    data = make_map({"tests/test_a.py": [("", {"code": ["m.py::f"]}, 1.0), ("tests/test_a.py::a", {}, 2.0)]})
    assert select(data, {"tests/test_a.py": "M"}, {}, set()) == (["tests/test_a.py"], 3.0, 3.0)
    assert select(data, {"tests/test_new.py": "A", "tests/test_z.py": "M"}, {}, {"tests/test_z.py"}) == \
        (["tests/test_new.py"], 0.0, 3.0)
    assert select(data, {"tests/test_new.py": "A", "tests/test_a.py": "M"}, {}, set()) == \
        (["tests/test_a.py", "tests/test_new.py"], 3.0, 3.0)


def test_deleted_test_file_is_not_selected():
    data = make_map({"tests/test_a.py": [("", {}, 1.0)]})
    assert select(data, {"tests/test_old.py": "D"}, {}, set()) == ([], 0.0, 1.0)


def scoped_map() -> dict:
    return make_map({"tests/test_f.py": [("", {"code": ["m.py::f"]}, 1.0)],
                     "tests/test_g.py": [("", {"code": ["m.py::g"]}, 2.0)]})


def test_modified_py_hits_only_its_changed_scopes():
    data = scoped_map()
    assert select(data, {"m.py": "M"}, {"m.py": {"f"}}, set()) == (["tests/test_f.py"], 1.0, 3.0)
    assert select(data, {"m.py": "M"}, {"m.py": {"g"}}, set()) == (["tests/test_g.py"], 2.0, 3.0)
    assert select(data, {"m.py": "M"}, {"m.py": {"h"}}, set()) == ([], 0.0, 3.0)
    assert select(data, {"m.py": "M"}, {"m.py": set()}, set()) == ([], 0.0, 3.0)


def test_modified_py_without_scopes_hits_every_code_object():
    both = (["tests/test_f.py", "tests/test_g.py"], 3.0, 3.0)
    assert select(scoped_map(), {"m.py": "M"}, {}, set()) == both
    assert select(scoped_map(), {"m.py": "M"}, {"m.py": None}, set()) == both


def test_deleted_py_hits_every_code_object_whatever_the_scopes():
    both = (["tests/test_f.py", "tests/test_g.py"], 3.0, 3.0)
    assert select(scoped_map(), {"m.py": "D"}, {"m.py": set()}, set()) == both


def test_open_stays_per_path_under_scopes():
    data = make_map({"tests/test_a.py": [("", {"open": ["m.py"]}, 1.0)]})
    assert select(data, {"m.py": "M"}, {"m.py": set()}, set()) == (["tests/test_a.py"], 1.0, 1.0)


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
    assert changed_scopes(SRC, SRC.replace(old, new)) == expected


def test_changed_scopes_of_an_unparsable_version_is_none():
    assert changed_scopes(SRC, SRC + "def (:\n") is None
    assert changed_scopes("def (:\n", SRC) is None


def test_changed_scopes_of_an_added_or_removed_function_and_file():
    assert changed_scopes("X = 1\n", "X = 1\n\n\ndef h():\n    return 1\n") == {"<module>", "h"}
    assert changed_scopes("X = 1\n\n\ndef f():\n    return 1\n", "X = 1\n") == {"<module>", "f"}
    assert changed_scopes(None, "def f():\n    return 1\n") == {"<module>", "f"}
    assert changed_scopes("def f():\n    return 1\n", None) == {"<module>", "f"}


def test_merged_deleted_wins_and_added_is_kept():
    assert merged({"a": "M", "b": "A", "c": "D", "d": "A"}, {"a": "D", "c": "M", "d": "M", "e": "M"}) == \
        {"a": "D", "b": "A", "c": "D", "d": "A", "e": "M"}


@pytest.mark.parametrize("path", ["conftest.py", "tests/conftest.py", "a/b/conftest.py", "pyproject.toml", "requirements.txt",
                                  "requirements-dev.txt", "tests/golden/x/y.json", "formal/TensorEngine/Generated/A.lean",
                                  "formal/TensorEngine/Rules/Gen.lean"])
def test_full_tier_paths(path):
    assert full_reason(path) is not None


@pytest.mark.parametrize("path", ["tensor_engine/x.py", "docs/todo.md", "formal/TensorEngine/Rules/Other.lean",
                                  "tests/test_x.py", "requirements.md"])
def test_other_paths_select_by_the_map(path):
    assert full_reason(path) is None


def report(out: Path, name: str, spawn: str, records: dict, seconds: dict | None = None) -> None:
    (out / f"{name}.json").write_text(json.dumps({"spawn": spawn, "records": records, "seconds": seconds or {}}))


def test_assemble_merges_a_child_into_its_context(tmp_path):
    report(tmp_path, "root-1", "root", {"": {"code": ["a.py"], "spawn": ["root.1.0"]}, "t1": {"open": ["x"]}}, {"t1": 1.5})
    report(tmp_path, "root.1.0-2", "root.1.0", {"": {"code": ["b.py", "a.py"]}, "t1": {"probe": ["y"]}})
    assert assemble(tmp_path) == ([("", {"code": ["a.py", "b.py"]}, 0.0), ("t1", {"open": ["x"], "probe": ["y"]}, 1.5)], [])


def test_assemble_marks_a_child_without_report_opaque(tmp_path):
    report(tmp_path, "root-1", "root", {"": {}, "t1": {"spawn": ["root.1.0"]}})
    assert assemble(tmp_path) == ([("", {}, 0.0), ("t1", {"opaque": ["a python child wrote no report"]}, 0.0)], [])


@pytest.mark.parametrize("roots", [0, 2])
def test_assemble_without_a_unique_root_is_one_opaque_context(tmp_path, roots):
    for i in range(roots):
        report(tmp_path, f"root-{i}", "root", {"": {"code": ["a.py"]}})
    report(tmp_path, "root.1.0-9", "root.1.0", {"": {}})
    note = f"{roots} root reports"
    assert assemble(tmp_path) == ([("", {"opaque": [note]}, 0.0)], [note])


# the recorder, end to end: a real process started with the starter line (no .pth)

@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "sub").mkdir(parents=True)
    (root / "mod.py").write_text("def f():\n    return 1\n")
    (root / "later.py").write_text("def g():\n    return 2\n")
    (root / "data.txt").write_text("data")
    (root / "more.txt").write_text("more")
    (tmp_path / "out").mkdir()
    return root


def trace(repo: Path, script: str) -> tuple[Path, dict]:
    """Run ``script`` under the recorder; the out directory and the root process' report."""
    out = repo.parent / "out"
    env = {**os.environ, "TE_TRACE_OUT": str(out), "TE_TRACE_SPAWN": "root", "TE_TRACE_CONTEXT": "",
           "TE_TRACE_MODULE": str(TRACE), "TE_TRACE_ROOT": str(repo.resolve())}
    # -S: no site, so no starter of an enclosing map build; through sh, so that build's recorder leaves env alone
    code = STARTER + "import os, sys, subprocess\nR = sys.modules['tools.test_trace'].RECORDER\nroot = os.environ['TE_TRACE_ROOT']\n"
    subprocess.run(["sh", "-c", 'exec "$@"', "sh", sys.executable, "-S", "-c", code + script], env=env, check=True)
    reports = [json.loads(p.read_text()) for p in out.glob("root-*.json")]
    assert len(reports) == 1
    return out, reports[0]


def test_recorder_records_each_context_once(repo):
    _, rep = trace(repo, """
sys.path.insert(0, root)
import mod
mod.f()
open(root + '/data.txt').read()
open(root + '/data.txt').read()
os.path.exists(root + '/missing')
os.listdir(root + '/sub')
R.switch('t1')
import later
later.g()
open(root + '/data.txt').read()
open(root + '/more.txt').read()
os.path.exists(root + '/missing')
os.listdir(root + '/sub')
""")
    records = rep["records"]
    assert list(records) == ["", "t1"]
    assert records[""]["code"] == ["mod.py::<module>", "mod.py::f"]
    assert records[""]["open"] == ["mod.py", "data.txt"]
    assert records[""]["probe"] == ["missing"]
    assert records[""]["list"] == ["sub"]
    assert "mod" in records[""]["import"] and "later" not in records[""]["import"]
    assert records["t1"]["code"] == ["later.py::<module>", "later.py::g"]
    assert records["t1"]["open"] == ["later.py", "more.txt"]
    assert records["t1"]["import"] == ["later"]
    assert set(records["t1"]) == {"code", "open", "import"}


def test_traced_python_child_reports_under_the_parents_context(repo):
    child = STARTER + "open(os.environ['TE_TRACE_ROOT'] + '/data.txt').read()\n"
    out, rep = trace(repo, f"R.switch('t1')\nsubprocess.run([sys.executable, '-S', '-c', {child!r}], env=os.environ, check=True)\n")
    [spawn] = rep["records"]["t1"]["spawn"]
    assert re.fullmatch(r"root\.\d+\.0", spawn)
    [path] = out.glob(f"{spawn}-*.json")
    assert json.loads(path.read_text())["records"] == {"t1": {"open": ["data.txt"]}}
    contexts, problems = assemble(out)
    assert problems == []
    assert [c for c, _, _ in contexts] == ["", "t1"]
    assert contexts[1][1]["open"] == ["data.txt"]
    assert all("opaque" not in kinds for _, kinds, _ in contexts)


def test_python_child_without_the_recorder_makes_its_context_opaque(repo):
    out, rep = trace(repo, "R.switch('t1')\n"
                     "env = {k: v for k, v in os.environ.items() if k != 'TE_TRACE_OUT'}\n"
                     "subprocess.run([sys.executable, '-S', '-c', 'pass'], env=env, check=True)\n")
    assert len(rep["records"]["t1"]["spawn"]) == 1
    contexts, problems = assemble(out)
    assert problems == []
    assert contexts[1][1]["opaque"] == ["a python child wrote no report"]
    assert "opaque" not in contexts[0][1]


def test_other_programs_are_opaque_unless_blind(repo):
    _, rep = trace(repo, """
for program in ('uname', 'ldconfig'):
    try:
        subprocess.run([program, '--version'], capture_output=True)
    except FileNotFoundError:
        pass
R.switch('t1')
subprocess.run(['true'], check=True)
""")
    assert "opaque" not in rep["records"][""]
    assert rep["records"]["t1"]["opaque"] == ["runs true"]
