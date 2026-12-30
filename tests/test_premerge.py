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
    """Two units running the same function each record its file (one sysmon session per unit), a module fixture's
    files reach its users, and a unit hitting a cache another filled records what filling it executed."""
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "memo.py").write_text("import functools\nfrom tests import slope_null\n\n"
                                   "slope = functools.cache(slope_null.log_slope)\n")
    shared = ("import pytest\nfrom tests import schedule\n\n\n@pytest.fixture(scope='module')\ndef table():\n"
              "    from tests import child_process\n    return child_process.cores()\n\n\n")
    shared += "from memo import slope\n\n\n"
    unit_of, memo = "    assert schedule.unit_of('x::y') == 'x'\n", "    assert slope((1.0, 2.0), (1.0, 2.0)) > 0\n"
    (suite / "test_one.py").write_text(shared + "def test_one(table):\n" + unit_of + memo)
    (suite / "test_two.py").write_text(shared + "def test_two():\n" + unit_of)
    (suite / "test_three.py").write_text(shared + "def test_three():\n" + memo)     # hits test_one's entry
    (suite / "test_w0.py").write_text("import gc\nfrom tests.plants.map_mode import reading\n"
                                     "def test_fill():\n    assert reading() > 0\n    gc.freeze()\n")
    (suite / "test_w1.py").write_text("from tests.plants.map_mode import indirect\ndef test_hit(): assert indirect() > 0\n")
    for i, mode in enumerate(("cold", "warm", "plant", "no_lines", "off"), 2):
        (suite / f"test_w{i}.py").write_text("from tests.plants.map_mode import probe\n"
                                           f"def test_run(monkeypatch): probe({mode!r}, monkeypatch)\n")
    (suite / "test_load_helper.py").write_text(
        "from tests.plants import map_mode as m\nfolder = m.stage_helper()\n"
        "def test_load(tmp_path, monkeypatch): m.load_helper(folder, tmp_path, monkeypatch)\n")
    for case in ("invalidations", "forked", "root_change", "library_reader", "opposite",
                 "replacements", "use_helper", "conflict", "moved_owner", "build_child_errors",
                 "returned_child", "factory", "factory_before_restore", "aliases", "spellings", "dirfd"):
        (suite / f"test_{case}.py").write_text(f"from tests.plants.map_mode import {case} as test_{case}\n")

    setup = ("from tests.plants import map_mode as m\nfolder = m.tempfile.TemporaryDirectory(dir=m.read_stamp.REPO)\n"
             "path = m.Path(folder.name) / 'data'\npath.write_text('a')\n")
    (suite / "test_key.py").write_text(setup + "data = m.File(path)\nm.build_key(data)\n"
                                     "def test_hit(tmp_path, monkeypatch): m.key_hit(tmp_path, monkeypatch, data)\n")
    (suite / "test_by_path.py").write_text(
        setup + "import importlib.util\nfrom tests import map_mode, schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_by_path.py'}\n"
        "spec = importlib.util.spec_from_file_location('aux', m.__file__)\n"
        "aux = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(aux)\n"
        "def test_a(): assert aux.scoped(path) == 'a'\n"
        "def test_b(tmp_path, monkeypatch):\n"
        "    monkeypatch.setattr(m.disk_cache, 'ROOT', tmp_path)\n"
        "    monkeypatch.setattr(m.derive_cache, 'MIN_SECONDS', 0)\n"
        "    shared = m.derive_cache.wrap(aux.through_scope)\n"
        "    assert shared(path) == 'a' and list(tmp_path.rglob('*.pkl'))\n"
        "    assert path.relative_to(m.read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads\n"
        "    path.write_text('edited')\n    aux.scoped.cache_clear()\n    assert shared(path) == 'edited'\n"
        "data = m.File(path)\ndef test_c(): assert aux.build_key(data)\n"
        "def test_d(tmp_path, monkeypatch):\n"
        "    monkeypatch.setattr(m.disk_cache, 'ROOT', tmp_path)\n"
        "    monkeypatch.setattr(m.derive_cache, 'MIN_SECONDS', 0)\n"
        "    shared = m.derive_cache.wrap(aux.build_key)\n    before = shared(data)\n"
        "    assert list(tmp_path.rglob('*.pkl'))\n"
        "    assert path.relative_to(m.read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads\n"
        "    path.write_text('new data')\n    assert shared(m.File(path)) != before\n")
    (suite / "test_relative.py").write_text(
        setup + "import runpy\nfrom tests import map_mode, schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_relative.py'}\n"
        "build = runpy.run_path('tests/plants/map_mode.py', run_name='relative')['build_key']\n"
        "data = m.File(path)\ndef test_a(): assert build(data)\n"
        "def test_b(tmp_path, monkeypatch):\n"
        "    monkeypatch.setattr(m.disk_cache, 'ROOT', tmp_path)\n"
        "    monkeypatch.setattr(m.derive_cache, 'MIN_SECONDS', 0)\n"
        "    shared = m.derive_cache.wrap(build)\n    before = shared(data)\n"
        "    assert list(tmp_path.rglob('*.pkl'))\n"
        "    assert path.relative_to(m.read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads\n"
        "    path.write_text('new data')\n    assert shared(m.File(path)) != before\n")
    (suite / "test_late_alias.py").write_text(
        setup + "import importlib.util, pytest\nfrom tests import map_mode, schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_late_alias.py'}\n"
        "@pytest.fixture(scope='module')\ndef late():\n"
        "    spec = importlib.util.spec_from_file_location('late', m.__file__)\n"
        "    mod = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(mod)\n"
        "    assert map_mode._late_exec\n    return mod, m.File(path)\n"
        "def test_a(late): assert late[0].build_key(late[1])\n"
        "def test_b(late, tmp_path, monkeypatch):\n    mod, data = late\n"
        "    monkeypatch.setattr(m.disk_cache, 'ROOT', tmp_path)\n"
        "    monkeypatch.setattr(m.derive_cache, 'MIN_SECONDS', 0)\n"
        "    assert m.derive_cache.wrap(mod.build_key)(data)\n    entry, = tmp_path.rglob('*.pkl')\n"
        "    assert path.relative_to(m.read_stamp.REPO).as_posix() in map_mode._stack[-1].record.reads\n"
        "    path.write_text('edited')\n"
        "    assert m.derive_cache._load(entry, ('late', 'build_key', (m.File(path),), {})) is None\n"
        "    path.write_text('a')\n")
    (suite / "test_machinery.py").write_text(
        setup + "from tests import schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_machinery.py'}\n"
        "def test_a(): assert m.through_key(path)\n"
        "def test_b(tmp_path, monkeypatch): m.machinery_hit(tmp_path, monkeypatch, path)\n")
    (suite / "test_scope.py").write_text(
        "import pytest\nfrom tests.plants import map_mode as m\nfrom tests import schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_scope.py'}\n"
        "path = m.read_stamp.REPO / 'docs/cloud_leads/codex_preamble.md'\n"
        "@pytest.fixture(scope='module')\ndef facts():\n    with m.memo.scope(): yield\n"
        "def test_a(facts): assert m.fact(path)\n"
        "def test_b(facts, tmp_path, monkeypatch):\n    assert m.scoped(path)\n"
        "    monkeypatch.setattr(m.disk_cache, 'ROOT', tmp_path)\n"
        "    monkeypatch.setattr(m.derive_cache, 'MIN_SECONDS', 0)\n"
        "    assert m.derive_cache.wrap(m.through_scope)(path)\n    assert list(tmp_path.rglob('*.pkl'))\n")
    (suite / "test_retain.py").write_text(setup + "data = m.File(path)\nassert data.text == 'a'\n"
                                        "def test_retain(): m.retain(data)\n")
    (suite / "test_prefix.py").write_text(setup + "data = m.File(path)\nassert m.joined() == 'on worker'\n"
                                        "assert m.lookup() == m.from_table(data)\nm._table.clear()\n"
                                        "def test_hit(tmp_path, monkeypatch): m.prefix_hit(tmp_path, monkeypatch, data)\n")
    (suite / "test_import.py").write_text(setup + "data = m.File(path)\nassert data.text == m.imported(data) == 'a'\n"
                                        "def test_hit(tmp_path, monkeypatch): m.collection_hit(tmp_path, monkeypatch, data)\n")
    def collection_fault(name, action, check):
        (suite / f"test_{name}.py").write_text(setup + "with m.isolated_collection_fault():\n    " + action +
                                               "\n" + check + "\n")

    collection_fault("child", "assert m.from_child(path) == b'a'",
                     "def test_hit(tmp_path, monkeypatch): m.collection_child(tmp_path, monkeypatch, path)")
    collection_fault("nested", "data = m.File(path)\n    m.populate_from_worker(data)",
                     "def test_hit(tmp_path, monkeypatch): m.child_resident(tmp_path, monkeypatch, data)")
    collection_fault("failure", "path.write_text('bad input')\n    m.failed_import(path, m.Path(__file__).parent / 'bad')",
                     "def test_caught(): assert m._prior[path] == 'caught'")
    collection_fault("raw_alias", "loaded = m.load_untraced()", "def test_load(): assert loaded")
    (suite / "conftest.py").write_text("from tests.plants.map_mode import held\n")
    for when in ("before", "after"):
        (suite / f"test_{when}.py").write_text(f"from tests.plants.map_mode import {when}_fixture as test_{when}\n")
    (suite / "test_patch.py").write_text(
        "from tests.plants.map_mode import patched_late\nfrom tests import schedule\n"
        "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_patch.py'}\n"
        "def test_a(patched_late): assert not patched_late.enabled\n"
        "def test_b(patched_late): assert not patched_late.enabled\n")
    (suite / "test_unpatched.py").write_text(
        "import sys\ndef test_c(): assert sys.modules['tests.during_fixture'].enabled\n")
    (suite / "test_lifetime.py").write_text("from tests.plants.map_mode import lifetime as test_lifetime\n")
    (suite / "test_unknown.py").write_text(
        "import functools\nfrom tests import map_mode\n@functools.cache\ndef early(): return True\n"
        "assert early()\nearly.__wrapped__.__module__ = 'tests.early'\nmap_mode._watch(early)\ndef test_hit(): assert early()\n")

    (suite / "test_resident.py").write_text(setup + "data = m.File(path)\nm.populate(data)\nassert 'data' in m.listing(data)\n"
                                          "def test_hit(tmp_path, monkeypatch): m.resident_hit(tmp_path, monkeypatch, data)\n")
    (suite / "test_disk.py").write_text(setup + "from tests import schedule\n"
                                      "schedule.PER_TEST = set(schedule.PER_TEST) | {'test_disk.py'}\n"
                                      "data = m.File(path)\nm.from_disk(data, m.Path(__file__).parent / 'entries')\n"
                                      "def test_hit(tmp_path, monkeypatch): m.resident_hit(tmp_path, monkeypatch, data)\n"
                                      "def test_list(monkeypatch): m.list_hit(m.Path(__file__).parent / 'entries', monkeypatch, path)\n")
    (suite / "test_link.py").write_text(setup + "root = m.Path(__file__).parent / 'link_entries'\n"
                                      "link = path.with_name('link')\nm.seed_link(link, root)\n"
                                      "def test_link(monkeypatch): m.dangling(link, root, monkeypatch)\n")
    (suite / "test_override.py").write_text(
        "import pytest\nfrom tests.plants import map_mode as m\n@pytest.fixture(scope='module')\n"
        "def assigned():\n    data = m.Input()\n    data.size = 1\n    return data, m.cached.deepcopy(data), data.pair\n"
        "def test_override(assigned):\n    data, copied, pair = assigned\n    assert data.size == copied.size == 1\n"
        "    if copied.size: (m.read_stamp.REPO / 'CLAUDE.md').read_text()\n"
        "    if data.pair is pair: (m.read_stamp.REPO / 'AGENTS.md').read_text()\n")
    (suite / "test_raw.py").write_text(
        "import threading, _thread\nfrom tests.plants import map_mode as m\nevent = threading.Event()\n"
        "_thread.start_new_thread(m.raw_worker, (event,))\nassert event.wait(10)\ndef test_raw(): assert event.is_set()\n")
    setup += "path.with_name('second').write_text('b')\n"
    for case in ("threaded", "scoped", "delegated"):
        (suite / f"test_{case}.py").write_text(setup + "m.prewarm(path)\n"
                                              f"def test_hit(): assert m.{case}(path) == 'a'\n")

    def run(name, files, cwd=REPO):
        records = tmp_path / name
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.map_mode",
                               "--rootdir", str(suite), "-c", os.devnull, *map(str, files)], cwd=cwd, text=True,
                              capture_output=True, env=child_env(TE_COVERAGE_MAP=str(records)))
        assert done.returncode == 0, done.stdout + done.stderr
        mapping = premerge.build(records, "sha")
        if name == "consumer":
            from tests.plants.map_mode import raw_worker, uncached_worker
            for fn in (uncached_worker, raw_worker) if hasattr(sys, "monitoring") else (uncached_worker,):
                assert fn.__code__.co_firstlineno + 1 in mapping["import_lines"]["tests/plants/map_mode.py"]
        return mapping["units"]

    # A fresh worker hits the producer's entry, then computes the oracle without any producer-side caches.
    # Keep a next item for each probe: the final item skips schedule.unit_of(nextitem).
    modes = sorted(suite.glob("test_w*.py"))
    units = run("producer", [suite / f"test_{name}.py" for name in ("one", "two", "three")] +
                modes[:3] + [suite / f"test_{part}.py" for part in
                             ("by_path", "relative", "machinery", "scope", "before", "after", "opposite", "late_alias", "load_helper", "use_helper", "override")])
    # Exercise default/bytes directory spellings with a stable collection cwd.
    import tempfile
    with tempfile.TemporaryDirectory(dir=REPO) as folder:
        units.update(run("spellings", [suite / "test_spellings.py"], folder))
    rest = ("link", "aliases", "returned_child", "factory_before_restore", "factory", "moved_owner", "replacements", "invalidations", "forked",
            "root_change", "library_reader", "key", "prefix", "resident", "disk", "import", "unknown", "threaded",
            "scoped", "delegated", "raw", "lifetime", "dirfd", "retain", "conflict", "build_child_errors", "patch", "unpatched")
    units.update(run("consumer", modes[3:] + [suite / f"test_{name}.py" for name in rest]))
    # A child filling an import-time memo makes the whole collection prefix non-transferable.
    units.update(run("incomplete", [suite / f"test_{case}.py" for case in ("nested", "raw_alias", "child", "failure")]))
    assert "docs/cloud_leads/codex_preamble.md" in units["test_scope.py::test_b"]
    assert all(f"test_relative.py::test_{name}" in units for name in "ab")
    assert all(f"test_by_path.py::test_{name}" in units for name in "abcd")
    assert all(f"test_late_alias.py::test_{name}" in units for name in "ab")
    assert "test_machinery.py::test_a" in units and "test_machinery.py::test_b" in units
    assert "test_patch.py::test_a" in units and "test_patch.py::test_b" in units
    assert "*" in units["test_build_child_errors.py"]
    if os.open in os.supports_dir_fd:
        assert "*" in units["test_dirfd.py"]
    assert "*" in units["test_factory_before_restore.py"]
    assert "*" in units["test_factory.py"]
    assert "AGENTS.md" in units["test_lifetime.py"]
    assert {"CLAUDE.md", "AGENTS.md"} <= set(units["test_override.py"])
    one, two, three = (units[f"test_{name}.py"] for name in ("one", "two", "three"))
    assert "tests/schedule.py" in one and "tests/schedule.py" in two
    assert "tests/child_process.py" in one and "tests/child_process.py" not in two
    assert "tests/slope_null.py" in one and "tests/slope_null.py" in three
    cold, warm, plant, no_lines, off = (set(units[f"test_w{i}.py"]) for i in range(2, 7))
    assert {"tensor_engine/solve.py", "docs/todo.md", "README.md", "tests/slope_null.py"} <= off
    for case in ("forked", "child", "nested", "raw_alias", "failure", "unknown", "scoped", "threaded", "delegated", "root_change", "invalidations"):
        assert "*" in units[f"test_{case}.py"]
    assert "*" in units["test_resident.py"]
    assert "*" in units["test_disk.py::test_hit"]
    assert "README.md" in units["test_prefix.py"]
    assert cold == off
    assert warm == off == no_lines
    lines = {name: int((tmp_path / name).read_text(), 16) for name in ("cold", "warm", "no_lines", "off")}
    assert lines["cold"] == lines["warm"] == lines["off"] != 0
    assert lines["no_lines"] == 0
    assert {"tensor_engine/solve.py", "docs/todo.md", "README.md", "tests/slope_null.py"} <= off - plant


def test_a_read_outside_any_unit_is_its_reading_modules(monkeypatch):
    from tests import map_mode
    monkeypatch.setattr(map_mode, "_import_reads", {})
    monkeypatch.setattr(map_mode, "_stack", [])
    data = str(REPO / "tests/golden/x.json")
    namespace = {"record": map_mode._Tee()}      # read_stamp's record, as its audit hook adds to it
    exec(compile(f"def read():\n    record.add({data!r})\n", str(REPO / "tensor_engine/reader.py"), "exec"), namespace)
    namespace["read"]()
    assert map_mode._import_reads == {"tensor_engine/reader.py": {"tests/golden/x.json"}}


def test_changed_inputs_reach_every_derivation_consumer(tmp_path):
    """The warm map must cover the independent oracle's changed branch, even on a nested hit."""
    import tempfile
    from pathlib import Path
    from tests.plants.map_changes import CROSS, LOCAL, SAME, TRANSIENT

    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "probe.py").write_text("from tests.plants import map_changes as p\np.configure()\n")

    def unit(name, body):
        path = suite / f"test_{name}.py"
        path.write_text("from probe import p\n"
                        f"def test_call(monkeypatch): p.{body}\n")
        return str(path)

    def run(phase, files):
        records = tmp_path / phase
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-p",
                               "tests.map_mode", "--rootdir", str(suite), "-c", os.devnull, unit("prime", "prime(monkeypatch)"), *files], cwd=REPO,
                              env=child_env(INPUT=str(root), PHASE=phase, ENTRIES=str(tmp_path / "cache"),
                                            TE_COVERAGE_MAP=str(records), OMP_NUM_THREADS="1", PYTHONHASHSEED="0"),
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        print(phase, done.stdout)
        if phase == "cold":
            assert done.stdout.count("EXEC hidden") == done.stdout.count("EXEC discovery") > 0    # unchanged input really hit
        return premerge.build(records, "sha")["units"]

    with tempfile.TemporaryDirectory(dir=REPO) as folder:
        root = Path(folder)
        for directory in ("flags", "pkg", "entries", "a", "b"):
            (root / directory).mkdir()
        (root / "entries/node").touch()
        (root / "a/data").write_text("a")
        shadow = root / "a" / root.name / "b/data"
        shadow.parent.mkdir(parents=True)
        shadow.write_text("a")
        shadow.with_name("added").touch()
        (root / "short").write_text("a")
        faults = [unit("table", "local_table()"), unit("shift", "shifted_table(monkeypatch)")]
        released = suite / "test_release.py"
        released.write_text("from tests.plants.map_changes import transient, release as test_release\n")
        faults.append(str(released))
        if os.rename in os.supports_dir_fd:
            faults.append(unit("via_fd", "via_fd()"))
        (root / "b/data").write_text("b")
        cold = run("cold", [unit(case, f"derive({case!r})") for case in CROSS] + [
            unit("again", "derive('hidden')"), unit("late", "late()"),
            unit("fork", "sys.audit('os.fork')"), unit("clean", "clean()"), *faults])
        assert len(list((tmp_path / "cache").rglob("*.pkl"))) == len(CROSS)
        (root / "flags/.ready").touch()
        (root / "pkg/new.py").touch()
        (root / "entries/node").unlink()
        (root / "entries/node").mkdir()
        alias = root / "alias"
        for directory in ("flags", "links", "new"):
            (alias / directory).mkdir(parents=True)
        (alias / "target").touch()
        (alias / "flags/current").symlink_to("../target")
        for name in ("a", "b", "plain"):
            (alias / name).write_text("b" if name == "b" else "a")
        (alias / "links/current").symlink_to("../a")
        (alias / "new/current").symlink_to("../b")
        (alias / "view").symlink_to("links/current")
        (alias / "links/cycle").symlink_to("../loop")
        (alias / "new/cycle").symlink_to("../b")
        (alias / "loop").symlink_to("links/cycle")
        # Non-strict realpath can collapse the absent component and return the input spelling.
        (alias / "links/unresolved").symlink_to("../absent/../missing")
        (alias / "new/unresolved").symlink_to("../b")
        (alias / "missing").symlink_to("links/unresolved")
        results = []
        for phase in ("warm", "off"):
            for name in ("raw", "data", *SAME):
                (root / name).write_text("b" if phase == "off" else "a")
            if phase == "off":
                (root / "a/data").unlink()
            files = [unit(case, f"consume({case!r}, monkeypatch)") for case in CROSS]
            files.extend(unit(case, f"transient_probe({case!r})") for case in TRANSIENT)
            for case in LOCAL:
                if phase == "warm":
                    files.append(unit(f"fill_{case}", f"prepare({case!r}, monkeypatch)"))
                files.append(unit(case, f"consume({case!r}, monkeypatch)"))
            files.extend(unit(case, f"same_bucket({case!r})") for case in SAME)
            results.append(run(phase, files))
        warm, off = results
        missing = {}
        for case in (*CROSS, *LOCAL, *SAME):
            name = f"test_{case}.py"
            assert "AGENTS.md" in off[name] and "*" not in off[name]
            needed = {p for p in off[name] if p.startswith(root.name + "/") or p == "AGENTS.md"}
            print(case, "needed", sorted(needed), "warm", "*" if "*" in warm[name] else sorted(needed.intersection(warm[name])))
            if "*" not in warm[name] and (lost := needed.difference(warm[name])):
                missing[case] = sorted(lost)
        for case in TRANSIENT:
            name = f"test_{case}.py"
            # The off worker also writes and restores, so it may itself have '*'.
            assert "AGENTS.md" in off[name]
            print(case, "off read AGENTS.md; warm", sorted({"*", "AGENTS.md", "CLAUDE.md"}.intersection(warm[name])))
            if not {"*", "AGENTS.md"}.intersection(warm[name]):
                missing[case] = ["AGENTS.md"]
        assert not missing, missing
        for path in faults:
            assert "*" in cold[Path(path).name]
        assert "*" in cold["test_fork.py"] and "*" not in cold["test_clean.py"]
