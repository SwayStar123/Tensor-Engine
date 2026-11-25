"""`tools/dep_map.py` on a small repository: the recording driver (each test file in its own process), and the map rule
on each way a test file can depend on a change; `--select-from-map` collects every file and deselects."""
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tests.conftest
from tools.dep_map import ROOT, map_select, merge, read_map

CONFTEST = '''
    import pytest


    @pytest.fixture(scope="session")
    def shared():
        from pkg import fix
        return fix.make()


    @pytest.fixture(scope="session")
    def store():
        return {}


    def pytest_collection_modifyitems(config, items):
        from pkg.gate import skip_y
        for item in items:
            if item.nodeid.startswith("tests/test_skipped.py") and skip_y():
                item.add_marker(pytest.mark.skip(reason="gate"))
'''
GETSOURCE = "import inspect\nfrom pkg.src import f\n\n\ndef test_src():\n    assert 'return' in inspect.getsource(f)\n"
WEAK = "from pkg.weak import get\n\n\ndef test_weak():\n    assert get() == 1\n"
FILES = {
    ".gitignore": "__pycache__/\nignored/\n",
    "tests/__init__.py": "",
    "tools/__init__.py": "",
    "pkg/__init__.py": "",
    "pkg/helper.py": "def helper():\n    return 1\n",
    "pkg/calc.py": "import functools\n\nfrom pkg.helper import helper\n\n\n@functools.cache\ndef value():\n"
                   "    return helper()\n",
    "pkg/fix.py": "def make():\n    return 1\n",
    "pkg/fill.py": "def fill():\n    return 1\n",
    "pkg/consts.py": "X = 1\n\n\ndef unused():\n    return 1\n",
    "pkg/src.py": "def f():\n    return 1\n",
    "pkg/weak.py": "import weakref\n\nfrom pkg.helper import helper\n\n\nclass K:\n    pass\n\n\nKEY = K()\n"
                   "_C = weakref.WeakKeyDictionary()\n\n\ndef get():\n    if KEY not in _C:\n"
                   "        _C[KEY] = helper()\n"
                   "    return _C[KEY]\n",
    "pkg/gate.py": "def skip_y():\n    return True\n",
    "data/table.txt": "1\n",
    "tests/conftest.py": CONFTEST,
    "tests/test_reads.py": "def test_reads():\n    assert open('data/table.txt').read()\n",
    "tests/test_ignored.py": "def test_ignored():\n    assert open('ignored/input.txt').read()\n",
    "tests/test_lists.py": "import os\n\n\ndef test_lists():\n    assert os.listdir('data')\n",
    "tests/test_cached_a.py": "from pkg.calc import value\n\n\ndef test_a():\n    assert value() == 1\n",
    "tests/test_cached_b.py": "from pkg.calc import value\n\n\ndef test_b():\n    assert value() == 1\n",
    "tests/test_weak_a.py": WEAK,
    "tests/test_weak_b.py": WEAK,
    "tests/test_source_a.py": GETSOURCE,
    "tests/test_source_b.py": GETSOURCE,
    "tests/test_fix_a.py": "def test_a(shared):\n    assert shared == 1\n",
    "tests/test_fix_b.py": "def test_b(request):\n    assert request.getfixturevalue('shared') == 1\n",
    "tests/test_store.py": "from pkg.fill import fill\n\n\ndef test_store(store):\n"
                           "    store.setdefault('x', fill())\n",
    "tests/test_skipped.py": "def test_y():\n    assert False\n",
    "tests/test_const.py": "from pkg.consts import X\n\n\ndef test_x():\n    assert X == 1\n",
    "tests/test_spawn.py": "import subprocess\nimport sys\n\n\ndef test_spawn():\n"
                           "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n",
    "tests/test_failing.py": "def test_failing():\n    assert False\n",
    "pkg/cfg.py": "FLAG = False\nSET = {'mode': 'a'}\n",
    "pkg/h2.py": "def helper():\n    return True\n",
    "pkg/h3.py": "def helper():\n    return True\n",
    "pkg/chk2.py": "from pkg import cfg\nfrom pkg.h2 import helper\n\n\ndef check():\n"
                   "    return cfg.SET['mode'] == 'a' or helper()\n",
    "pkg/lazy/__init__.py": "_EXPORTS = {'real': ('thing',)}\n\n\ndef __getattr__(name):\n"
                            "    from pkg.lazy import real\n    return getattr(real, name)\n",
    "pkg/lazy/real.py": "def thing():\n    return True\n",
    "pkg/side.py": "X = 1\n",
    "tests/test_side.py": "import pkg.side\n\n\ndef test_side():\n    pass\n",
    "tests/test_nest_b.py": "from pkg.chk2 import check\n\n\ndef test_b():\n    assert check()\n",
    "tests/test_nest_z.py": "from pkg import cfg\ncfg.SET['mode'] = 'z'\n\n\ndef test_z():\n    pass\n",
    "tests/test_lazy_b.py": "import pkg.lazy\n\n\ndef test_b():\n    assert pkg.lazy.thing()\n",
    "tests/test_lazy_z.py": "import pkg.lazy\nfrom pkg.h3 import helper\npkg.lazy.thing = helper\n\n\ndef test_z():\n"
                            "    pass\n",
    "pkg/h.py": "def helper():\n    return True\n",
    "pkg/chk.py": "from pkg import cfg\nfrom pkg.h import helper\n\n\ndef check():\n"
                  "    return (not cfg.FLAG) or helper()\n",
    "tests/test_flag_b.py": "from pkg.chk import check\n\n\ndef test_b():\n    assert check()\n",
    "tests/test_flag_z.py": "from pkg import cfg\ncfg.FLAG = True\n\n\ndef test_z():\n    pass\n",
    "tests/test_plain.py": "def test_plain():\n    assert True\n",
}
TESTS = sorted(name for name in FILES if name.startswith("tests/test_"))
ALWAYS = {"tests/test_spawn.py", "tests/test_failing.py"}    # an unrecorded process; a failure at the map's commit


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def repository(tmp_path_factory):
    """The repository, committed (with an ignored input), and its map recorded by the driver, two files at once."""
    root = tmp_path_factory.mktemp("repo")
    for rel, text in {**FILES, "ignored/input.txt": "1\n"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    for rel in ("tools/dep_map.py", "tools/test_select.py"):
        shutil.copy(ROOT / rel, root / rel)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    done = subprocess.run([sys.executable, "tools/dep_map.py", "record", "--out", str(root.parent / "map.json.gz"),
                           "-j", "2"], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return root


def selected(root) -> dict[str, str]:
    out = subprocess.run([sys.executable, "tools/dep_map.py", "select", str(root.parent / "map.json.gz")], cwd=root,
                         check=True, capture_output=True, text=True).stdout.splitlines()
    return dict(line.split("  ", 1) for line in out[:-1])


@pytest.fixture
def changed(repository):
    """Apply ``{path: text}`` to the working tree, return the selection; the tree is reset afterwards."""
    def change(files):
        for rel, text in files.items():
            Path(repository, rel).write_text(text)
        return selected(repository)
    yield change
    git(repository, "checkout", "--", ".")
    git(repository, "clean", "-qfd")
    Path(repository, "ignored/input.txt").write_text("1\n")


def test_the_driver_maps_every_file_with_its_status_and_no_change_selects_none(repository):
    found = read_map(repository.parent / "map.json.gz")
    assert sorted(found["files"]) == TESTS
    assert {file for file, record in found["files"].items() if record["status"]} == {"tests/test_failing.py"}
    assert found["collection"]["flagged"] == {"tests/test_flag_z.py": ["globals of pkg/cfg.py"],
                                              "tests/test_lazy_z.py": ["globals of pkg/lazy/__init__.py"],
                                              "tests/test_nest_z.py": ["globals of pkg/cfg.py"]}
    assert selected(repository).keys() == ALWAYS


@pytest.mark.parametrize("files, expected", [
    ({"data/table.txt": "2\n"}, {"tests/test_reads.py"}),
    ({"ignored/input.txt": "2\n"}, {"tests/test_ignored.py"}),
    ({"data/new.txt": "x\n"}, {"tests/test_lists.py"}),
    ({"pkg/helper.py": "def helper():\n    return 2\n"},
     {"tests/test_cached_a.py", "tests/test_cached_b.py", "tests/test_weak_a.py", "tests/test_weak_b.py"}),
    ({"pkg/src.py": "def f():\n    return 2\n"}, {"tests/test_source_a.py", "tests/test_source_b.py"}),
    ({"pkg/fix.py": "def make():\n    return 2\n"}, {"tests/test_fix_a.py", "tests/test_fix_b.py"}),
    ({"pkg/gate.py": "def skip_y():\n    return False\n"}, {"tests/test_skipped.py"}),
    ({"pkg/fill.py": "def fill():\n    return 2\n"}, {"tests/test_store.py"}),
    ({"pkg/consts.py": "X = 2\n\n\ndef unused():\n    return 1\n"}, {"tests/test_const.py"}),
    ({"pkg/consts.py": "X = 1\n\n\ndef unused():\n    return 2\n"}, set()),
    ({"pkg/helper.py": "def helper():\n    return 1  # same code\n"}, set()),
    ({"tests/test_plain.py": "def test_plain():\n    assert 1\n"}, {"tests/test_plain.py"}),
    ({"tests/test_new.py": "def test_new():\n    pass\n"}, {"tests/test_new.py"}),
    ({"pkg/new.py": "Y = 1\n"}, set()),
    ({"pkg/h.py": "def helper():\n    return False\n"}, {"tests/test_flag_b.py"}),
    ({"pkg/h2.py": "def helper():\n    return False\n"}, {"tests/test_nest_b.py"}),
    ({"pkg/h3.py": "def helper():\n    return False\n"}, {"tests/test_lazy_b.py"}),
], ids=["read-file", "ignored-input", "listed-directory", "cache-and-weak-cache-in-each-file", "linecache-source",
        "session-fixture-and-getfixturevalue", "conftest-hook", "fixture-value", "module-level", "function-not-run",
        "comment-only", "own-change", "new-test", "new-module", "another-files-import-side-effect",
        "nested-side-effect", "lazy-package-monkeypatched"])
def test_each_dependency_selects_its_files_and_nothing_else(changed, files, expected):
    found = changed(files)
    assert found.keys() == expected | ALWAYS, found


@pytest.mark.parametrize("files", [
    {"tools/test_select.py": (ROOT / "tools/test_select.py").read_text() + "\n# x\n"},
    {"tests/conftest.py": textwrap.dedent(CONFTEST) + "\nX = 1\n"},
    {"conftest.py": "import pytest\n"},
    {"__init__.py": ""},
    {"pkg/side.py": "from pkg import cfg\ncfg.OTHER = 1\nX = 1\n"},
], ids=["selector", "conftest", "new-root-conftest", "new-root-package", "new-import-side-effect"])
def test_these_changes_select_everything(changed, files):
    assert changed(files).keys() == {*TESTS}


def test_the_collection_pass_flags_a_module_whose_import_changes_shared_state(tmp_path):
    """Torch's threads, a global (also one level down, also by an import that then raises), a lazy package's attribute
    set to anything but its export; not a lazy re-export (`_EXPORTS`) nor an import changing nothing."""
    files = {"tests/__init__.py": "", "tools/__init__.py": "", "pkg/cfg.py": "FLAG = False\nSET = {'mode': 'a'}\n",
             "pkg/__init__.py": "_EXPORTS = {'cfg': ('FLAG',)}\n\n\ndef __getattr__(name):\n"
                                "    from pkg import cfg\n    return getattr(cfg, name)\n",
             "tests/conftest.py": "import torch\n",
             "tests/test_threads.py": "import torch\ntorch.set_num_threads(torch.get_num_threads() + 1)\n",
             "tests/test_flag.py": "from pkg import cfg\ncfg.FLAG = True\n",
             "tests/test_alias.py": "import pkg\nfrom pkg.cfg import FLAG\npkg.FLAG = FLAG\n",
             "tests/test_global.py": "from pkg import cfg\ncfg.NEW = []\n",
             "tests/test_patch.py": "import pkg\npkg.FLAG = None\n",
             "tests/test_nested.py": "from pkg import cfg\ncfg.SET['mode'] = 'z'\n",
             "tests/test_raising.py": "from pkg import cfg\ncfg.SET['other'] = 1\nraise ImportError('late')\n",
             "tests/test_plain.py": "from pkg import cfg\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    for rel in ("tools/dep_map.py", "tools/test_select.py"):
        shutil.copy(ROOT / rel, tmp_path / rel)
    subprocess.run([sys.executable, "tools/dep_map.py", "collection", "out.json"], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / "out.json").read_text())["flagged"] == {
        "tests/test_flag.py": ["globals of pkg/cfg.py"], "tests/test_global.py": ["globals of pkg/cfg.py"],
        "tests/test_nested.py": ["globals of pkg/cfg.py"], "tests/test_patch.py": ["globals of pkg/__init__.py"],
        "tests/test_raising.py": ["globals of pkg/cfg.py"], "tests/test_threads.py": ["torch threads"]}


def test_another_environment_selects_everything_and_an_incomplete_map_is_refused(repository):
    found = read_map(repository.parent / "map.json.gz")
    assert map_select({**found, "environment": "other"}, repository).keys() == {*TESTS}
    for partial in ({**found, "files": {k: v for k, v in found["files"].items() if k != "tests/test_plain.py"}},
                    {**found, "part": "1/2"}, {**found, "sample": True}):
        with pytest.raises(ValueError, match="not a whole map"):
            map_select(partial, repository)


def test_parts_merge_into_the_whole_map_and_a_missing_part_is_refused(repository):
    def record(part):
        out = repository.parent / f"part{part[0]}.json"
        command = [sys.executable, "tools/dep_map.py", "record", "--out", str(out), "--part", part]
        subprocess.run(command, cwd=repository, check=True, capture_output=True)
        return read_map(out)
    parts = [record("1/2"), record("2/2")]
    whole = merge(parts, repository)
    assert sorted(whole["files"]) == TESTS and "part" not in whole
    assert map_select(whole, repository).keys() == ALWAYS
    with pytest.raises(ValueError, match="not the parts"):
        merge(parts[:1], repository)


def test_select_from_map_collects_every_file_and_deselects_the_unselected(monkeypatch, tmp_path):
    """Both files are collected (imported); only the selected one's items run."""
    chosen, other = "tests/test_require_lean.py", "tests/test_markers.py"
    path = tmp_path / "map.json"
    path.write_text(json.dumps({}))
    monkeypatch.setattr(tests.conftest.dep_map, "map_select", lambda found, root: {chosen: "stub"})
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    class Seen:
        ran, deselected = set(), set()

        def pytest_runtest_logreport(self, report):
            self.ran.add(report.nodeid.split("::", 1)[0])

        def pytest_deselected(self, items):
            self.deselected.update(item.nodeid.split("::", 1)[0] for item in items)
    seen = Seen()
    code = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--select-from-map", str(path), chosen,
                        other], plugins=[seen])
    assert (code, seen.ran, seen.deselected) == (pytest.ExitCode.OK, {chosen}, {other})
    narrowed = ["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--select-from-map", str(path),
                "--replicas", "reduced", chosen]
    assert pytest.main(narrowed) == pytest.ExitCode.USAGE_ERROR
