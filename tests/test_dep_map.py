"""`tools/dep_map.py` on a small repository: the recording driver (each test file in its own process), the map rule on
each way a test file can depend on a change, and the mutation check; `--select-from-map` collects every file and
deselects, also under xdist."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tests.conftest
from tools import dep_map
from tools.dep_map import MAX_BEHIND, ROOT, map_select, merge, newest, read_map, weighted_parts, written_or_seen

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
    "pkg/body.py": "def f():\n    return 1\n",
    "pkg/weak.py": "import weakref\n\nfrom pkg.helper import helper\n\n\nclass K:\n    pass\n\n\nKEY = K()\n"
                   "_C = weakref.WeakKeyDictionary()\n\n\ndef get():\n    if KEY not in _C:\n"
                   "        _C[KEY] = helper()\n"
                   "    return _C[KEY]\n",
    "pkg/gate.py": "def skip_y():\n    return True\n",
    "data/table.txt": "1\n",
    "data/sized.txt": "1\n",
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
    "tests/test_body_source.py": "import inspect\n\nimport pkg.body\n\n\ndef test_source():\n"
                                 "    assert 'return' in inspect.getsource(pkg.body.f)\n",
    "tests/test_body_code.py": "from pkg.body import f\n\n\ndef test_code():\n    assert 1 in f.__code__.co_consts\n",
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
    # torch loaded before `test_share`, which sets the run's thread share at import: no side effect only where the
    # collection runs in that share
    "tests/test_share_a.py": "import warnings\n\nwith warnings.catch_warnings():    # torch's own filters\n"
                             "    import torch\n\n\ndef test_a():\n    pass\n",
    "tests/test_share_b.py": "import os\n\nimport torch\n\ntorch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', "
                             "torch.get_num_threads() + 1)))\n\n\ndef test_b():\n    pass\n",
    "tests/test_probe.py": "try:\n    import pkg.optional\nexcept ImportError:\n    pass\n\n\n"
                           "def test_probe():\n    pass\n",
    "tests/test_findspec.py": "import importlib.util\n\n\ndef test_findspec():\n"
                              "    assert importlib.util.find_spec('pkg.maybe') is None\n",
    "tests/test_stat.py": "import os\n\n\ndef test_stat():\n"
                          "    assert os.stat('data').st_mode and os.stat('data/sized.txt').st_size == 2\n"
                          "    assert os.access('data/sized.txt', os.R_OK)\n",
    "tests/test_exists.py": "import os\n\n\ndef test_exists():\n    assert os.path.exists('data/table.txt')\n",
    "pkg/where.py": "",
    "tests/test_where.py": "import importlib.util\n\n\ndef test_where():\n"
                           "    assert importlib.util.find_spec('pkg.where') is not None\n",
    "nspkg/maybe.py": "",
    "nspkg/other.py": "",
    "tests/test_nsspec.py": "import importlib.util\n\n\ndef test_nsspec():\n"
                            "    assert importlib.util.find_spec('nspkg.maybe') is not None\n",
    "pkg/text.py": "def f():\n    return 1\n",
    "tests/test_spec_source.py": "import importlib.util\n\n\ndef test_spec_source():\n"
                                 "    source = importlib.util.find_spec('pkg.text').loader.get_source('pkg.text')\n"
                                 "    assert 'return 1' in source\n",
    "rw/state.txt": "1\n",
    "rw/flags.txt": "1\n",
    "tests/test_rdwr.py": "import os\n\n\ndef test_rdwr():\n    fd = os.open('rw/flags.txt', os.O_RDWR)\n"
                          "    assert os.read(fd, 8) == b'1\\n'\n    os.close(fd)\n",
    "tests/test_rplus.py": "def test_rplus():\n    with open('rw/state.txt', 'r+') as file:\n"
                           "        assert file.read() == '1\\n'\n",
}
COPIED = ("tools/dep_map.py", "tools/test_select.py", "tools/dep_map_mutation.py", "tests/child_process.py")
TESTS = sorted(name for name in FILES if name.startswith("tests/test_"))
ALWAYS = {"tests/test_spawn.py", "tests/test_failing.py"}    # an unrecorded process; a failure at the map's commit


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


def built(root, files):
    """``files`` and the copied tools in ``root``."""
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    for rel in COPIED:
        shutil.copy(ROOT / rel, root / rel)
    return root


@pytest.fixture(scope="module", autouse=True)
def unshared():
    """No xdist worker's OMP_NUM_THREADS: recording and selection (in process too) compute one thread share."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("OMP_NUM_THREADS", raising=False)
        yield


@pytest.fixture(scope="module")
def repository(tmp_path_factory):
    """The repository, committed (with an ignored input), and its map recorded by the driver, two files at once."""
    root = built(tmp_path_factory.mktemp("repo"), {**FILES, "ignored/input.txt": "1\n"})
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
    """Apply ``{path: text}`` (None: removed) to the working tree, return the selection; the tree is reset after."""
    def change(files):
        for rel, text in files.items():
            if text is None:
                Path(repository, rel).unlink()
                continue
            Path(repository, rel).parent.mkdir(parents=True, exist_ok=True)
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
    ({"pkg/body.py": "def f():\n    return 2\n"}, {"tests/test_body_source.py", "tests/test_body_code.py"}),
    ({"pkg/fix.py": "def make():\n    return 2\n"}, {"tests/test_fix_a.py", "tests/test_fix_b.py"}),
    ({"pkg/gate.py": "def skip_y():\n    return False\n"}, {*TESTS}),     # conftest imports it in every file
    ({"pkg/fill.py": "def fill():\n    return 2\n"}, {"tests/test_store.py"}),
    ({"pkg/consts.py": "X = 2\n\n\ndef unused():\n    return 1\n"}, {"tests/test_const.py"}),
    ({"pkg/consts.py": "X = 1\n\n\ndef unused():\n    return 2\n"}, {"tests/test_const.py"}),
    ({"pkg/helper.py": "def helper():\n    return 1  # same code\n"}, set()),
    ({"tests/test_plain.py": "def test_plain():\n    assert 1\n"}, {"tests/test_plain.py"}),
    ({"tests/test_new.py": "def test_new():\n    pass\n"}, {"tests/test_new.py"}),
    ({"pkg/new.py": "Y = 1\n"}, set()),
    ({"pkg/h.py": "def helper():\n    return False\n"}, {"tests/test_flag_b.py"}),
    ({"pkg/h2.py": "def helper():\n    return False\n"}, {"tests/test_nest_b.py"}),
    ({"pkg/h3.py": "def helper():\n    return False\n"}, {*TESTS}),     # every file preimports test_lazy_z
    ({"data/sized.txt": "ab"}, {"tests/test_stat.py"}),
    ({"pkg/optional.py": "X = 1\n"}, {"tests/test_probe.py"}),
    ({"pkg/optional/sub.py": "X = 1\n"}, {"tests/test_probe.py"}),
    ({"pkg/maybe.py": ""}, {"tests/test_findspec.py"}),
    ({"pkg/where.py": None}, {"tests/test_where.py"}),
    ({"nspkg/maybe.py": None}, {"tests/test_nsspec.py"}),
    ({"rw/state.txt": "2\n"}, {"tests/test_rplus.py"}),
    ({"rw/flags.txt": "2\n"}, {"tests/test_rdwr.py"}),
    pytest.param({"pkg/text.py": "def f():\n    return 2\n"}, {"tests/test_spec_source.py"},
                 marks=pytest.mark.xfail(strict=True, reason="known limit of tools/dep_map.py (owner: the train-speed "
                                         "lead): a source read through find_spec(...).loader.get_source is not seen")),
], ids=["read-and-probed-file", "ignored-input", "listed-directory", "cache-and-weak-cache-in-each-file",
        "linecache-source", "imported-unrun-function", "session-fixture-and-getfixturevalue", "conftest-hook",
        "fixture-value", "module-level", "imported-function-not-run", "comment-only", "own-change", "new-test",
        "new-module", "another-files-import-side-effect", "nested-side-effect", "lazy-package-monkeypatched",
        "stat-same-size", "module-at-a-failed-import", "namespace-under-a-failed-import",
        "module-at-a-missed-find-spec", "find-spec-target-removed",
        "find-spec-target-removed-in-a-namespace-package", "read-write-open",
        "read-write-os-open", "source-read-through-a-loader"])
def test_each_dependency_selects_its_files_and_nothing_else(changed, files, expected):
    found = changed(files)
    assert found.keys() == expected | ALWAYS, found


def test_the_selectors_collection_refuses_what_the_recorder_refuses(repository, monkeypatch):
    """An inherited PYTEST_PLUGINS, an `-o` override, a usage error, an ignored conftest where pytest reads it but not
    one elsewhere (with a change, so the collection runs)."""
    found = read_map(repository.parent / "map.json.gz")
    (repository / "data/table.txt").write_text("2\n")
    steering = repository / "tests/ignored/conftest.py"
    try:
        for env, expected in ((("PYTEST_PLUGINS", "pkg"), "['PYTEST_PLUGINS'] set"),
                              (("PYTEST_ADDOPTS", "-o python_functions=test_x"), "narrowed by ['override_ini']"),
                              (("PYTEST_ADDOPTS", "--no-such-option"), "exited <ExitCode.USAGE_ERROR: 4>")):
            with monkeypatch.context() as patch:
                patch.setenv(*env)
                with pytest.raises(RuntimeError, match=re.escape(expected)):
                    map_select(found, 4, repository)
        steering.parent.mkdir()
        steering.write_text("")
        with pytest.raises(RuntimeError, match=re.escape("conftest would steer it: ['tests/ignored/conftest.py']")):
            map_select(found, 4, repository)
        steering.unlink()
        (repository / "ignored/conftest.py").write_text("")
        assert map_select(found, 4, repository).keys() == {"tests/test_reads.py"} | ALWAYS
    finally:
        git(repository, "checkout", "--", ".")
        shutil.rmtree(steering.parent, ignore_errors=True)
        (repository / "ignored/conftest.py").unlink(missing_ok=True)


@pytest.mark.parametrize("files", [
    {"tools/test_select.py": (ROOT / "tools/test_select.py").read_text() + "\n# x\n"},
    {"tests/conftest.py": textwrap.dedent(CONFTEST).replace('reason="gate"', 'reason="other"')},
    {"tests/child_process.py": (ROOT / "tests/child_process.py").read_text() + "\n# x\n"},
    {"tests/__init__.py": "X = 1\n"},
    {"conftest.py": "import pytest\n"},
    {"__init__.py": ""},
    {"pkg/side.py": "from pkg import cfg\ncfg.OTHER = 1\nX = 1\n"},
], ids=["selector", "conftest-hook-body", "train-only-helper", "imported-before-recording",
        "new-root-conftest", "new-root-package",
        "new-import-side-effect"])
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
    built(tmp_path, files)
    git(tmp_path, "init", "-q")     # tracked: the configuration (none) and the conftest
    git(tmp_path, "add", ".")
    subprocess.run([sys.executable, "tools/dep_map.py", "collection", "out.json"], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / "out.json").read_text())["flagged"] == {
        "tests/test_flag.py": ["globals of pkg/cfg.py"], "tests/test_global.py": ["globals of pkg/cfg.py"],
        "tests/test_nested.py": ["globals of pkg/cfg.py"], "tests/test_patch.py": ["globals of pkg/__init__.py"],
        "tests/test_raising.py": ["globals of pkg/cfg.py"], "tests/test_threads.py": ["torch threads"]}


def test_another_environment_selects_everything_and_an_incomplete_map_is_refused(repository):
    found = read_map(repository.parent / "map.json.gz")
    assert map_select({**found, "environment": "other"}, 4, repository).keys() == {*TESTS}
    assert map_select(found, 2, repository).keys() == {*TESTS}      # another thread share
    for partial in ({**found, "files": {k: v for k, v in found["files"].items() if k != "tests/test_plain.py"}},
                    {**found, "part": "1/2"}, {**found, "sample": True}):
        with pytest.raises(ValueError, match="not a whole map"):
            map_select(partial, 4, repository)


def test_a_map_off_head_or_too_far_behind_selects_everything(repository):
    found = read_map(repository.parent / "map.json.gz")
    foreign = git(repository, "commit-tree", "HEAD^{tree}", "-m", "not an ancestor").strip()
    assert map_select({**found, "commit": foreign}, 4, repository).keys() == {*TESTS}
    branch = git(repository, "rev-parse", "--abbrev-ref", "HEAD").strip()
    git(repository, "checkout", "-qb", "later")
    try:
        for _ in range(MAX_BEHIND):
            git(repository, "commit", "-q", "--allow-empty", "-m", "later")
        assert map_select(found, 4, repository).keys() == ALWAYS
        assert newest({found["commit"], foreign}, repository) == found["commit"]
        git(repository, "commit", "-q", "--allow-empty", "-m", "one too many")
        assert map_select(found, 4, repository).keys() == {*TESTS}
        assert newest({found["commit"], foreign}, repository) is None
    finally:
        git(repository, "checkout", "-q", branch)
        git(repository, "branch", "-qD", "later")


def test_parts_merge_into_the_whole_map_and_a_missing_part_is_refused(repository):
    def record(part):
        out = repository.parent / f"part{part[0]}.json"
        command = [sys.executable, "tools/dep_map.py", "record", "--out", str(out), "--part", part]
        subprocess.run(command, cwd=repository, check=True, capture_output=True)
        return read_map(out)
    parts = [record("1/2"), record("2/2")]
    whole = merge(parts, repository)
    assert sorted(whole["files"]) == TESTS and "part" not in whole
    assert map_select(whole, 4, repository).keys() == ALWAYS
    with pytest.raises(ValueError, match="not the parts"):
        merge(parts[:1], repository)


def test_a_rename_is_a_write_and_a_recording_that_changes_the_tree_is_refused(tmp_path):
    files = {"tests/__init__.py": "", "tools/__init__.py": "", "data/a.txt": "1\n",
             "tests/test_move.py": "import os\n\n\ndef test_move():\n    os.replace('data/a.txt', 'data/b.txt')\n"
                                   "    os.replace('data/b.txt', 'data/a.txt')\n"
                                   "    os.symlink('a.txt', 'data/c.txt')\n    os.remove('data/c.txt')\n",
             "tests/test_dirty.py": "import os\n\n\ndef test_dirty():\n    os.remove('data/a.txt')\n"}
    root = built(tmp_path / "repo", files)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")

    def record(test):
        return subprocess.run([sys.executable, "tools/dep_map.py", "record", "--out", "../map.json", "--files", test],
                              cwd=root, capture_output=True, text=True)
    assert "the tests changed the tree" in record("tests/test_dirty.py").stderr
    git(root, "checkout", "--", ".")
    assert record("tests/test_move.py").returncode == 0
    written = read_map(tmp_path / "map.json")["files"]["tests/test_move.py"]["written"]
    assert written == ["data/a.txt", "data/b.txt", "data/c.txt"]


def test_the_suite_configuration_is_the_tracked_one_a_fresh_checkouts_pytest_finds(tmp_path):
    """From the argument up: a section-less file skipped, a nested one first, an untracked one unread; a section-less
    pyproject.toml only roots the run."""
    files = {"tools/__init__.py": "", "pyproject.toml": "[tool.pytest.ini_options]\n", "tests/pytest.ini": "[pytest]\n",
             "box/tox.ini": "[other]\n", "box/setup.cfg": "[tool:pytest]\n", "bare/pyproject.toml": "[x]\n"}
    root = built(tmp_path, files)
    git(root, "init", "-q")
    git(root, "add", ".")
    (root / "tests/sub").mkdir()
    (root / "tests/sub/pytest.ini").write_text("[pytest]\n")
    assert dep_map.suite_config("tests/sub/test_x.py", root) == ["-c", str(root / "tests/pytest.ini"), "--rootdir",
                                                                 str(root / "tests")]
    assert dep_map.suite_config("box/test_x.py", root) == ["-c", str(root / "box/setup.cfg"), "--rootdir",
                                                           str(root / "box")]
    assert dep_map.suite_config("bare/test_x.py", root) == ["-c", str(root / "pyproject.toml"), "--rootdir", str(root)]
    git(root, "rm", "-q", "--cached", "pyproject.toml")
    assert dep_map.suite_config("bare/test_x.py", root) == ["-c", os.devnull, "--rootdir", str(root / "bare")]


def test_a_narrowed_recording_a_pass_without_a_call_phase_or_items_not_a_plain_collections_are_refused(tmp_path):
    """Under the tracked configuration only: an untracked one narrowing the recording and its reference alike is not
    read."""
    files = {"tests/__init__.py": "", "tools/__init__.py": "", "pyproject.toml": "[tool.pytest.ini_options]\n",
             "tests/test_kept.py": "def test_kept():\n    pass\n\n\ndef test_other():\n    assert False\n",
             "tests/test_items.py": "import os\n\nimport pytest\n\n"
                                    "X = [1, 2] if 'DEP_MAP_PREIMPORT' in os.environ else [1]\n\n\n"
                                    "@pytest.mark.parametrize('x', X)\ndef test_x(x):\n    pass\n",
             "tests/test_plain.py": "def test_plain():\n    pass\n"}
    root = built(tmp_path / "repo", files)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")

    def record(test, **env):
        return subprocess.run([sys.executable, "tools/dep_map.py", "record", "--out", "../map.json", "--files", test],
                              cwd=root, capture_output=True, text=True, env={**os.environ, **env})

    def configured(addopts):
        (root / "pyproject.toml").write_text(f'[tool.pytest.ini_options]\naddopts = "{addopts}"\n')
        git(root, "commit", "-qam", addopts or "plain")
    assert record("tests/test_plain.py").returncode == 0
    assert "['PYTEST_ADDOPTS'] set" in record("tests/test_plain.py", PYTEST_ADDOPTS="-k plain").stderr
    assert "['PYTEST_PLUGINS'] set" in record("tests/test_plain.py", PYTEST_PLUGINS="pkg").stderr
    (root / "tests/conftest.py").write_text("collect_ignore = ['test_kept.py']\n")     # untracked
    assert "untracked or ignored conftest would steer it: ['tests/conftest.py']" in record("tests/test_plain.py").stderr
    (root / "tests/conftest.py").unlink()
    (root / "pytest.ini").write_text("[pytest]\npython_functions = test_kept\n")     # untracked
    assert record("tests/test_kept.py").returncode == 0
    assert read_map(tmp_path / "map.json")["files"]["tests/test_kept.py"]["status"] == pytest.ExitCode.TESTS_FAILED
    (root / "pytest.ini").unlink()
    configured("-x")
    assert "narrowed by ['maxfail']" in record("tests/test_plain.py").stderr
    configured("-o python_functions=test_kept")
    assert "narrowed by ['override_ini']" in record("tests/test_kept.py").stderr
    configured("--setup-only")
    assert "passed without running ['tests/test_plain.py::test_plain'] (no call phase)" in record(
        "tests/test_plain.py").stderr
    configured("")
    assert "are not its plain collection's" in record("tests/test_items.py").stderr


def test_a_files_digest_holds_its_executable_bit_apart_from_its_bytes(tmp_path):
    plain, executable = tmp_path / "plain", tmp_path / "executable"
    plain.write_bytes(b"ax")
    executable.write_bytes(b"a")
    executable.chmod(0o755)
    assert dep_map.digest(executable, "opened") == hashlib.sha256(b"a").hexdigest() + ":x"
    assert dep_map.digest(plain, "opened") == hashlib.sha256(b"ax").hexdigest() + ":-"


def test_the_writers_and_what_saw_their_paths_are_recorded_again_alone():
    """A probe of a directory above a written path sees no write; its listing or stat does."""
    records = {"tests/test_w.py": {"written": ["out/x.txt"]}, "tests/test_list.py": {"listed": {"out": "h"}},
               "tests/test_probe.py": {"probed": {"out": "dir", "": "dir"}},
               "tests/test_read.py": {"opened": {"out/x.txt": "h"}}, "tests/test_other.py": {"opened": {"data/y": "h"}}}
    assert written_or_seen(records) == ["tests/test_list.py", "tests/test_read.py", "tests/test_w.py"]


def test_the_mutation_check_misses_nothing_and_each_kind_of_mutant_fails_a_test(repository):
    tests_ = ["tests/test_cached_a.py", "tests/test_probe.py", "tests/test_findspec.py", "tests/test_stat.py",
              "tests/test_where.py", "tests/test_rplus.py"]
    command = [sys.executable, "tools/dep_map_mutation.py", "--map", str(repository.parent / "map.json.gz"),
               "--files", "pkg/helper.py", "--functions", "1", "--missed", "9", "--specs", "9", "--data", "9",
               "--tests", *tests_, "--", "-p", "no:xdist"]
    done = subprocess.run(command, cwd=repository, capture_output=True, text=True)
    assert done.returncode == 0 and "missed failures: 0" in done.stdout, done.stdout + done.stderr
    failing = {label: int(count) for label, count in re.findall(r"^(.*): (\d+) failing, ", done.stdout, re.MULTILINE)}
    for label in ("pkg/helper.py <module>", "pkg/helper.py helper@2", "added pkg/optional.py", "added pkg/maybe.py",
                  "appended to data/sized.txt", "removed pkg/where.py", "appended to rw/state.txt"):
        assert failing.get(label, 0) > 0, done.stdout
    assert not git(repository, "status", "--porcelain")


@pytest.mark.parametrize("workers", [0, 2])
def test_select_from_map_collects_every_file_and_deselects_the_unselected(monkeypatch, tmp_path, workers):
    """Both files are collected (imported); only the selected one's items run, serially and on xdist workers."""
    chosen, other = "tests/test_require_lean.py", "tests/test_markers.py"
    path = tmp_path / "map.json"
    path.write_text(json.dumps({}))
    given = []
    monkeypatch.setattr(tests.conftest.dep_map, "map_select",
                        lambda found, workers_, root: given.append(workers_) or {chosen: "stub"})
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    class Seen:
        ran, deselected = set(), set()

        def pytest_runtest_logreport(self, report):
            self.ran.add(report.nodeid.split("::", 1)[0])

        def pytest_deselected(self, items):
            self.deselected.update(item.nodeid.split("::", 1)[0] for item in items)
    seen = Seen()
    distribution = ["-n", str(workers), "--dist", "loadfile"] if workers else ["-p", "no:xdist"]
    code = pytest.main(["-q", "-p", "no:cacheprovider", *distribution, f"--basetemp={tmp_path / 'run'}",
                        "--select-from-map", str(path), chosen, other], plugins=[seen])
    assert (code, seen.ran, given) == (pytest.ExitCode.OK, {chosen}, [workers])
    if not workers:     # (xdist does not relay a worker's deselection)
        assert seen.deselected == {other}
    narrowed = ["-q", "-p", "no:cacheprovider", "-p", "no:xdist", "--select-from-map", str(path),
                "--replicas", "reduced", chosen]
    assert pytest.main(narrowed) == pytest.ExitCode.USAGE_ERROR


def test_parts_weigh_split_files_by_their_per_test_rows(monkeypatch, tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/file_times.json").write_text(json.dumps(
        {"tests/test_split.py": {"fast": {"test_a": 6.0, "test_b": 4.0}, "slow": 1.0},
         "tests/test_whole.py": {"fast": 8.0}, "tests/test_light.py": {"fast": 2.0}}))
    monkeypatch.setattr(dep_map, "ROOT", tmp_path)
    files = ["tests/test_light.py", "tests/test_whole.py", "tests/test_split.py", "tests/test_new.py"]
    assert weighted_parts(files, 2) == [["tests/test_split.py"],
                                        ["tests/test_whole.py", "tests/test_light.py", "tests/test_new.py"]]
