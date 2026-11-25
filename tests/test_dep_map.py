"""`--dep-map` and the map rule (`tools/test_select.py --map`) on a small repository: each way a test file can depend
on a change (a file it reads, a directory it lists, a function it runs, module-level state, a value another file cached,
a broad fixture, a process it starts) selects it, and an unrelated change does not."""
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tools.test_select import ROOT

CONFTEST = '''
    import pytest

    from tests import dep_map


    def pytest_addoption(parser):
        dep_map.addoption(parser)


    def pytest_configure(config):
        dep_map.configure(config)


    @pytest.fixture(scope="session")
    def shared():
        from pkg import fix
        return fix.make()
'''
FILES = {
    ".gitignore": "__pycache__/\n",
    "tests/__init__.py": "",
    "tools/__init__.py": "",
    "pkg/__init__.py": "",
    "pkg/helper.py": "def helper():\n    return 1\n",
    "pkg/calc.py": "import functools\n\nfrom pkg.helper import helper\n\n\n@functools.cache\ndef value():\n"
                   "    return helper()\n",
    "pkg/compute.py": "def compute():\n    return 1\n",
    "pkg/memo.py": "from pkg.compute import compute\n\n_MEMO = {}\n\n\ndef get():\n    if 'k' not in _MEMO:\n"
                   "        _MEMO['k'] = compute()\n    return _MEMO['k']\n",
    "pkg/fix.py": "def make():\n    return 1\n",
    "pkg/consts.py": "X = 1\n\n\ndef unused():\n    return 1\n",
    "data/table.txt": "1\n",
    "tests/conftest.py": CONFTEST,
    "tests/test_reads.py": "def test_reads():\n    assert open('data/table.txt').read()\n",
    "tests/test_lists.py": "import os\n\n\ndef test_lists():\n    assert os.listdir('data')\n",
    "tests/test_cached_a.py": "from pkg.calc import value\n\n\ndef test_a():\n    assert value() == 1\n",
    "tests/test_cached_b.py": "from pkg.calc import value\n\n\ndef test_b():\n    assert value() == 1\n",
    "tests/test_memo_a.py": "from pkg.memo import get\n\n\ndef test_a():\n    assert get() == 1\n",
    "tests/test_memo_b.py": "from pkg.memo import get\n\n\ndef test_b():\n    assert get() == 1\n",
    "tests/test_fix_a.py": "def test_a(shared):\n    assert shared == 1\n",
    "tests/test_fix_b.py": "def test_b(shared):\n    assert shared == 1\n",
    "tests/test_const.py": "from pkg.consts import X\n\n\ndef test_x():\n    assert X == 1\n",
    "tests/test_spawn.py": "import subprocess\nimport sys\n\n\ndef test_spawn():\n"
                           "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n",
    "tests/test_plain.py": "def test_plain():\n    assert True\n",
}
ALWAYS = {"tests/test_spawn.py"}      # a process whose execution is not recorded: every change selects it


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def repository(tmp_path_factory):
    """The repository, committed, with its map (outside it) measured at that commit by an ordinary serial run."""
    root = tmp_path_factory.mktemp("repo")
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    for rel in ("tests/dep_map.py", "tools/test_select.py"):
        shutil.copy(ROOT / rel, root / rel)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                          "--dep-map", str(root.parent / "map.json")], cwd=root, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return root


def selected(root) -> dict[str, str]:
    out = subprocess.run([sys.executable, "tools/test_select.py", "--map", str(root.parent / "map.json")], cwd=root,
                         check=True, capture_output=True, text=True).stdout.splitlines()
    return dict(line.split("  ", 1) for line in out[:-1])


@pytest.fixture
def changed(repository):
    """Apply ``{path: text or None (delete)}`` to the working tree; the tree is reset afterwards."""
    def change(files):
        for rel, text in files.items():
            path = Path(repository, rel)
            if text is None:
                path.unlink()
            else:
                path.write_text(text)
        return selected(repository)
    yield change
    git(repository, "checkout", "--", ".")
    git(repository, "clean", "-qfd")


def test_the_run_maps_every_test_file_and_no_change_selects_none(repository):
    tests = sorted(name for name in FILES if name.startswith("tests/test_"))
    assert json.loads((repository.parent / "map.json").read_text())["complete"] == tests
    assert selected(repository) == {}


@pytest.mark.parametrize("files, expected", [
    ({"data/table.txt": "2\n"}, {"tests/test_reads.py"}),
    ({"data/new.txt": "x\n"}, {"tests/test_lists.py"}),
    ({"pkg/helper.py": "def helper():\n    return 2\n"}, {"tests/test_cached_a.py", "tests/test_cached_b.py"}),
    ({"pkg/compute.py": "def compute():\n    return 2\n"}, {"tests/test_memo_a.py", "tests/test_memo_b.py"}),
    ({"pkg/fix.py": "def make():\n    return 2\n"}, {"tests/test_fix_a.py", "tests/test_fix_b.py"}),
    ({"pkg/consts.py": "X = 2\n\n\ndef unused():\n    return 1\n"}, {"tests/test_const.py"}),
    ({"pkg/consts.py": "X = 1\n\n\ndef unused():\n    return 2\n"}, set()),
    ({"pkg/helper.py": "def helper():\n    return 1  # same code\n"}, set()),
    ({"tests/test_plain.py": "def test_plain():\n    assert 1\n"}, {"tests/test_plain.py"}),
    ({"tests/test_new.py": "def test_new():\n    pass\n"}, {"tests/test_new.py"}),
], ids=["read-file", "listed-directory", "cached-by-another-file", "module-dict-filled-by-another-file",
        "session-fixture", "module-level", "function-not-run", "comment-only", "own-change", "new-test"])
def test_each_dependency_selects_its_tests_and_nothing_else(changed, files, expected):
    assert changed(files).keys() == expected | ALWAYS


def test_the_selectors_and_the_session_select_everything(changed):
    every = {f"tests/{name}" for name in FILES if name.startswith("tests/test_")}
    assert changed({"tools/test_select.py": (ROOT / "tools/test_select.py").read_text() + "\n# x\n"}).keys() == every
    assert changed({"tests/conftest.py": textwrap.dedent(CONFTEST) + "\nX = 1\n"}).keys() == every
