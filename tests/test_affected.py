"""`tools/affected.py`, the documented pre-merge selection: the test files whose recorded reads (`--record-reads`, a
snapshot of the tree and of what each test file's process read) a diff touches, plus `tests/test_behaviour_dump.py`; every
test without a record. Selection rules run on hand-written records; the recorder's behaviour on small repositories whose
tests ran under pytest."""
import json
import os
import subprocess
import sys

import pytest

from tests import read_stamp
from tools.affected import ALWAYS, RECORD, ROOT, TEST_FILE, selected

CONFTEST = """
import sys
from pathlib import Path

sys.path.insert(0, {root!r})
from tests import read_stamp

read_stamp.install(Path(__file__).parent)


def pytest_addoption(parser):
    read_stamp.addoption(parser)


def pytest_configure(config):
    read_stamp.configure(config)
"""
IGNORED = "__pycache__/\nscratch/\nartifacts/\ndata/out.txt\n"
PASS = "def test():\n    pass\n"
OTHER = {"tests/test_other.py": PASS}
READ = "from pathlib import Path\n\ndef test():\n    assert (Path(__file__).parents[1] / {name!r}).read_text()\n"


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(root, files):
    for name, text in files.items():
        change(root, name, text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")


def repo(root, files, runs=None, uncovered=None, session=()):
    """A committed repository of ``files``; with ``runs`` ({test file: reads}, the others reading nothing) a second
    commit adds a hand-written record of a run that had them (``uncovered``: {test file: why})."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    commit(root, {".gitignore": IGNORED, **files})
    if runs is not None:
        blobs = {line.split("\t")[1]: line.split()[1] for line in git(root, "ls-files", "-s").splitlines()}
        every = {path: [] for path in blobs if TEST_FILE.fullmatch(path)}
        record = {"blobs": blobs, "uncovered": uncovered or {}, "roots": ["tests"], "session": list(session), "runs": {**every, **runs}}
        (root / RECORD).write_text(json.dumps(record))
        git(root, "add", "-A")
        git(root, "commit", "-qm", "record")
    return root


def recorded(root, files, env=None, conftest="", check=True, before=None):
    """A repository whose tests ran under `--record-reads` (with ``env`` added to the environment, ``conftest`` to its
    conftest, ``before(root)`` called on the committed tree first; ``check``: every test passed), the record committed."""
    repo(root, {"conftest.py": CONFTEST.format(root=str(ROOT)) + conftest, **files})
    if before:
        before(root)
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                          str(root / RECORD), "-q", "tests"],
                         cwd=root, capture_output=True, text=True, env={**os.environ, **(env or {})})
    assert run.returncode == 0 if check else (root / RECORD).exists(), run.stdout + run.stderr
    git(root, "add", RECORD)
    git(root, "commit", "-qm", "record")
    return root


def record(root):
    return json.loads((root / RECORD).read_text())


def change(root, name, text):
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)


def only(*tests):
    return sorted([*tests, ALWAYS])


def test_a_recorded_read_selects_its_readers_when_the_path_changes(tmp_path):
    root = repo(tmp_path, {"data/table.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["data/table.json"]})
    change(root, "data/table.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_recorded_listing_is_touched_by_an_entry_added_or_removed_below_it_not_by_a_content_change(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "data/sub/deep/two.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["data/"]})
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == [ALWAYS]
    git(root, "checkout", "data/one.json")
    change(root, "data/sub/deep/three.json", "{}")
    assert selected("HEAD", None, root) == [ALWAYS]     # (the listing of data/ sees no entry of its own change)
    git(root, "clean", "-fdq")
    change(root, "data/new/three.json", "{}")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")
    git(root, "clean", "-fdq")
    (root / "data/one.json").unlink()
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_recorded_tree_read_is_touched_by_any_change_under_it(tmp_path):
    root = repo(tmp_path, {"data/deep/one.json": "{}", "other/two.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["data/**"]})
    change(root, "other/two.json", "[]")
    assert selected("HEAD", None, root) == [ALWAYS]
    change(root, "data/deep/one.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_recorded_read_of_the_whole_repository_is_touched_by_any_change(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_shell.py": "", **OTHER}, {"tests/test_shell.py": ["**"]})
    assert selected("HEAD", None, root) == [ALWAYS]
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_shell.py")


def test_a_test_file_the_record_does_not_vouch_for_is_selected_by_any_change(tmp_path):
    files = {"data/one.json": "{}", "tests/test_skipped.py": "", **OTHER}
    root = repo(tmp_path, files, {}, {"tests/test_skipped.py": "an item was skipped"})
    change(root, "tests/test_new.py", "")
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_new.py", "tests/test_skipped.py")


def test_a_selection_of_every_test_file_is_the_single_line_tests(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_b.py": ""}, {"tests/test_b.py": ["data/one.json"]})
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == ["tests"]


def test_without_a_record_every_test_is_selected(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", **OTHER})
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == ["tests"]


@pytest.mark.parametrize("name", ["pyproject.toml", "setup.py", "pytest.ini", "setup.cfg", "tox.ini", "sub/conftest.py"])
def test_what_pytest_and_setuptools_read_before_recording_starts_selects_every_test(tmp_path, name):
    root = repo(tmp_path, {name: "", "tests/test_one.py": "", **OTHER}, {})
    change(root, name, "x = 1\n")
    assert selected("HEAD", None, root) == ["tests"]


@pytest.mark.parametrize("name", ["notes.md", "newdir/notes.md"])
def test_a_top_level_entry_added_or_removed_selects_every_test(tmp_path, name):
    root = repo(tmp_path, {"data/one.json": "{}", "gone.md": "x", "tests/test_one.py": "", **OTHER}, {})
    change(root, name, "x\n")
    assert selected("HEAD", None, root) == ["tests"]
    git(root, "clean", "-fdq")
    (root / "gone.md").unlink()
    assert selected("HEAD", None, root) == ["tests"]


def test_a_change_in_the_core_sources_counts_as_a_change_of_its_library(tmp_path):
    root = repo(tmp_path, {"tensor_engine/core.py": "X = 1\n", "formal/core/Op.lean": "", "tools/build_core.py": "",
                           "formal/TensorEngine/Core/Api.lean": "import TensorEngine.Core.Dep\n",
                           "formal/TensorEngine/Core/Dep.lean": "", "formal/lean-toolchain": "v1\n",
                           "tests/test_core.py": "", **OTHER}, {"tests/test_core.py": ["tensor_engine/core.py"]})
    for path in ("formal/core/Op.lean", "tools/build_core.py", "formal/TensorEngine/Core/Dep.lean",
                 "formal/lean-toolchain"):
        change(root, path, "changed\n")
        assert selected("HEAD", None, root) == only("tests/test_core.py")
        git(root, "checkout", path)
    assert "formal/TensorEngine/Core/Protocol.lean" in __import__("tools.build_core").build_core.inputs()


def test_the_record_s_snapshot_not_the_merge_base_is_what_the_head_is_compared_with(tmp_path):
    reader = READ.format(name="data/x.txt")
    root = recorded(tmp_path, {"data/x.txt": "x", "docs/notes.md": "a", "tests/test_reader.py": reader, **OTHER})
    commit(root, {"docs/notes.md": "b"})
    assert selected("HEAD", None, root) == [ALWAYS]       # (a file nobody read)
    commit(root, {"data/x.txt": "y"})
    assert selected("HEAD", None, root) == only("tests/test_reader.py")
    assert selected("HEAD", "HEAD", root) == only("tests/test_reader.py")


def test_a_read_common_to_every_test_file_is_folded_in_for_each_and_a_read_of_one_file_selects_it_alone(tmp_path):
    session = ("\nimport pytest\n\n@pytest.fixture(scope='session', autouse=True)\ndef common():\n"
               "    (Path(__file__).parent / 'data' / 'common.txt').read_text()\n")
    root = recorded(tmp_path, {"data/common.txt": "c", "data/solo.txt": "s", "tests/test_solo.py": READ.format(
        name="data/solo.txt"), **OTHER}, conftest=session)
    assert "data/common.txt" in record(root)["session"]
    assert "data/solo.txt" in record(root)["runs"]["tests/test_solo.py"]
    change(root, "data/solo.txt", "t")
    assert selected("HEAD", None, root) == only("tests/test_solo.py")
    git(root, "checkout", "data/solo.txt")
    change(root, "data/common.txt", "d")
    assert selected("HEAD", None, root) == ["tests"]


def test_a_run_charges_a_read_to_the_test_file_running_it_alone(tmp_path):
    shared = "from pathlib import Path\n\ndef read():\n    return (Path(__file__).parents[1] / 'data' / 'x.txt').read_text()\n"
    calls = "from pkg import shared\n\ndef test():\n    assert shared.read() == 'x'\n"
    imports = "from pkg import shared\n\ndef test():\n    assert shared.read\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/shared.py": shared, "data/x.txt": "x",
                               "tests/test_calls.py": calls, "tests/test_imports.py": imports, **OTHER})
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_calls.py")
    git(root, "checkout", "data/x.txt")
    change(root, "pkg/shared.py", shared + "\n")
    assert selected("HEAD", None, root) == only("tests/test_calls.py", "tests/test_imports.py")


def test_a_run_charges_a_data_file_and_a_directory_listing_to_the_test_file_reading_them(tmp_path):
    lists = ("import os\nfrom pathlib import Path\n\ndef test():\n"
             "    assert sorted(os.listdir(Path(__file__).parents[1] / 'data')) == ['x.txt']\n")
    root = recorded(tmp_path, {"data/x.txt": "x", "tests/test_reads.py": READ.format(name="data/x.txt"),
                               "tests/test_lists.py": lists, **OTHER})
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_reads.py")      # (a listing does not read the file)
    git(root, "checkout", "data/x.txt")
    change(root, "data/new.txt", "n")
    assert selected("HEAD", None, root) == only("tests/test_lists.py")


def test_a_run_records_a_listing_so_that_a_file_added_in_a_new_subdirectory_selects_its_reader(tmp_path):
    glob = ("from pathlib import Path\n\ndef test():\n"
            "    assert len(list((Path(__file__).parents[1] / 'data').rglob('*.json'))) == 1\n")
    root = recorded(tmp_path, {"data/a/one.json": "{}", "tests/test_glob.py": glob, **OTHER})
    change(root, "data/b/two.json", "{}")
    assert selected("HEAD", None, root) == only("tests/test_glob.py")


def test_a_run_charges_a_path_that_did_not_exist_to_its_reader_when_it_appears(tmp_path):
    probe = ("from pathlib import Path\n\ndef test():\n    try:\n"
             "        (Path(__file__).parents[1] / 'data' / 'later.txt').read_text()\n"
             "    except FileNotFoundError:\n        pass\n")
    root = recorded(tmp_path, {"data/x.txt": "x", "tests/test_probe.py": probe, **OTHER})
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == [ALWAYS]
    change(root, "data/later.txt", "l")
    assert selected("HEAD", None, root) == only("tests/test_probe.py")


def test_a_run_charges_the_existence_of_a_path_probed_to_its_prober(tmp_path):
    probes = ("from pathlib import Path\n\ndef test():\n    root = Path(__file__).parents[1]\n"
              "    assert not (root / 'data' / 'later.txt').exists()\n    assert (root / 'data').is_dir()\n"
              "    assert (root / 'data' / 'x.txt').is_file()\n")
    root = recorded(tmp_path, {"data/x.txt": "x", "tests/test_probes.py": probes, **OTHER}, check=False)
    change(root, "data/sub/y.txt", "y")
    assert selected("HEAD", None, root) == [ALWAYS]     # (a directory's content is not its existence)
    git(root, "clean", "-fdq")
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_probes.py")
    git(root, "checkout", "data/x.txt")
    change(root, "data/later.txt", "l")
    assert selected("HEAD", None, root) == only("tests/test_probes.py")


def test_a_run_charges_a_module_name_looked_for_to_the_test_file_when_a_file_of_that_name_appears(tmp_path):
    skip = ("import importlib\n\ndef test():\n    try:\n        importlib.import_module('zzmissing')\n"
            "    except ImportError:\n        pass\n")
    path = "\nsys.path.insert(0, str(Path(__file__).parent / 'lib'))\n"
    root = recorded(tmp_path, {"tests/test_skip.py": skip, "lib/helper.py": "X = 1\n", **OTHER}, conftest=path)
    assert "lib" in record(root)["roots"]
    change(root, "lib/zzmissing.py", "X = 1\n")
    assert selected("HEAD", None, root) == only("tests/test_skip.py")
    (root / "lib/zzmissing.py").unlink()
    change(root, "lib/other_name.py", "X = 1\n")
    assert selected("HEAD", None, root) == [ALWAYS]


def test_a_run_gives_a_reader_of_a_tracked_file_another_test_file_wrote_that_writer_s_reads(tmp_path):
    write = ("from pathlib import Path\n\ndef test():\n    root = Path(__file__).parents[1] / 'data'\n"
             "    (root / 'a.txt').read_text()\n    path = root / 't.txt'\n    path.write_text(path.read_text())\n")
    root = recorded(tmp_path, {"data/a.txt": "a", "data/t.txt": "t", "tests/test_write.py": write,
                               "tests/test_read.py": READ.format(name="data/t.txt"), **OTHER})
    change(root, "data/a.txt", "b")
    assert selected("HEAD", None, root) == only("tests/test_read.py", "tests/test_write.py")


def test_a_run_charges_what_pytest_s_own_code_imports_to_the_test_file(tmp_path):
    patch = "def test(monkeypatch):\n    monkeypatch.setattr('pkg.patched.X', 2)\n"
    skip = "import pytest\n\npkg = pytest.importorskip('pkg.skipped')\n\ndef test():\n    pass\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/patched.py": "X = 1\n", "pkg/skipped.py": "Y = 1\n",
                               "tests/test_patch.py": patch, "tests/test_skip.py": skip, **OTHER})
    change(root, "pkg/patched.py", "X = 3\n")
    assert selected("HEAD", None, root) == only("tests/test_patch.py")
    git(root, "checkout", "pkg/patched.py")
    change(root, "pkg/skipped.py", "Y = 3\n")
    assert selected("HEAD", None, root) == only("tests/test_skip.py")


def test_a_run_resolves_a_relative_open_against_the_working_directory_of_the_read(tmp_path):
    chdir = ("import os\nfrom pathlib import Path\n\ndef test():\n    here = os.getcwd()\n"
             "    os.chdir(Path(__file__).parents[1] / 'data')\n    try:\n        assert open('x.txt').read()\n"
             "    finally:\n        os.chdir(here)\n")
    root = recorded(tmp_path, {"data/x.txt": "x", "tests/test_chdir.py": chdir, **OTHER})
    assert "data/x.txt" in record(root)["runs"]["tests/test_chdir.py"]
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_chdir.py")


def test_a_run_reads_an_untracked_file_a_test_file_wrote_as_that_test_file_s_reads(tmp_path):
    write = ("from pathlib import Path\n\ndef test():\n    (Path(__file__).parents[1] / 'data' / 'a.txt').read_text()\n"
             "    (Path(__file__).parents[1] / 'data' / 'out.txt').write_text('made')\n")
    read = ("import time\nfrom pathlib import Path\n\ndef test():\n"
            "    path = Path(__file__).parents[1] / 'data' / 'out.txt'\n"
            "    for _ in range(600):\n        if path.exists():\n            break\n        time.sleep(0.1)\n"
            "    assert path.read_text() == 'made'\n")
    root = recorded(tmp_path, {"data/a.txt": "a", "tests/test_write.py": write, "tests/test_read.py": read, **OTHER})
    assert record(root)["uncovered"] == {}
    change(root, "data/a.txt", "b")
    assert selected("HEAD", None, root) == only("tests/test_read.py", "tests/test_write.py")


def test_a_run_leaves_a_test_file_reading_an_untracked_file_nothing_created_uncovered(tmp_path):
    root = recorded(tmp_path, {"data/x.txt": "x", "tests/test_pre.py": READ.format(name="scratch/pre.txt"), **OTHER},
                    before=lambda root: change(root, "scratch/pre.txt", "pre"))
    assert record(root)["uncovered"] == {"tests/test_pre.py": "reads untracked scratch/pre.txt"}
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_pre.py")


def test_a_run_leaves_a_test_file_whose_process_ended_before_its_items_finished_uncovered(tmp_path):
    soft = "import pytest\n\ndef test_a():\n    pass\n\ndef test_b():\n    pytest.exit('stop', returncode=1)\n"
    hard = "import os\n\ndef test_a():\n    pass\n\ndef test_b():\n    os._exit(1)\n"
    root = recorded(tmp_path, {"tests/test_soft.py": soft, "tests/test_hard.py": hard, **OTHER}, check=False)
    ended = "its process ended before every item finished (exit 1)"
    assert record(root)["uncovered"] == {"tests/test_hard.py": ended, "tests/test_soft.py": ended}


def test_a_run_leaves_a_test_file_whose_process_crashed_uncovered(tmp_path):
    crash = "import os\n\ndef test():\n    os.abort()\n"
    root = recorded(tmp_path, {"tests/test_crash.py": crash, **OTHER}, check=False)
    assert record(root)["uncovered"] == {"tests/test_crash.py": "its process ended with exit -6"}


def test_a_run_treats_a_test_file_with_a_skipped_item_as_not_covered_by_its_record(tmp_path):
    skip = ("import pytest\n\n@pytest.mark.skipif(True, reason='platform')\ndef test():\n    import pkg.two\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/two.py": "Y = 1\n", "tests/test_skip.py": skip, **OTHER})
    assert record(root)["uncovered"] == {"tests/test_skip.py": "an item was skipped, failed, xfailed or deselected"}
    change(root, "pkg/two.py", "Y = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_skip.py")


def test_a_run_charges_what_a_module_reads_on_import_to_every_test_file_importing_it(tmp_path):
    loads = "from pathlib import Path\n\nX = (Path(__file__).parents[1] / 'data' / 'y.txt').read_text()\n"
    uses = "from pkg import loads\n\ndef test():\n    assert loads.X == 'y'\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/loads.py": loads, "data/y.txt": "y",
                               "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER})
    change(root, "data/y.txt", "z")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_a_run_charges_a_session_fixture_s_reads_to_every_test_file_using_it(tmp_path):
    fixture = ("\nimport pytest\n\n@pytest.fixture(scope='session')\ndef z():\n"
               "    return (Path(__file__).parent / 'data' / 'z.txt').read_text()\n")
    uses = "def test(z):\n    assert z == 'z'\n"
    root = recorded(tmp_path, {"data/z.txt": "z", "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER},
                    conftest=fixture)
    change(root, "data/z.txt", "w")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_a_run_charges_a_value_cached_in_memory_to_every_test_file_using_it(tmp_path):
    loads = ("import functools\nfrom pathlib import Path\n\n@functools.cache\ndef y():\n"
             "    return (Path(__file__).parents[1] / 'data' / 'y.txt').read_text()\n")
    uses = "from pkg import loads\n\ndef test():\n    assert loads.y() == 'y'\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/loads.py": loads, "data/y.txt": "y",
                               "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER})
    change(root, "data/y.txt", "z")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_a_run_charges_a_child_process_s_imports_to_the_file_that_started_it(tmp_path):
    child = ("import subprocess, sys\n\ndef test():\n"
             "    assert subprocess.run([sys.executable, '-c', {code!r}]).returncode == 0\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", **OTHER,
                               "tests/test_sub.py": child.format(code="import pkg.mod; assert pkg.mod.X == 1")})
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_sub.py")


def test_a_run_charges_a_program_that_is_not_python_with_the_whole_tree(tmp_path):
    shell = "import subprocess\n\ndef test():\n    subprocess.run(['sh', '-c', 'cat data/x.txt'], check=True)\n"
    root = recorded(tmp_path, {"data/x.txt": "x\n", "other/y.txt": "y\n", "tests/test_shell.py": shell, **OTHER})
    change(root, "other/y.txt", "z\n")
    assert selected("HEAD", None, root) == only("tests/test_shell.py")


def test_a_run_charges_a_module_loaded_from_a_path_to_its_loader(tmp_path):
    load = ("import importlib.util\nfrom pathlib import Path\n\ndef test():\n"
            "    path = Path(__file__).parents[1] / 'tools' / "
            "('helper' + '.private.py')\n    spec = importlib.util.spec_from_file_location('h', path)\n"
            "    module = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(module)\n"
            "    assert module.X == 1\n")
    root = recorded(tmp_path, {"tools/helper.private.py": "X = 1\n", "tests/test_spec.py": load, **OTHER})
    change(root, "tools/helper.private.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_spec.py")


def test_a_run_charges_a_module_loaded_from_bytecode_to_its_source(tmp_path):
    uses = "def test():\n    import pkg.mod\n    assert pkg.mod.X == 1\n"
    def compile(root):
        subprocess.run([sys.executable, "-m", "compileall", "-q", "pkg"], cwd=root, check=True)
        assert list((root / "pkg" / "__pycache__").glob("mod.*.pyc"))
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", "tests/test_uses.py": uses, **OTHER},
                    before=compile)
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_uses.py")


def test_a_run_charges_a_fork_child_that_execs_for_what_it_read_and_imported(tmp_path):
    forks = ("import os, sys\nfrom pathlib import Path\n\ndef test():\n    child = os.fork()\n    if child == 0:\n"
             "        (Path(__file__).parents[1] / 'data' / 'x.txt').read_text()\n"
             "        os.execv(sys.executable, [sys.executable, '-c', 'import pkg.mod'])\n"
             "    assert os.waitpid(child, 0)[1] == 0\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", "data/x.txt": "x", "other/y.txt": "y",
                               "tests/test_forks.py": forks, **OTHER})
    change(root, "other/y.txt", "z")
    assert selected("HEAD", None, root) == [ALWAYS]     # (the exec'd Python answers: no whole-repository read)
    git(root, "checkout", "other/y.txt")
    for path in ("data/x.txt", "pkg/mod.py"):
        change(root, path, "edit\n" if path.endswith("txt") else "X = 2\n")
        assert selected("HEAD", None, root) == only("tests/test_forks.py")
        git(root, "checkout", path)


def test_a_run_charges_forked_spawned_and_isolated_children_for_what_they_import(tmp_path):
    pool = ("import multiprocessing\nfrom concurrent.futures import ProcessPoolExecutor\nfrom pkg import work\n\n"
            "def test():\n"
            "    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context({method!r})) as pool:\n"
            "        assert list(pool.map(work.{function}, [0])) == [1]\n")
    isolated = ("import subprocess, sys\n\ndef test():\n    subprocess.run([sys.executable, '-I', '-c', "
                "'import sys; sys.path.insert(0, \".\"); import pkg.c'], check=True)\n")
    files = {"pkg/__init__.py": "", "pkg/a.py": "X = 1\n", "pkg/b.py": "X = 1\n", "pkg/c.py": "X = 1\n",
             "pkg/work.py": ("def fa(_):\n    import pkg.a\n    return pkg.a.X\n\n"
                             "def fb(_):\n    import pkg.b\n    return pkg.b.X\n"),
             "tests/test_fork.py": pool.format(method="fork", function="fa"),
             "tests/test_spawn.py": pool.format(method="spawn", function="fb"),
             "tests/test_isolated.py": isolated, **OTHER}
    root = recorded(tmp_path, files)
    for name, test in (("a", "fork"), ("b", "spawn"), ("c", "isolated")):
        change(root, f"pkg/{name}.py", "X = 1  # edit\n")
        assert f"tests/test_{test}.py" in selected("HEAD", None, root)
        git(root, "checkout", f"pkg/{name}.py")


def test_a_run_charges_a_fork_child_killed_past_its_exit_handlers_for_what_it_imported(tmp_path):
    killed = ("import os, signal\n\ndef test():\n    child = os.fork()\n    if child == 0:\n"
              "        import pkg.k\n        os.kill(os.getpid(), signal.SIGKILL)\n"
              "    assert os.waitpid(child, 0)[1] == signal.SIGKILL\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/k.py": "X = 1\n", "tests/test_killed.py": killed, **OTHER})
    change(root, "pkg/k.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_killed.py")


def test_a_run_charges_children_by_ancestry_and_a_child_nothing_answers_the_whole_repository(tmp_path):
    same = ("import subprocess, sys\nfrom pathlib import Path\nS = 'import sys; exec(sys.stdin.read())'\n\n"
            "def test():\n"
            "    subprocess.run([sys.executable, '-c', S], input={code!r}, text=True, "
            "cwd=Path(__file__).parents[1], check=True)\n")
    isolated = ("import subprocess, sys\nfrom pathlib import Path\n\ndef test(tmp_path):\n"
                "    script = Path(__file__).parents[1] / 'pkg' / 'c.py'\n"
                "    subprocess.run([sys.executable, '-I', str(script)], cwd=tmp_path, check=True)\n")
    wrapped = ("import os, subprocess, sys\nfrom pathlib import Path\n\ndef test(tmp_path):\n"
               "    wrapper = tmp_path / 'python'\n"
               "    wrapper.write_text('#!/bin/sh\\n\"' + sys.executable + '\" \"$@\"\\n')\n"
               "    wrapper.chmod(0o755)\n"
               "    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.environ['PYTHONPATH'], "
               "str(Path(__file__).parents[1])]))\n"
               "    subprocess.run([str(wrapper), '-c', 'import pkg.d'], cwd=tmp_path, env=env, "
               "check=True)\n")
    files = {"pkg/__init__.py": "", "pkg/c.py": "X = 1\n", "pkg/d.py": "X = 1\n", "pkg/e.py": "X = 1\n",
             "pkg/f.py": "X = 1\n",
             "tests/test_isolated.py": isolated, "tests/test_wrapped.py": wrapped,
             "tests/test_same_a.py": same.format(code="import pkg.e"),
             "tests/test_same_b.py": same.format(code="import pkg.f"),
             **OTHER}
    root = recorded(tmp_path, files)
    for name, expected, unselected in (("c", "isolated", ()), ("d", "wrapped", ()), ("e", "same_a", ("same_b",)),
                                       ("f", "same_b", ("same_a",))):
        change(root, f"pkg/{name}.py", "X = 1  # edit\n")
        assert f"tests/test_{expected}.py" in selected("HEAD", None, root)
        assert not {f"tests/test_{test}.py" for test in unselected} & set(selected("HEAD", None, root))
        git(root, "checkout", f"pkg/{name}.py")


def test_a_run_started_by_its_own_option_inside_another_recording_is_its_own_controller(tmp_path):
    outer = tmp_path / "outer" / RECORD
    site = outer.with_name(outer.name + ".parts") / "site"      # the enclosing run's, on the inherited path
    site.mkdir(parents=True)
    (site / "sitecustomize.py").write_text(read_stamp.SITECUSTOMIZE.format(
        option=read_stamp.OPTION, path=read_stamp.__file__, root=str(outer.parent)))
    grandchild = ("import subprocess, sys\nimport pkg.mod\n\ndef test():\n"
                  "    run = subprocess.run([sys.executable, '-c', 'import pkg.mod'], capture_output=True, text=True)\n"
                  "    assert pkg.mod.X == 1 and run.returncode == 0 and not run.stderr, run.stderr\n")
    root = recorded(tmp_path / "inner", {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", **OTHER,
                                         "tests/test_imports.py": grandchild},
                    env={"TE_RECORD_READS": str(outer), "TE_RECORD_ANCESTOR": "1", "PYTHONPATH": str(site)})
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_imports.py") and not outer.exists()


def test_a_run_is_not_recorded_unless_it_ran_the_whole_suite_from_a_clean_tree(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "tests/test_a.py": PASS, "tests/test_b.py": PASS})
    out = tmp_path / RECORD

    def run(*args):
        return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                               "-q", *args], cwd=tmp_path, capture_output=True, text=True)
    assert "needs the whole suite" in (partial := run("tests/test_a.py")).stdout + partial.stderr and not out.exists()
    change(tmp_path, "tests/test_a.py", "def test():\n    assert True\n")
    assert "clean working tree" in (dirty := run("tests")).stdout + dirty.stderr and not out.exists()
    assert not list(tmp_path.glob("**/*.parts"))
    git(tmp_path, "commit", "-qam", "edit")
    assert run("tests").returncode == 0 and out.exists() and not list(tmp_path.glob("**/*.parts"))
