"""`tools/affected.py`, the documented pre-merge selection: the test files whose recorded accesses (`--record-reads`, a
snapshot of the tree and what each test file's process tree did to files, from `strace`) a diff touches, plus
`tests/test_behaviour_dump.py`; every test without a record. The selection rules run on hand-written records; the
recorder on one small repository whose test files ran under `strace`, each scenario a test file of it."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests import strace_reads
from tools.affected import ALWAYS, RECORD, ROOT, selected, suite

CONFTEST = """
import sys
from pathlib import Path

sys.path.insert(0, {root!r})
from tests import read_stamp


def pytest_addoption(parser):
    read_stamp.addoption(parser)


def pytest_configure(config):
    read_stamp.configure(config)


import pytest


@pytest.fixture(scope="session", autouse=True)
def common():
    (Path(__file__).parent / "common" / "session.txt").read_text()
"""
IGNORED = "__pycache__/\nscratch/\nbase/\n"
PASS = "def test():\n    pass\n"
OTHER = {"tests/test_other.py": PASS}
HERE = "from pathlib import Path\n\nROOT = Path(__file__).parents[1]\n\n\n"


class Link(str):
    """A symbolic link to this target, as a file's content."""


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def change(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    path.unlink(missing_ok=True)
    if isinstance(text, Link):
        path.symlink_to(text)
    else:
        path.write_text(text)


def commit(root, files):
    for name, text in files.items():
        change(root, name, text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")


def blobs(root):
    return {line.split("\t")[1]: " ".join(line.split()[:2]) for line in git(root, "ls-files", "-s").splitlines()}


def repo(root, files, runs=None, uncovered=None, session=()):
    """A committed repository of ``files``; with ``runs`` ({test file: reads}, the others reading nothing) a second
    commit adds a hand-written record of a run that had them (``uncovered``: {test file: why})."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    commit(root, {".gitignore": IGNORED, **files})
    if runs is not None:
        every = {path: [] for path in blobs(root) if path.startswith("tests/test_")}
        record = {"blobs": blobs(root), "uncovered": uncovered or {}, "session": list(session),
                  "runs": {**every, **runs}}
        (root / RECORD).parent.mkdir(exist_ok=True)
        (root / RECORD).write_text(json.dumps(record))
        git(root, "add", "-A")
        git(root, "commit", "-qm", "record")
    return root


def record(root, env=None, args=(), check=True):
    """Run the suite of ``root`` under `--record-reads`, the record at ``RECORD``."""
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                          str(root / RECORD), f"--basetemp={root / 'base'}", "-q", "tests", *args],
                         cwd=root, capture_output=True, text=True, env={**os.environ, **(env or {})})
    assert run.returncode == 0 if check else (root / RECORD).exists(), run.stdout + run.stderr
    return json.loads((root / RECORD).read_text())


def only(*tests):
    return sorted([*tests, ALWAYS])


def test_a_recorded_read_selects_its_readers_when_the_path_changes(tmp_path):
    root = repo(tmp_path, {"data/table.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["c:data/table.json"]})
    change(root, "data/table.json", "[]")
    assert selected(None, root) == only("tests/test_reader.py")


def test_a_recorded_listing_is_touched_by_an_entry_added_removed_or_retyped_not_by_a_content_change(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "data/sub/deep/two.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["l:data"]})
    change(root, "data/one.json", "[]")
    assert selected(None, root) == [ALWAYS]
    git(root, "checkout", "data/one.json")
    change(root, "data/sub/deep/three.json", "{}")
    assert selected(None, root) == [ALWAYS]     # (the listing of data sees no entry of its own change)
    git(root, "clean", "-fdq")
    change(root, "data/new/three.json", "{}")
    assert selected(None, root) == only("tests/test_reader.py")
    git(root, "clean", "-fdq")
    (root / "data/one.json").unlink()
    assert selected(None, root) == only("tests/test_reader.py")
    git(root, "checkout", "data/one.json")
    change(root, "data/one.json", Link("sub"))      # (a file become a link: the entry's type)
    assert selected(None, root) == only("tests/test_reader.py")


def test_a_recorded_probe_is_touched_by_a_path_appearing_vanishing_or_changing_type_mode_or_size(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "data/dir/x": "x", "tests/test_prober.py": "", **OTHER},
                {"tests/test_prober.py": ["p:data/one.json", "p:data/dir", "p:data/later"]})
    change(root, "data/one.json", "[1]")
    assert selected(None, root) == only("tests/test_prober.py")     # (a size)
    change(root, "data/one.json", "[]")
    assert selected(None, root) == [ALWAYS]       # (same size, other content: a probe does not see it)
    (root / "data/one.json").chmod(0o755)
    assert selected(None, root) == only("tests/test_prober.py")     # (the mode)
    git(root, "checkout", "data/one.json")
    change(root, "data/later", "l")
    assert selected(None, root) == only("tests/test_prober.py")
    (root / "data/later").unlink()
    (root / "data/dir/x").unlink()
    change(root, "data/dir", "now a file")
    assert selected(None, root) == only("tests/test_prober.py")


@pytest.mark.parametrize("name, mutate", [
    ("absent", lambda path: path.write_text("a")), ("dir", lambda path: path.rmdir()),
    ("file", lambda path: (path.unlink(), path.mkdir())), ("present", lambda path: path.unlink())])
def test_a_probe_of_an_untracked_path_is_compared_with_the_disk(tmp_path, name, mutate):
    reads = ["a:scratch/absent", "d:scratch/dir", "f:scratch/file", "e:scratch/present"]
    root = repo(tmp_path, {"tests/test_prober.py": "", **OTHER}, {"tests/test_prober.py": reads})
    (root / "scratch/dir").mkdir(parents=True)
    (root / "scratch/file").write_text("f")
    (root / "scratch/present").write_text("p")
    assert selected(None, root) == [ALWAYS]
    mutate(root / "scratch" / name)
    assert selected(None, root) == only("tests/test_prober.py")


def test_an_access_below_a_path_that_was_replaced_is_touched(tmp_path):
    files = {"data/real/x.txt": "x", "data/other/x.txt": "x", "data/ln": Link("real"), "tests/test_reader.py": "",
             **OTHER}
    root = repo(tmp_path, files, {"tests/test_reader.py": ["c:data/ln/x.txt"]})
    change(root, "data/ln", Link("other"))
    assert selected(None, root) == only("tests/test_reader.py")


def test_a_test_file_the_record_does_not_vouch_for_is_selected_by_any_change(tmp_path):
    files = {"data/one.json": "{}", "tests/test_skipped.py": "", **OTHER}
    root = repo(tmp_path, files, {}, {"tests/test_skipped.py": "an item was skipped"})
    change(root, "data/one.json", "[]")
    assert selected(None, root) == only("tests/test_skipped.py")


def test_a_test_file_the_record_has_no_run_of_is_selected_where_pytest_would_collect_it(tmp_path):
    config = '[tool.pytest.ini_options]\ntestpaths = ["checks"]\npython_files = ["check_*.py"]\n'
    root = repo(tmp_path, {"pyproject.toml": config, "checks/check_a.py": "", "checks/test_b.py": ""},
                {"checks/check_a.py": []})
    assert selected(None, root) == [ALWAYS]
    for name in ("checks/check_new.py", "checks/sub/check_deep.py"):
        change(root, name, "")
        assert selected(None, root) == only(name)
        (root / name).unlink()
    for name in ("checks/test_new.py", "tests/check_new.py", "checks/build/check_x.py"):
        change(root, name, "")
        assert selected(None, root) == [ALWAYS]
        (root / name).unlink()


def test_the_default_collection_is_every_test_or_check_file_at_any_depth():
    paths = ["tests/test_a.py", "tests/sub/b_test.py", "tests/helper.py", "tests/.hid/test_c.py", "test_root.py"]
    assert suite(paths, {}) == {"tests/test_a.py", "tests/sub/b_test.py", "test_root.py"}


def test_a_selection_of_every_test_file_is_the_single_line_tests(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_b.py": ""}, {"tests/test_b.py": ["c:data/one.json"]})
    change(root, "data/one.json", "[]")
    assert selected(None, root) == ["tests"]


def test_without_a_record_every_test_is_selected(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", **OTHER})
    change(root, "data/one.json", "[]")
    assert selected(None, root) == ["tests"]


def test_a_change_in_the_core_sources_counts_as_a_change_of_its_library(tmp_path):
    root = repo(tmp_path, {"tensor_engine/core.py": "X = 1\n", "formal/core/Op.lean": "", "tools/build_core.py": "",
                           "formal/TensorEngine/Core/Api.lean": "import TensorEngine.Core.Dep\n",
                           "formal/TensorEngine/Core/Dep.lean": "", "formal/lean-toolchain": "v1\n",
                           "tests/test_core.py": "", **OTHER}, {"tests/test_core.py": ["c:tensor_engine/core.py"]})
    for path in ("formal/core/Op.lean", "tools/build_core.py", "formal/TensorEngine/Core/Dep.lean",
                 "formal/lean-toolchain"):
        change(root, path, "changed\n")
        assert selected(None, root) == only("tests/test_core.py")
        git(root, "checkout", path)
    assert "formal/TensorEngine/Core/Protocol.lean" in __import__("tools.build_core").build_core.inputs()


def test_the_record_s_snapshot_not_the_merge_base_is_what_the_head_is_compared_with(tmp_path):
    root = repo(tmp_path, {"data/x.txt": "x", "docs/notes.md": "a", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["c:data/x.txt"]})
    commit(root, {"docs/notes.md": "b"})
    assert selected(None, root) == [ALWAYS]       # (a file nobody read)
    commit(root, {"data/x.txt": "y"})
    assert selected(None, root) == only("tests/test_reader.py")
    assert selected("HEAD", root) == only("tests/test_reader.py")


def test_a_read_common_to_every_test_file_is_folded_in_for_each(tmp_path):
    root = repo(tmp_path, {"data/common.txt": "c", "tests/test_solo.py": "", **OTHER},
                {"tests/test_solo.py": ["c:data/solo.txt"]}, session=["c:data/common.txt"])
    change(root, "data/common.txt", "d")
    assert selected(None, root) == ["tests"]


def test_the_accesses_of_a_trace_are_what_each_system_call_did(tmp_path):
    prefix = tmp_path / "trace"
    parent = [
        'execve("/missing/python", ["python", "-c", "x \\"y\\""], 0x7ffd /* 3 vars */) = 0',
        'openat(AT_FDCWD</r>, "a.txt", O_RDONLY|O_CLOEXEC) = 3</r/a.txt>',
        'openat(AT_FDCWD</r>, "w.txt", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4</r/w.txt>',
        'openat(AT_FDCWD</r>, "gone", O_RDONLY) = -1 ENOENT (No such file or directory)',
        'openat(AT_FDCWD</r>, "dir", O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY) = 5</r/dir>',
        "getdents64(5</r/dir>, 0x1 /* 2 entries */, 32768) = 48",
        'newfstatat(5</r/dir>, "e", {st_mode=S_IFREG|0644, st_size=3, ...}, 0) = 0',
        'newfstatat(AT_FDCWD</r>, "", {st_mode=S_IFREG|0644, ...}, AT_EMPTY_PATH) = 0',
        'readlink("ln", "target", 4096) = 6',
        'chdir("sub") = 0',
        'stat("odd\\nname", {st_mode=S_IFDIR|0755, st_size=4096, ...}) = 0',
        'rename("old", "new") = 0',
        'unlink("rm") = -1 EACCES (Permission denied)',
        "vfork() = 2",
        "exit_group(0) = ?",
    ]
    child = ['execve("/missing/cat", ["cat", "f) = 1"], 0x1 /* 1 var */) = 0',
             'openat(AT_FDCWD</r/sub>, "f", O_RDONLY) = 3</r/sub/f>', 'chdir("/x") = 0',
             'stat("y", 0x1) = -1 ENOENT (No such file or directory)']
    Path(f"{prefix}.1").write_text("\n".join(parent) + "\n")
    Path(f"{prefix}.2").write_text("\n".join(child) + "\n")
    assert strace_reads.accesses(str(prefix), "/r") == {
        ("content", "/missing/python", ""), ("content", "/r/a.txt", ""), ("write", "/r/w.txt", ""),
        ("probe", "/r/gone", "absent"), ("probe", "/r/dir", "present"), ("listing", "/r/dir", ""),
        ("probe", "/r/dir/e", "file"), ("content", "/r/ln", ""), ("probe", "/r/sub", "present"),
        ("probe", "/r/sub/odd\nname", "dir"), ("probe", "/r/sub/old", "present"), ("write", "/r/sub/old", ""),
        ("write", "/r/sub/new", ""), ("probe", "/r/sub/rm", "present"), ("content", "/missing/cat", ""),
        ("content", "/r/sub/f", ""), ("probe", "/x", "present"), ("probe", "/x/y", "absent")}


def test_a_trace_line_the_parser_cannot_read_refuses_the_trace(tmp_path):
    Path(f"{tmp_path}/trace.1").write_text('openat(AT_FDCWD</r>, "a", O_RDONLY <unfinished ...>\n')
    with pytest.raises(ValueError, match="cannot read"):
        strace_reads.accesses(f"{tmp_path}/trace", "/r")


def files_of(**sources):
    return {f"tests/test_{name}.py": HERE + source for name, source in sources.items()}


SHARED = HERE + "def read():\n    return (ROOT / 'calls' / 'x.txt').read_text()\n"
SCENARIO = {
    "conftest.py": CONFTEST.format(root=str(ROOT)),
    "common/session.txt": "s", "wrap/data.txt": "d", "link/real.txt": "r", "link/other.txt": "o",
    "link/ln.txt": Link("real.txt"), "shape/probed/x": "x", "shape/listed/x": "x", "scan/a.txt": "aaa",
    "mode/tool.sh": "echo\n", "baseline/x.txt": "b", "docs/notes.md": "n", "calls/x.txt": "x", "chdir/x.txt": "x",
    "writes/a.txt": "a", "later/.keep": "",
    "wrap/run.sh": "#!/bin/sh\ncat wrap/data.txt > /dev/null\nexec \"$1\" -c pass\n",
    **{f"pkg/{name}.py": text for name, text in {
        "__init__": "", "mod": "X = 1\n", "shared": SHARED, "child": "X = 1\n", "forked": "X = 1\n",
        "killed": "X = 1\n", "iso": "X = 1\n"}.items()},
    **files_of(
        wrapper="import subprocess, sys\n\ndef test():\n"
                "    subprocess.run(['sh', 'wrap/run.sh', sys.executable], cwd=ROOT, check=True)\n",
        symlink="def test():\n    assert (ROOT / 'link' / 'ln.txt').read_text()\n",
        probed_dir="def test():\n    assert (ROOT / 'shape' / 'probed').is_dir()\n",
        listed_dir="import os\n\ndef test():\n    assert os.listdir(ROOT / 'shape' / 'listed') == ['x']\n",
        scandir="import os\n\ndef test():\n    assert [e.stat().st_size for e in os.scandir(ROOT / 'scan')] == [3]\n",
        imports="def test():\n    import pkg.mod\n    assert pkg.mod.X == 1\n",
        mode="import os\n\ndef test():\n    assert not os.access(ROOT / 'mode' / 'tool.sh', os.X_OK)\n",
        ignored="def test():\n    assert not (ROOT / 'scratch' / 'cache.txt').exists()\n",
        absent="def test():\n    assert not (ROOT / 'later' / 'x.txt').exists()\n",
        baseline="def test():\n    assert (ROOT / 'baseline' / 'x.txt').read_text()\n",
        plain="def test():\n    pass\n",
        calls="from pkg import shared\n\ndef test():\n    assert shared.read() == 'x'\n",
        uses="from pkg import shared\n\ndef test():\n    assert shared.read\n",
        chdir="import os\n\ndef test():\n    here = os.getcwd()\n    os.chdir(ROOT / 'chdir')\n    try:\n"
              "        assert open('x.txt').read()\n    finally:\n        os.chdir(here)\n",
        child="import subprocess, sys\n\ndef test():\n"
              "    subprocess.run([sys.executable, '-c', 'import pkg.child'], cwd=ROOT, check=True)\n",
        forks="import os, sys\n\ndef test():\n    child = os.fork()\n    if child == 0:\n"
              "        os.execv(sys.executable, [sys.executable, '-c', 'import pkg.forked'])\n"
              "    assert os.waitpid(child, 0)[1] == 0\n",
        killed="import os, signal\n\ndef test():\n    child = os.fork()\n    if child == 0:\n"
               "        import pkg.killed\n        os.kill(os.getpid(), signal.SIGKILL)\n"
               "    assert os.waitpid(child, 0)[1] == signal.SIGKILL\n",
        isolated="import subprocess, sys\n\ndef test(tmp_path):\n"
                 "    subprocess.run([sys.executable, '-I', str(ROOT / 'pkg' / 'iso.py')], cwd=tmp_path, check=True)\n",
        write="import os\n\ndef test():\n    (ROOT / 'writes' / 'a.txt').read_text()\n"
              "    (ROOT / 'scratch').mkdir(exist_ok=True)\n    (ROOT / 'scratch' / 'out.txt').write_text('made')\n"
              "    (Path(os.environ['SYNC']) / 'done').write_text('')\n",
        read="import os, time\n\ndef test():\n    while not (Path(os.environ['SYNC']) / 'done').exists():\n"
             "        time.sleep(0.05)\n    assert (ROOT / 'scratch' / 'out.txt').read_text() == 'made'\n",
        untracked="def test():\n    assert (ROOT / 'scratch' / 'pre.txt').read_text()\n",
        skipped="import pytest\n\n@pytest.mark.skipif(True, reason='platform')\ndef test():\n    pass\n",
        soft="import pytest\n\ndef test_a():\n    pass\n\ndef test_b():\n    pytest.exit('stop', returncode=1)\n",
        hard="import os\n\ndef test_a():\n    pass\n\ndef test_b():\n    os._exit(1)\n",
        crash="import os\n\ndef test():\n    os.abort()\n")}


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """The scenario repository after a `--record-reads` run (its bytecode compiled first, `PYTHONPYCACHEPREFIX` set, its
    basetemp inside it), and the record."""
    root = tmp_path_factory.mktemp("recording")
    sync = tmp_path_factory.mktemp("sync")
    repo(root, SCENARIO)
    subprocess.run([sys.executable, "-m", "compileall", "-q", "pkg"], cwd=root, check=True)
    change(root, "scratch/pre.txt", "pre")
    found = record(root, {"SYNC": str(sync), "PYTHONPYCACHEPREFIX": str(sync / "prefix")}, check=False)
    return root, found


@pytest.fixture
def scenario(recording, tmp_path):
    """A copy of the recorded repository, committed with its record."""
    root = tmp_path / "copy"
    shutil.copytree(recording[0], root, symlinks=True, ignore=shutil.ignore_patterns("base"))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "record")
    return root


UNCOVERED = ("crash", "hard", "skipped", "soft", "untracked")      # (the scenario's, selected by any change)


def unit(name):
    return f"tests/test_{name}.py"


def picked(*names):
    """The selection of exactly these scenario test files, the uncovered ones and the always-run one."""
    return only(*(unit(name) for name in {*names, *UNCOVERED}))


def test_a_program_that_is_not_python_reading_a_file_before_it_execs_python_is_a_reader_of_it(scenario):
    change(scenario, "wrap/data.txt", "e")
    assert selected(None, scenario) == picked("wrapper")


def test_a_read_through_a_symlink_is_a_read_of_the_link_and_of_its_target(scenario):
    change(scenario, "link/real.txt", "edited")
    assert selected(None, scenario) == picked("symlink")
    git(scenario, "checkout", "link/real.txt")
    change(scenario, "link/ln.txt", Link("other.txt"))
    assert selected(None, scenario) == picked("symlink")


def test_a_directory_probed_becoming_a_file_and_a_file_listed_becoming_a_directory_select_their_readers(scenario):
    change(scenario, "shape/probed", "a file now")
    assert selected(None, scenario) == picked("probed_dir")
    git(scenario, "checkout", "shape/probed")
    (scenario / "shape/listed/x").unlink()
    change(scenario, "shape/listed/x/z", "z")
    assert selected(None, scenario) == picked("listed_dir")


def test_a_directory_entry_stat_selects_its_reader_by_the_size_alone(scenario):
    change(scenario, "scan/a.txt", "bbb")
    assert selected(None, scenario) == picked()     # (a size probe does not see the content)
    change(scenario, "scan/a.txt", "aaaa")
    assert selected(None, scenario) == picked("scandir")


def test_bytecode_beside_its_source_is_a_read_of_it_whatever_the_recording_environment_set(scenario):
    change(scenario, "pkg/mod.py", "X = 1  # edited\n")
    assert selected(None, scenario) == picked("imports")


def test_making_a_probed_file_executable_selects_its_prober(scenario):
    (scenario / "mode/tool.sh").chmod(0o755)
    assert selected(None, scenario) == picked("mode")


def test_an_ignored_file_appearing_where_a_test_file_probed_it_absent_selects_it(scenario):
    change(scenario, "scratch/cache.txt", "now")
    assert selected(None, scenario) == picked("ignored")


def test_a_path_that_did_not_exist_selects_the_test_file_that_looked_for_it_when_it_appears(scenario):
    change(scenario, "later/x.txt", "now")
    assert selected(None, scenario) == picked("absent")


def test_a_test_file_added_anywhere_pytest_collects_is_selected_with_every_file_that_listed_its_directory(scenario):
    for name in ("tests/foo_test.py", "tests/sub/test_x.py"):
        change(scenario, name, PASS)
        assert selected(None, scenario) == ["tests"]    # (the import system lists tests/ in every test file's process)
        git(scenario, "clean", "-fdq")


def test_an_entry_added_where_every_process_lists_or_probes_selects_every_test_file(scenario):
    for name in ("notes.md", "tests/helper.py", "tests/conftest.py"):
        change(scenario, name, "x = 1\n")
        assert selected(None, scenario) == ["tests"], name
        git(scenario, "clean", "-fdq")
    change(scenario, "conftest.py", scenario.joinpath("conftest.py").read_text() + "\n")
    assert selected(None, scenario) == ["tests"]
    git(scenario, "checkout", "conftest.py")
    change(scenario, "common/session.txt", "t")
    assert selected(None, scenario) == ["tests"]


def test_editing_one_test_file_or_adding_a_file_nobody_lists_selects_no_other_test_file(scenario):
    change(scenario, "tests/test_plain.py", "def test():\n    assert True\n")
    assert selected(None, scenario) == picked("plain")
    git(scenario, "checkout", "tests/test_plain.py")
    change(scenario, "docs/extra.md", "e")
    assert selected(None, scenario) == picked()


def test_a_tracked_read_below_a_basetemp_inside_the_repository_is_kept(scenario):
    change(scenario, "baseline/x.txt", "edited")
    assert selected(None, scenario) == picked("baseline")


def test_a_read_is_charged_to_the_test_file_whose_process_made_it_through_shared_code(scenario):
    change(scenario, "calls/x.txt", "y")
    assert selected(None, scenario) == picked("calls")
    git(scenario, "checkout", "calls/x.txt")
    change(scenario, "pkg/shared.py", SHARED + "\n")
    assert selected(None, scenario) == picked("calls", "uses")


def test_a_relative_open_after_a_chdir_is_the_file_of_that_working_directory(scenario):
    change(scenario, "chdir/x.txt", "y")
    assert selected(None, scenario) == picked("chdir")


@pytest.mark.parametrize("name, test", [("child", "child"), ("forked", "forks"), ("killed", "killed"),
                                        ("iso", "isolated")])
def test_what_a_descendant_process_imports_or_reads_is_read_by_its_test_file(scenario, name, test):
    change(scenario, f"pkg/{name}.py", "X = 1  # edited\n")
    assert selected(None, scenario) == picked(test)


def test_a_reader_of_an_untracked_file_a_test_file_wrote_has_that_writer_s_reads(scenario):
    change(scenario, "writes/a.txt", "b")
    assert selected(None, scenario) == picked("read", "write")


def test_a_test_file_that_did_not_finish_or_pass_or_reads_what_nothing_wrote_is_uncovered_and_always_selected(
        scenario, recording):
    ended = "its process ended before every item finished (exit 1)"
    assert recording[1]["uncovered"] == {
        unit("crash"): "its process ended with exit -6", unit("hard"): ended, unit("soft"): ended,
        unit("skipped"): "an item was skipped, failed, xfailed or deselected",
        unit("untracked"): "reads untracked scratch/pre.txt"}
    change(scenario, "docs/notes.md", "edited")
    assert selected(None, scenario) == picked()


def test_a_read_common_to_every_test_file_is_folded_into_the_session(recording):
    assert "c:common/session.txt" in recording[1]["session"]
    assert "c:common/session.txt" not in recording[1]["runs"][unit("plain")]


def test_a_run_is_not_recorded_unless_it_ran_the_whole_suite_from_a_clean_tree(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s",
                    "tests/test_a.py": PASS, "tests/test_b.py": PASS})
    out = tmp_path / RECORD

    def run(*args):
        return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                               "-q", *args], cwd=tmp_path, capture_output=True, text=True)
    assert "needs the whole suite" in (partial := run("tests/test_a.py")).stdout + partial.stderr and not out.exists()
    change(tmp_path, "tests/test_a.py", "def test():\n    assert True\n")
    assert "clean working tree" in (dirty := run("tests")).stdout + dirty.stderr and not out.exists()
    git(tmp_path, "commit", "-qam", "edit")
    assert run("tests").returncode == 0 and out.exists()


def test_a_run_without_strace_is_refused(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", **OTHER})
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                          str(tmp_path / RECORD), "-q", "tests"], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PATH": str(tmp_path)})
    assert "needs strace" in run.stdout + run.stderr and not (tmp_path / RECORD).exists()
