"""`tools/affected.py`, the documented pre-merge selection: the test files whose recorded accesses (`--record-reads`:
what each test file's process tree did to files, from `strace`, with the fingerprint the disk gave each) the disk no
longer matches, plus `tests/test_behaviour_dump.py`; every test without a record. The selection rules run on
hand-written records; the recorder and the trace parser on traces and on one small repository whose test files ran
under `strace`, each scenario a test file of it."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from tests import fingerprint, strace_reads
from tools.affected import ALWAYS, RECORD, ROOT, selected, suite

CONFTEST = """
import sys
from pathlib import Path

sys.path.insert(0, {root!r})
from tests import record_reads


def pytest_addoption(parser):
    record_reads.addoption(parser)


def pytest_configure(config):
    record_reads.configure(config)


import pytest


@pytest.fixture(scope="session", autouse=True)
def common():
    (Path(__file__).parent / "common" / "session.txt").read_text()
"""
PASS = "def test():\n    pass\n"
OTHER = {"tests/test_other.py": PASS}
HERE = "from pathlib import Path\n\nROOT = Path(__file__).parents[1]\n\n\n"


class Link(str):
    """A symbolic link to this target, as a file's content."""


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


def repo(root, files, runs=None, uncovered=None, session=()):
    """A repository of ``files``; with ``runs`` ({test file: keys}, the other test files reading nothing) a hand-written
    record, with the fingerprints the disk gives its keys now (``uncovered``: {test file: why})."""
    for name, text in files.items():
        change(root, name, text)
    if runs is not None:
        every = {path: [] for path in suite(root)}
        keys = {key for reads in (*runs.values(), session) for key in reads}
        record = {"fingerprints": {key: fingerprint.fingerprint(key[0], f"{root}/{key[2:]}") for key in keys},
                  "uncovered": uncovered or {}, "session": list(session), "runs": {**every, **runs}}
        (root / RECORD).parent.mkdir(exist_ok=True)
        (root / RECORD).write_text(json.dumps(record))
    return root


def record(root, env=None, args=(), target=None, check=True):
    """Run the suite of ``root`` under `--record-reads`, the record at ``target`` (default ``RECORD``)."""
    out = target or root / RECORD
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                          f"--basetemp={root / 'base'}", "-q", "tests", *args],
                         cwd=root, capture_output=True, text=True, env={**os.environ, **(env or {})})
    assert run.returncode == 0 if check else out.exists(), run.stdout + run.stderr
    return json.loads(out.read_text())


def only(*tests):
    return sorted([*tests, ALWAYS])


def test_a_recorded_content_read_selects_its_readers_when_the_bytes_change_even_to_the_same_size(tmp_path):
    root = repo(tmp_path, {"data/table.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["c:data/table.json"]})
    assert selected(root) == [ALWAYS]
    change(root, "data/table.json", "[]")
    assert selected(root) == only("tests/test_reader.py")


def test_a_recorded_listing_is_not_touched_by_an_entry_s_content_a_deeper_entry_or_bytecode(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "data/sub/deep/two.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["l:data"]})
    change(root, "data/one.json", "[]")
    change(root, "data/sub/deep/three.json", "{}")
    change(root, "data/__pycache__/x.pyc", "")
    assert selected(root) == [ALWAYS]


@pytest.mark.parametrize("edit", [
    lambda root: change(root, "data/new.json", "{}"), lambda root: change(root, "data/empty", ""),
    lambda root: (root / "data/dir").mkdir(), lambda root: (root / "data/one.json").unlink(),
    lambda root: change(root, "data/one.json", Link("sub"))], ids=["added", "empty file", "directory", "removed",
                                                                  "retyped"])
def test_a_recorded_listing_is_touched_by_an_entry_added_removed_or_retyped(tmp_path, edit):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["l:data"]})
    edit(root)
    assert selected(root) == only("tests/test_reader.py")


def test_a_recorded_probe_is_touched_by_a_path_appearing_vanishing_or_changing_type_mode_or_size(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "data/dir/x": "x", "tests/test_prober.py": "", **OTHER},
                {"tests/test_prober.py": ["p:data/one.json", "p:data/dir", "p:data/later"]})
    change(root, "data/one.json", "[1]")
    assert selected(root) == only("tests/test_prober.py")     # (a size)
    change(root, "data/one.json", "[]")
    assert selected(root) == [ALWAYS]       # (a probe records no content)
    change(root, "data/dir/y", "y")
    assert selected(root) == [ALWAYS]       # (a directory's entries are a listing's)
    (root / "data/one.json").chmod(0o755)
    assert selected(root) == only("tests/test_prober.py")     # (the mode)
    (root / "data/one.json").chmod(0o644)
    change(root, "data/later", "l")
    assert selected(root) == only("tests/test_prober.py")
    (root / "data/later").unlink()
    shutil.rmtree(root / "data/dir")
    assert selected(root) == only("tests/test_prober.py")
    change(root, "data/dir", "now a file")
    assert selected(root) == only("tests/test_prober.py")


def test_an_access_below_a_path_that_was_replaced_is_touched_even_where_the_bytes_are_the_same(tmp_path):
    files = {"data/real/x.txt": "x", "data/other/x.txt": "x", "data/ln": Link("real"), "tests/test_reader.py": "",
             **OTHER}
    root = repo(tmp_path, files, {"tests/test_reader.py": ["c:data/ln/x.txt", "a:data/ln", "a:data"]})
    assert selected(root) == [ALWAYS]
    change(root, "data/ln", Link("other"))
    assert selected(root) == only("tests/test_reader.py")


def test_a_test_file_the_record_does_not_vouch_for_is_selected_by_any_change(tmp_path):
    files = {"data/one.json": "{}", "tests/test_skipped.py": "", **OTHER}
    root = repo(tmp_path, files, {}, {"tests/test_skipped.py": "an item was skipped"})
    assert selected(root) == only("tests/test_skipped.py")


@pytest.mark.parametrize("name, collected", [
    ("checks/check_new.py", True), ("checks/sub/check_deep.py", True), ("checks/data/check_ignored.py", True),
    ("checks/test_new.py", False), ("tests/check_new.py", False), ("checks/build/check_x.py", False)])
def test_a_test_file_the_record_has_no_run_of_is_selected_where_pytest_would_collect_it(tmp_path, name, collected):
    config = '[tool.pytest.ini_options]\ntestpaths = ["checks"]\npython_files = ["check_*.py"]\n'
    root = repo(tmp_path, {"pyproject.toml": config, "checks/check_a.py": "", "checks/test_b.py": ""},
                {"checks/check_a.py": []})
    assert selected(root) == [ALWAYS]
    change(root, name, "")
    assert selected(root) == (only(name) if collected else [ALWAYS])


def test_a_test_file_in_an_ignored_directory_is_collectable_whatever_git_ignores(tmp_path):
    root = repo(tmp_path, {".gitignore": "data/\n", "tests/test_a.py": ""}, {"tests/test_a.py": []})
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    change(root, "tests/data/test_new.py", PASS)
    assert subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "tests/data/test_new.py"]).returncode == 0
    assert selected(root) == only("tests/data/test_new.py")


def test_the_default_collection_is_every_test_or_check_file_at_any_depth(tmp_path):
    for name in ("tests/test_a.py", "tests/sub/b_test.py", "tests/helper.py", "tests/.hid/test_c.py", "test_root.py"):
        change(tmp_path, name, "")
    assert suite(tmp_path) == ["test_root.py", "tests/sub/b_test.py", "tests/test_a.py"]


def test_a_selection_of_every_test_file_is_the_single_line_tests(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_b.py": ""}, {"tests/test_b.py": ["c:data/one.json"]})
    change(root, "data/one.json", "[]")
    assert selected(root) == ["tests"]


def test_without_a_record_every_test_is_selected(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", **OTHER})
    assert selected(root) == ["tests"]


def test_a_read_common_to_every_test_file_is_folded_in_for_each(tmp_path):
    root = repo(tmp_path, {"data/common.txt": "c", "tests/test_solo.py": "", **OTHER},
                {"tests/test_solo.py": ["c:data/solo.txt"]}, session=["c:data/common.txt"])
    change(root, "data/common.txt", "d")
    assert selected(root) == ["tests"]


def lines_of(tmp_path, *lines):
    path = tmp_path / "trace"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_accesses_of_a_trace_are_what_each_system_call_did(tmp_path):
    trace = lines_of(
        tmp_path,
        '1  execve("/missing/python", ["python", "-c", "x \\"y\\""], 0x7ffd /* 3 vars */) = 0',
        '1  openat(AT_FDCWD</r>, "a.txt", O_RDONLY|O_CLOEXEC) = 3</r/a.txt>',
        '1  openat(AT_FDCWD</r>, "w.txt", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4</r/w.txt>',
        '1  openat(AT_FDCWD</r>, "log", O_WRONLY|O_APPEND) = 4</r/log>',
        '1  openat(AT_FDCWD</r>, "gone", O_RDONLY) = -1 ENOENT (No such file or directory)',
        '1  openat(AT_FDCWD</r>, "dir", O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY) = 5</r/dir>',
        "1  getdents64(5</r/dir>, 0x1 /* 2 entries */, 32768) = 48",
        '1  newfstatat(5</r/dir>, "e", {st_mode=S_IFREG|0644, st_size=3, ...}, 0) = 0',
        '1  newfstatat(AT_FDCWD</r>, "", {st_mode=S_IFREG|0644, ...}, AT_EMPTY_PATH) = 0',
        '1  openat(AT_FDCWD</r>, "odd\\nname\\303\\251", O_RDONLY) = 6</r/odd\\nname\\303\\251>',
        '1  newfstatat(6</r/odd\\nname\\303\\251>, "", {st_mode=S_IFREG|0644, ...}, AT_EMPTY_PATH) = 0',
        '1  readlink("ln", "target", 4096) = 6',
        '1  chdir("sub") = 0',
        '1  stat("rel", {st_mode=S_IFDIR|0755, st_size=4096, ...}) = 0',
        '1  rename("old", "new") = 0',
        '1  unlink("rm") = -1 EACCES (Permission denied)',
        "1  vfork( <unfinished ...>",
        '2  execve("/missing/cat", ["cat", "f) = 1"], 0x1 /* 1 var */ <unfinished ...>',
        "1  <... vfork resumed>) = 2",
        "2  <... execve resumed>) = 0",
        '2  openat(AT_FDCWD</r/sub>, "f", O_RDONLY) = 3</r/sub/f>',
        '2  chdir("/x") = 0',
        '2  stat("y", 0x1) = -1 ENOENT (No such file or directory)',
        "2  +++ exited with 0 +++",
        '1  stat("z", 0x1) = 0',
        "1  exit_group(0) = ?",
        "1  +++ exited with 0 +++")
    assert strace_reads.accesses(trace, "/r") == {
        ("content", "/missing/python"), ("content", "/r/a.txt"), ("probe", "/r/a.txt"), ("write", "/r/w.txt"),
        ("probe", "/r/w.txt"), ("write", "/r/log"), ("probe", "/r/log"), ("probe", "/r/gone"), ("probe", "/r/dir"),
        ("listing", "/r/dir"), ("probe", "/r/dir/e"), ("probe", "/r"), ("content", "/r/odd\nnameé"),
        ("probe", "/r/odd\nnameé"), ("content", "/r/ln"), ("probe", "/r/sub"), ("probe", "/r/sub/rel"),
        ("probe", "/r/sub/old"), ("write", "/r/sub/old"), ("write", "/r/sub/new"), ("probe", "/r/sub/rm"),
        ("content", "/missing/cat"), ("content", "/r/sub/f"), ("probe", "/r/sub/f"), ("probe", "/x"),
        ("probe", "/x/y"), ("probe", "/r/sub/z")}


def test_a_thread_shares_its_process_s_working_directory_and_a_fork_has_a_copy(tmp_path):
    trace = lines_of(
        tmp_path,
        "1  clone3({flags=CLONE_VM|CLONE_FS|CLONE_SIGHAND|CLONE_THREAD, exit_signal=0} => {parent_tid=[2]}, 88) = 2",
        '2  chdir("/t") = 0',
        '1  stat("a", 0x1) = 0',
        "1  clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x1) = 3",
        '3  chdir("/f") = 0',
        '1  stat("b", 0x1) = 0',
        '3  stat("c", 0x1) = 0',
        "3  +++ exited with 0 +++",
        "2  +++ exited with 0 +++",
        "1  +++ exited with 0 +++")
    assert strace_reads.accesses(trace, "/r") == {
        ("probe", "/t"), ("probe", "/t/a"), ("probe", "/f"), ("probe", "/t/b"), ("probe", "/f/c")}


def test_a_pid_reused_after_an_exit_is_a_new_process_that_starts_where_its_creator_was(tmp_path):
    trace = lines_of(
        tmp_path,
        "1  vfork( <unfinished ...>",
        '2  chdir("/x") = 0',
        "1  <... vfork resumed>) = 2",
        "2  +++ exited with 0 +++",
        "1  vfork( <unfinished ...>",
        '2  stat("rel", 0x1) = 0',
        "1  <... vfork resumed>) = 2",
        '1  stat("here", <unfinished ...>',
        '2  stat("there", <unfinished ...>',
        "1  <... stat resumed>0x1) = 0",
        "2  <... stat resumed>0x1) = 0",
        "2  +++ exited with 0 +++",
        "1  +++ exited with 0 +++")
    assert strace_reads.accesses(trace, "/r") == {
        ("probe", "/x"), ("probe", "/r/rel"), ("probe", "/r/here"), ("probe", "/r/there")}


EXIT = "1  +++ exited with 0 +++"


@pytest.mark.parametrize("lines, why", [
    (["1  ???", EXIT], "cannot read the call"),
    (["strange output", EXIT], "cannot read the line"),
    (["1  getdents64(5, 0x1 /* 2 entries */, 32768) = 48", EXIT], "holds no path"),
    (['1  newfstatat(5, "e", {st_mode=S_IFREG|0644}, 0) = 0', EXIT], "holds no path"),
    (['1  frobnicateat(AT_FDCWD</r>, "e") = 0', EXIT], "not resolved against its directory descriptor"),
    (["1  io_uring_setup(8, {...}) = -1 ENOSYS (Function not implemented)", EXIT], "io_uring_setup"),
    (["1  open_by_handle_at(3</r>, {...}, O_RDONLY) = 4", EXIT], "open_by_handle_at"),
    (['1  name_to_handle_at(AT_FDCWD</r>, "x", {...}, 0x1, 0) = 0', EXIT], "name_to_handle_at"),
    (['1  fanotify_mark(3, FAN_MARK_ADD, FAN_ACCESS, AT_FDCWD</r>, "x") = 0', EXIT], "fanotify_mark"),
    (['1  open_tree(AT_FDCWD</r>, "x", 0) = 4', EXIT], "open_tree"),
    (['1  chroot("/x") = 0', EXIT], "chroot"),
    (['1  stat("x", 0x1) = 0', '9  stat("y", 0x1) = 0', EXIT], "appears with 0 spawns in progress"),
    (["1  vfork( <unfinished ...>", '2  chdir("/x") = 0', "1  <... vfork resumed>) = 2", "1  vfork( <unfinished ...>",
      "2  vfork( <unfinished ...>", '3  stat("y", 0x1) = 0', EXIT], "appears with 2 spawns in progress"),
    (["1  <... stat resumed>0x1) = 0", EXIT], "resumed a call it had not started"),
    (['1  stat("x", 0x1) = 0'], "ends before its first process did")])
def test_a_trace_the_parser_cannot_account_for_is_refused(tmp_path, lines, why):
    with pytest.raises(ValueError, match=why):
        strace_reads.accesses(lines_of(tmp_path, *lines), "/r")


def test_a_missing_or_truncated_trace_is_refused_not_empty(tmp_path):
    with pytest.raises(ValueError, match="no trace"):
        strace_reads.accesses(tmp_path / "none", "/r")
    (tmp_path / "cut").write_text('1  stat("x", 0x1) = 0\n1  +++ exited with 0 +++')
    with pytest.raises(ValueError, match="ends before"):
        strace_reads.accesses(tmp_path / "cut", "/r")


def files_of(**sources):
    return {f"tests/test_{name}.py": HERE + source for name, source in sources.items()}


SHARED = HERE + "def read():\n    return (ROOT / 'calls' / 'x.txt').read_text()\n"
SCENARIO = {
    "conftest.py": CONFTEST.format(root=str(ROOT)),
    "common/session.txt": "s", "wrap/data.txt": "d", "link/real.txt": "r", "link/other.txt": "o",
    "link/ln.txt": Link("real.txt"), "shape/probed/x": "x", "shape/listed/x": "x", "scan/a.txt": "aaa",
    "mode/tool.sh": "echo\n", "baseline/x.txt": "b", "docs/notes.md": "n", "calls/x.txt": "x", "chdir/x.txt": "x",
    "chdir/t.txt": "t", "chdir2/u.txt": "u", "fchdir/y.txt": "y", "writes/a.txt": "a", "writes/log.txt": "l",
    "later/.keep": "",
    "wrap/run.sh": "#!/bin/sh\ncat wrap/data.txt > /dev/null\nexec \"$1\" -c pass\n",
    **{f"pkg/{name}.py": text for name, text in {
        "__init__": "", "mod": "X = 1\n", "shared": SHARED, "child": "X = 1\n", "forked": "X = 1\n",
        "killed": "X = 1\n", "iso": "X = 1\n"}.items()},
    **files_of(
        wrapper="import subprocess, sys\n\ndef test():\n"
                "    subprocess.run(['sh', 'wrap/run.sh', sys.executable], cwd=ROOT, check=True)\n",
        symlink="def test():\n    assert (ROOT / 'link' / 'ln.txt').read_text()\n",
        probed_dir="def test():\n    assert (ROOT / 'shape' / 'probed').is_dir()\n",
        listed_dir="import os\n\ndef test():\n    assert os.listdir(ROOT / 'shape' / 'listed')\n",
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
              "        assert os.stat('x.txt').st_size == 1\n        assert os.access('x.txt', os.R_OK)\n"
              "    finally:\n        os.chdir(here)\n",
        fchdir="import os\n\ndef test():\n    here = os.getcwd()\n    fd = os.open(ROOT / 'fchdir', os.O_RDONLY)\n"
               "    os.fchdir(fd)\n    try:\n        assert os.stat('y.txt').st_size == 1\n    finally:\n"
               "        os.chdir(here)\n        os.close(fd)\n",
        threads="import os, threading\n\ndef test():\n    here, seen = os.getcwd(), []\n    os.chdir(ROOT / 'chdir')\n"
                "    def work():\n        seen.append(os.stat('t.txt').st_size)\n        os.chdir(ROOT / 'chdir2')\n"
                "    thread = threading.Thread(target=work)\n    thread.start()\n    thread.join()\n"
                "    seen.append(os.stat('u.txt').st_size)\n    os.chdir(here)\n    assert seen == [1, 1]\n",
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
        write="(ROOT / 'scratch').mkdir(exist_ok=True)\n\ndef test():\n    (ROOT / 'writes' / 'a.txt').read_text()\n"
              "    (ROOT / 'scratch' / 'out.txt').write_text('made')\n",
        read="def test():\n    path = ROOT / 'scratch' / 'out.txt'\n"
             "    assert not path.exists() or path.read_text() == 'made'\n",
        untracked="def test():\n    assert (ROOT / 'scratch' / 'pre.txt').read_text()\n",
        sized="import os\n\ndef test():\n    assert os.stat(ROOT / 'scratch' / 'size.txt').st_size == 2\n",
        victim="def test():\n    path = ROOT / 'scratch' / 'victim.txt'\n"
               "    assert not path.exists() or path.read_text()\n",
        unlinker="def test():\n    (ROOT / 'scratch' / 'victim.txt').unlink(missing_ok=True)\n",
        appender="def test():\n    (ROOT / 'writes' / 'log.txt').open('a').close()\n",
        modskip="import pytest\n\npytest.skip('platform', allow_module_level=True)\n",
        skipped="import pytest\n\n@pytest.mark.skipif(True, reason='platform')\ndef test():\n    pass\n",
        soft="import pytest\n\ndef test_a():\n    pass\n\ndef test_b():\n    pytest.exit('stop', returncode=1)\n",
        hard="import os\n\ndef test_a():\n    pass\n\ndef test_b():\n    os._exit(1)\n",
        crash="import os\n\ndef test():\n    os.abort()\n")}


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """The scenario repository (a root with a non-ASCII name) after a `--record-reads` run (its bytecode compiled first,
    `PYTHONPYCACHEPREFIX` set, its basetemp inside it), and the record."""
    root = tmp_path_factory.mktemp("recording-é")
    sync = tmp_path_factory.mktemp("prefix")
    repo(root, SCENARIO)
    subprocess.run([sys.executable, "-m", "compileall", "-q", "pkg"], cwd=root, check=True)
    for name, text in {"pre": "pre", "victim": "victim", "size": "ab"}.items():
        change(root, f"scratch/{name}.txt", text)
    found = record(root, {"PYTHONPYCACHEPREFIX": str(sync)}, check=False)
    return root, found


@pytest.fixture
def scenario(recording, tmp_path):
    """A copy of the recorded repository."""
    root = tmp_path / "copy"
    shutil.copytree(recording[0], root, symlinks=True)
    return root


UNCOVERED = ("appender", "crash", "hard", "modskip", "skipped", "soft", "unlinker", "victim")


def unit(name):
    return f"tests/test_{name}.py"


def picked(*names):
    """The selection of exactly these scenario test files, the uncovered ones and the always-run one."""
    return only(*(unit(name) for name in {*names, *UNCOVERED}))


def test_a_clean_copy_of_the_recorded_repository_selects_only_the_uncovered(scenario):
    assert selected(scenario) == picked()


def test_a_program_that_is_not_python_reading_a_file_before_it_execs_python_is_a_reader_of_it(scenario):
    change(scenario, "wrap/data.txt", "e")
    assert selected(scenario) == picked("wrapper")


def test_a_read_through_a_symlink_is_a_read_of_the_link_and_of_its_target(scenario):
    change(scenario, "link/real.txt", "edited")
    assert selected(scenario) == picked("symlink")
    change(scenario, "link/real.txt", "r")
    change(scenario, "link/ln.txt", Link("other.txt"))
    assert selected(scenario) == picked("symlink")


def test_a_directory_probed_becoming_a_file_and_a_file_listed_becoming_a_directory_select_their_readers(scenario):
    change(scenario, "shape/probed", "a file now")
    assert selected(scenario) == picked("probed_dir")
    (scenario / "shape/probed").unlink()
    change(scenario, "shape/probed/x", "x")
    (scenario / "shape/listed/x").unlink()
    change(scenario, "shape/listed/x/z", "z")
    assert selected(scenario) == picked("listed_dir")


def test_an_ignored_file_or_an_empty_directory_appearing_in_a_listed_directory_selects_its_lister(scenario):
    change(scenario, "shape/listed/scratch.tmp", "")
    assert selected(scenario) == picked("listed_dir")
    (scenario / "shape/listed/scratch.tmp").unlink()
    (scenario / "shape/listed/empty").mkdir()
    assert selected(scenario) == picked("listed_dir")


def test_a_directory_entry_stat_selects_its_reader_by_the_size_alone(scenario):
    change(scenario, "scan/a.txt", "bbb")
    assert selected(scenario) == picked()     # (a size probe does not see the content)
    change(scenario, "scan/a.txt", "aaaa")
    assert selected(scenario) == picked("scandir")


def test_bytecode_beside_its_source_is_a_read_of_it_whatever_the_recording_environment_set(scenario):
    change(scenario, "pkg/mod.py", "X = 2\n")
    assert selected(scenario) == picked("imports")


def test_making_a_probed_file_executable_selects_its_prober(scenario):
    (scenario / "mode/tool.sh").chmod(0o755)
    assert selected(scenario) == picked("mode")


def test_an_untracked_path_is_compared_with_the_disk_as_any_other(scenario):
    change(scenario, "scratch/cache.txt", "now")
    assert selected(scenario) == picked("ignored")
    change(scenario, "scratch/cache.txt", "x")
    (scenario / "scratch/cache.txt").chmod(0o755)
    assert selected(scenario) == picked("ignored")
    (scenario / "scratch/cache.txt").unlink()
    change(scenario, "scratch/pre.txt", "other")
    assert selected(scenario) == picked("untracked")
    change(scenario, "scratch/pre.txt", "pre")
    (scenario / "scratch/pre.txt").chmod(0o755)
    assert selected(scenario) == picked("untracked")


def test_an_untracked_file_probed_selects_its_prober_by_its_size_or_mode_not_its_content(scenario):
    change(scenario, "scratch/size.txt", "ba")
    assert selected(scenario) == picked()
    change(scenario, "scratch/size.txt", "abc")
    assert selected(scenario) == picked("sized")
    change(scenario, "scratch/size.txt", "ab")
    (scenario / "scratch/size.txt").chmod(0o755)
    assert selected(scenario) == picked("sized")


def test_a_path_that_did_not_exist_selects_the_test_file_that_looked_for_it_when_it_appears(scenario):
    change(scenario, "later/x.txt", "now")
    assert selected(scenario) == picked("absent")


@pytest.mark.parametrize("name", ["tests/foo_test.py", "tests/sub/test_x.py", "tests/data/test_new.py"])
def test_a_test_file_added_anywhere_pytest_collects_is_selected_with_every_file_that_listed_its_directory(
        scenario, name):
    change(scenario, name, PASS)
    assert selected(scenario) == ["tests"]    # (the import system lists tests/ in every test file's process)


def test_an_entry_added_where_every_process_lists_or_probes_selects_every_test_file(scenario):
    for name in ("tests/helper.py", "tests/conftest.py"):
        change(scenario, name, "x = 1\n")
        assert selected(scenario) == ["tests"], name
        (scenario / name).unlink()
    change(scenario, "conftest.py", scenario.joinpath("conftest.py").read_text() + "\n")
    assert selected(scenario) == ["tests"]
    change(scenario, "conftest.py", scenario.joinpath("conftest.py").read_text().rstrip("\n") + "\n")
    change(scenario, "common/session.txt", "t")
    assert selected(scenario) == ["tests"]


def test_editing_one_test_file_or_adding_a_file_nobody_lists_selects_no_other_test_file(scenario):
    change(scenario, "tests/test_plain.py", "def test():\n    assert True\n")
    assert selected(scenario) == picked("plain")
    change(scenario, "docs/extra.md", "e")
    change(scenario, "tests/test_plain.py", HERE + "def test():\n    pass\n")
    assert selected(scenario) == picked()
    change(scenario, "docs/notes.md", "edited")
    assert selected(scenario) == picked()


def test_a_tracked_read_below_a_basetemp_inside_the_repository_is_kept(scenario):
    change(scenario, "baseline/x.txt", "edited")
    assert selected(scenario) == picked("baseline")


def test_a_read_is_charged_to_the_test_file_whose_process_made_it_through_shared_code(scenario):
    change(scenario, "calls/x.txt", "y")
    assert selected(scenario) == picked("calls")
    change(scenario, "calls/x.txt", "x")
    change(scenario, "pkg/shared.py", SHARED + "\n")
    assert selected(scenario) == picked("calls", "uses")


@pytest.mark.parametrize("name, test, edited", [
    ("chdir/x.txt", "chdir", "xx"), ("fchdir/y.txt", "fchdir", "yy"), ("chdir/t.txt", "threads", "tt"),
    ("chdir2/u.txt", "threads", "uu")])
def test_a_relative_stat_after_a_chdir_or_fchdir_is_of_that_working_directory_in_every_thread(
        scenario, name, test, edited):
    change(scenario, name, edited)
    assert selected(scenario) == picked(test)


@pytest.mark.parametrize("name, test", [("child", "child"), ("forked", "forks"), ("killed", "killed"),
                                        ("iso", "isolated")])
def test_what_a_descendant_process_imports_or_reads_is_read_by_its_test_file(scenario, name, test):
    change(scenario, f"pkg/{name}.py", "X = 2\n")
    assert selected(scenario) == picked(test)


def test_a_reader_of_a_path_a_test_file_created_has_that_writer_s_reads_whichever_ran_first(scenario):
    change(scenario, "writes/a.txt", "b")
    assert selected(scenario) == picked("read", "write")


def test_an_untracked_file_a_test_file_read_that_another_removed_leaves_its_reader_uncovered(recording):
    changed = "reads scratch/victim.txt, which changed while the recording ran"
    assert recording[1]["uncovered"][unit("victim")] == changed
    assert recording[1]["uncovered"][unit("unlinker")] == changed


def test_a_test_file_that_did_not_finish_or_pass_or_collected_nothing_or_wrote_what_it_read_is_uncovered(recording):
    ended = "its process ended before every item finished (exit 1)"
    uncovered = recording[1]["uncovered"]
    assert uncovered == {
        unit("appender"): "reads writes/log.txt, which changed while the recording ran",
        unit("crash"): "its process ended with exit -6", unit("hard"): ended,
        unit("modskip"): uncovered[unit("modskip")], unit("soft"): ended,
        unit("skipped"): "an item was skipped, failed, xfailed or deselected",
        unit("unlinker"): "reads scratch/victim.txt, which changed while the recording ran",
        unit("victim"): "reads scratch/victim.txt, which changed while the recording ran"}
    assert uncovered[unit("modskip")].startswith("it collected no item (exit ")


def test_a_read_common_to_every_test_file_is_folded_into_the_session(recording):
    assert "c:common/session.txt" in recording[1]["session"]
    assert "c:common/session.txt" not in recording[1]["runs"][unit("plain")]


def test_a_recording_names_the_paths_of_a_root_whose_name_is_not_ascii(recording):
    assert not recording[0].name.isascii()
    assert "c:wrap/data.txt" in recording[1]["runs"][unit("wrapper")]


def test_no_sibling_test_file_is_in_a_test_file_s_accesses_but_by_listing_its_directory(recording):
    keys = recording[1]["runs"][unit("plain")] + recording[1]["session"]
    siblings = {key for key in keys if key[2:].startswith("tests/test_")}
    assert siblings == {"c:tests/test_plain.py", "p:tests/test_plain.py"}


def test_a_run_is_not_recorded_unless_it_ran_the_whole_suite(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s",
                    "tests/test_a.py": PASS, "tests/test_b.py": PASS})
    out = tmp_path / RECORD
    partial = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                              "-q", "tests/test_a.py"], cwd=tmp_path, capture_output=True, text=True)
    assert "needs the whole suite" in partial.stdout + partial.stderr and not out.exists()
    assert record(tmp_path)["runs"].keys() == {"tests/test_a.py", "tests/test_b.py"}


def test_a_record_may_be_written_outside_the_repository(tmp_path):
    root = repo(tmp_path / "repo", {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", **OTHER})
    found = record(root, target=tmp_path / "elsewhere.json")
    assert found["runs"].keys() == {"tests/test_other.py"} and not (root / RECORD).exists()


def test_a_run_without_strace_is_refused(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", **OTHER})
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                          str(tmp_path / RECORD), "-q", "tests"], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PATH": str(tmp_path)})
    assert "needs strace" in run.stdout + run.stderr and not (tmp_path / RECORD).exists()
