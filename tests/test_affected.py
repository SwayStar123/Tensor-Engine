"""`tools/affected.py`, the documented pre-merge selection: the test files whose recorded accesses (`--record-reads`:
what each test file's process tree did to files, from `strace`, with the fingerprint the disk gave each) the disk no
longer matches, plus `tests/test_behaviour_dump.py`; every test without a record. The selection rules run on
hand-written records; the recorder and the trace parser on traces and on small repositories whose test files ran under
`strace`, each scenario a test file of one."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from tests import build_sidecar, fingerprint, strace_reads
from tests.scope import Scope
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
WHOLE = ["."]      # (the test paths of a repository that configures none)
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


def one_core():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def record(root, env=None, args=(), target=None, check=True, serial=False):
    """Run the suite of ``root`` under `--record-reads`, the record at ``target`` (default ``RECORD``); ``serial``: one
    test file at a time, in the order of their names."""
    out = target or root / RECORD
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                          f"--basetemp={root / 'base'}", "-q", "tests", *args], cwd=root, capture_output=True,
                         text=True, env={**os.environ, **(env or {})}, preexec_fn=one_core if serial else None)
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


def test_the_default_suite_is_the_test_star_and_star_test_python_files_at_any_depth_but_in_hidden_directories(tmp_path):
    for name in ("tests/test_a.py", "tests/sub/b_test.py", "tests/helper.py", "tests/.hid/test_c.py", "test_root.py"):
        change(tmp_path, name, "")
    assert suite(tmp_path) == ["test_root.py", "tests/sub/b_test.py", "tests/test_a.py"]


def test_a_selection_of_every_test_file_is_the_configured_test_paths(tmp_path):
    config = '[tool.pytest.ini_options]\ntestpaths = ["checks", "extra"]\n'
    root = repo(tmp_path, {"pyproject.toml": config, "data/one.json": "{}", "checks/test_b.py": "",
                           "extra/test_c.py": ""},
                {"checks/test_b.py": ["c:data/one.json"], "extra/test_c.py": ["c:data/one.json"]})
    assert selected(root) == [ALWAYS]
    change(root, "data/one.json", "[]")
    assert selected(root) == ["checks", "extra"]


def test_a_suite_follows_a_linked_directory_once_on_any_way_down(tmp_path):
    for name, text in {"pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', "tests/test_a.py": "",
                       "other/test_x.py": "", "other/sub/test_y.py": ""}.items():
        change(tmp_path, name, text)
    change(tmp_path, "tests/linked", Link("../other"))
    change(tmp_path, "other/back", Link("../tests"))
    assert suite(tmp_path) == ["tests/linked/sub/test_y.py", "tests/linked/test_x.py", "tests/test_a.py"]


def test_a_content_fingerprint_does_not_see_the_mode_which_the_probe_every_read_makes_does(tmp_path):
    root = repo(tmp_path, {"data/x": "x", "tests/test_reader.py": "", **OTHER}, {"tests/test_reader.py": ["c:data/x"]})
    (root / "data/x").chmod(0o755)
    assert selected(root) == [ALWAYS]


def test_without_a_record_every_test_is_selected(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", **OTHER})
    assert selected(root) == WHOLE


def test_a_read_common_to_every_test_file_is_folded_in_for_each(tmp_path):
    root = repo(tmp_path, {"data/common.txt": "c", "tests/test_solo.py": "", **OTHER},
                {"tests/test_solo.py": ["c:data/solo.txt"]}, session=["c:data/common.txt"])
    change(root, "data/common.txt", "d")
    assert selected(root) == WHOLE


EXIT = "1  +++ exited with 0 +++"


def lines_of(tmp_path, *lines):
    path = tmp_path / "trace"
    path.write_text("\n".join(lines) + "\n")
    return path


def accessed(tmp_path, *lines):
    """The (kind, path) of the accesses of a trace of ``lines`` (the first process started in /r, and ends)."""
    done = lines if EXIT in lines else [*lines, EXIT]
    return {(access.kind, access.path) for access in strace_reads.accesses(lines_of(tmp_path, *done), "/r")}


def test_the_accesses_of_a_trace_are_what_each_system_call_did(tmp_path):
    assert accessed(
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
        "1  exit_group(0) = ?") == {
        ("content", "/missing/python"), ("probe", "/missing/python"), ("content", "/r/a.txt"), ("probe", "/r/a.txt"),
        ("write", "/r/w.txt"), ("probe", "/r/w.txt"), ("write", "/r/log"), ("probe", "/r/log"), ("probe", "/r/gone"),
        ("probe", "/r/dir"), ("listing", "/r/dir"), ("probe", "/r/dir/e"), ("probe", "/r"),
        ("content", "/r/odd\nnameé"), ("probe", "/r/odd\nnameé"), ("content", "/r/ln"), ("probe", "/r/sub"),
        ("probe", "/r/sub/rel"), ("probe", "/r/sub/old"), ("write", "/r/sub/old"), ("write", "/r/sub/new"),
        ("probe", "/r/sub/rm"), ("content", "/missing/cat"), ("probe", "/missing/cat"), ("content", "/r/sub/f"),
        ("probe", "/r/sub/f"), ("probe", "/x"), ("probe", "/x/y"), ("probe", "/r/sub/z")}


def test_an_access_carries_the_path_the_kernel_returned_and_whether_a_probe_can_have_found_it(tmp_path):
    found = strace_reads.accesses(lines_of(
        tmp_path,
        '1  openat(AT_FDCWD</r>, "ln/x", O_RDONLY) = 3</r/real/x>',
        '1  stat("gone", 0x1) = -1 ENOENT (No such file or directory)',
        '1  stat("gone/x", 0x1) = -1 ENOTDIR (Not a directory)',
        '1  stat("deny", 0x1) = -1 EACCES (Permission denied)',
        "1  +++ exited with 0 +++"), "/r")
    assert found == {
        strace_reads.Access("probe", "/r/ln/x", "/r/real/x", True),
        strace_reads.Access("content", "/r/ln/x", "/r/real/x"),
        strace_reads.Access("probe", "/r/gone", None, False), strace_reads.Access("probe", "/r/gone/x", None, False),
        strace_reads.Access("probe", "/r/deny", None, True)}


def test_an_exec_reads_the_interpreters_the_kernel_opened_for_its_script_and_probes_each_for_its_mode(tmp_path):
    (tmp_path / "wrapper").write_text(f"#!{tmp_path}/inner\n")
    (tmp_path / "inner").write_text("#!/bin/sh\n")
    assert accessed(tmp_path, f'1  execve("{tmp_path}/wrapper", ["wrapper"], 0x1 /* 1 var */) = 0') >= {
        (kind, f"{tmp_path}/{name}") for name in ("wrapper", "inner") for kind in ("content", "probe")} | {
        ("content", "/bin/sh"), ("probe", "/bin/sh")}


def test_a_thread_shares_its_process_s_working_directory_and_a_fork_has_a_copy(tmp_path):
    assert accessed(
        tmp_path,
        "1  clone3({flags=CLONE_VM|CLONE_FS|CLONE_SIGHAND|CLONE_THREAD, exit_signal=0} => {parent_tid=[2]}, 88) = 2",
        '2  chdir("/t") = 0',
        '1  stat("a", 0x1) = 0',
        "1  clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x1) = 3",
        '3  chdir("/f") = 0',
        '1  stat("b", 0x1) = 0',
        '3  stat("c", 0x1) = 0',
        "3  +++ exited with 0 +++",
        "2  +++ exited with 0 +++") == {
        ("probe", "/t"), ("probe", "/t/a"), ("probe", "/f"), ("probe", "/t/b"), ("probe", "/f/c")}


def test_a_chdir_is_to_the_directory_the_path_resolves_to_and_a_fchdir_to_the_one_the_descriptor_holds(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "ln").symlink_to("real")
    assert accessed(
        tmp_path,
        f'1  chdir("{tmp_path}/ln") = 0',
        '1  stat("up/../x", 0x1) = 0',
        '1  fchdir(4</d>) = 0',
        '1  stat("y", 0x1) = 0') >= {("probe", f"{tmp_path}/real/up/../x"), ("probe", "/d/y")}


def test_a_pid_reused_after_an_exit_is_a_new_process_that_starts_where_its_creator_was(tmp_path):
    assert accessed(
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
        "2  +++ exited with 0 +++") == {
        ("probe", "/x"), ("probe", "/r/rel"), ("probe", "/r/here"), ("probe", "/r/there")}


OPEN_DIR = ['1  openat(AT_FDCWD</r>, "d", O_RDONLY|O_DIRECTORY) = 3</r/d>']


@pytest.mark.parametrize("path, resolved", [
    ("/proc/self/fd/3/f.txt", "/r/d/f.txt"), ("/proc/thread-self/fd/3/f.txt", "/r/d/f.txt"),
    ("/proc/1/fd/3/f.txt", "/r/d/f.txt"), ("/dev/fd/3/f.txt", "/r/d/f.txt"), ("/proc/self/fd/3", "/r/d"),
    ("/proc/self/cwd/f.txt", "/r/f.txt"), ("/proc/self/root/etc/x", "/etc/x"), ("/proc/self/maps", "/proc/self/maps")])
def test_a_path_through_a_process_s_descriptors_or_directories_is_the_path_the_kernel_follows_to(
        tmp_path, path, resolved):
    assert accessed(tmp_path, *OPEN_DIR, f'1  stat("{path}", 0x1) = 0') >= {("probe", resolved)}


def test_a_path_through_a_descriptor_other_than_a_file_and_a_read_of_the_link_itself_reach_no_file(tmp_path):
    found = accessed(tmp_path, '1  execve("/bin/true", ["true"], 0x1 /* 1 var */) = 0',
                     '1  openat(AT_FDCWD</r>, "p", O_RDONLY) = 3<pipe:[7]>',
                     '1  stat("/proc/self/fd/3/x", 0x1) = -1 ENOTDIR (Not a directory)',
                     '1  readlink("/proc/self/exe", "x", 9) = 1')
    assert {path for _, path in found} == {"/bin/true", "/r/p"}


def test_what_a_descriptor_held_is_known_only_until_it_is_closed_or_the_process_executes_or_a_dup_reuses_it(tmp_path):
    for lines, number in [(["1  close(3</r/d>) = 0"], 3),
                          (['1  execve("/bin/true", ["true"], 0x1 /* 1 var */) = 0'], 3),
                          (["1  dup2(3</r/d>, 9) = 9</r/d>", "1  close(9</r/d>) = 0"], 9),
                          (["1  close_range(3, 5, 0) = 0"], 3)]:
        with pytest.raises(ValueError, match="no such descriptor"):
            accessed(tmp_path, *OPEN_DIR, *lines, f'1  stat("/proc/self/fd/{number}/f", 0x1) = 0')
    assert ("probe", "/r/d/f") in accessed(tmp_path, *OPEN_DIR, "1  dup2(3</r/d>, 9) = 9</r/d>",
                                          '1  stat("/proc/self/fd/9/f", 0x1) = 0')


def test_a_forked_process_has_a_copy_of_its_parent_s_descriptors_and_a_thread_the_same_table(tmp_path):
    assert accessed(
        tmp_path, *OPEN_DIR,
        "1  clone(child_stack=NULL, flags=SIGCHLD) = 2",
        "1  clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, exit_signal=0}, 88) = 3",
        '2  stat("/proc/self/fd/3/f", 0x1) = 0',
        '3  openat(AT_FDCWD</r>, "e", O_RDONLY|O_DIRECTORY) = 4</r/e>',
        '1  stat("/proc/self/fd/4/g", 0x1) = 0',
        "2  +++ exited with 0 +++",
        "3  +++ exited with 0 +++") >= {("probe", "/r/d/f"), ("probe", "/r/e/g")}


def test_a_write_through_a_descriptor_is_a_write_of_the_file_it_holds_and_one_to_a_pipe_is_none(tmp_path):
    assert accessed(
        tmp_path, *OPEN_DIR,
        "1  fchmod(3</r/d>, 0755) = 0", "1  fallocate(3</r/d>, 0, 0, 8) = 0", "1  ftruncate(4<pipe:[1]>, 0) = 0",
        "1  utimensat(3</r/d>, NULL, NULL, 0) = 0", "1  fchown(3</r/d>, 0, 0) = -1 EPERM (Operation not permitted)"
    ) == {("probe", "/r/d"), ("write", "/r/d")}


@pytest.mark.parametrize("lines, why", [
    (["1  ???", EXIT], "cannot read the call"),
    (["strange output", EXIT], "cannot read the line"),
    (["1  getdents64(5, 0x1 /* 2 entries */, 32768) = 48", EXIT], "holds no path"),
    (['1  newfstatat(5, "e", {st_mode=S_IFREG|0644}, 0) = 0', EXIT], "holds no path"),
    (['1  newfstatat(5</r/gone>(deleted), "e", {st_mode=S_IFREG|0644}, 0) = 0', EXIT], "holds a deleted file"),
    (['1  frobnicateat(AT_FDCWD</r>, "e") = 0', EXIT], "not resolved against its directory descriptor"),
    (["1  io_uring_setup(8, {...}) = 3", EXIT], "io_uring_setup"),
    (["1  open_by_handle_at(3</r>, {...}, O_RDONLY) = 4", EXIT], "open_by_handle_at"),
    (['1  name_to_handle_at(AT_FDCWD</r>, "x", {...}, 0x1, 0) = 0', EXIT], "name_to_handle_at"),
    (['1  fanotify_mark(3, FAN_MARK_ADD, FAN_ACCESS, AT_FDCWD</r>, "x") = 0', EXIT], "fanotify_mark"),
    (['1  open_tree(AT_FDCWD</r>, "x", 0) = 4', EXIT], "open_tree"),
    (['1  move_mount(3, "", AT_FDCWD</r>, "x", 0) = 0', EXIT], "move_mount"),
    (['1  mount("a", "b", "tmpfs", 0, NULL) = 0', EXIT], "mount"),
    (['1  umount2("b", 0) = 0', EXIT], "umount2"),
    (['1  pivot_root("a", "b") = 0', EXIT], "pivot_root"),
    (["1  setns(3, CLONE_NEWNS) = 0", EXIT], "setns"),
    (["1  unshare(CLONE_NEWNS) = 0", EXIT], "changes more than"),
    (["1  clone3({flags=CLONE_NEWNS|SIGCHLD}, 88) = 2", EXIT], "new namespace"),
    (['1  chroot("/x") = 0', EXIT], "chroot"),
    (["1  stat(\"/proc/self/fd/8/x\", 0x1) = 0", EXIT], "no such descriptor"),
    (["1  stat(\"/proc/77/cwd/x\", 0x1) = 0", EXIT], "no process 77"),
    (['1  stat("x", 0x1) = 0', '9  stat("y", 0x1) = 0', EXIT], "appears with 0 spawns in progress"),
    (["1  vfork( <unfinished ...>", '2  chdir("/x") = 0', "1  <... vfork resumed>) = 2", "1  vfork( <unfinished ...>",
      "2  vfork( <unfinished ...>", '3  stat("y", 0x1) = 0', EXIT], "appears with 2 spawns in progress"),
    (["1  vfork( <unfinished ...>", "1  <... vfork resumed>) = 1", EXIT], "which is still running"),
    (['1  execve("/bin/true", ["true"], 0x1 /* 1 var */ <pid changed to 7 ...>', EXIT], "other than its process's"),
    (["1  <... stat resumed>0x1) = 0", EXIT], "resumed a call it had not started"),
    (['1  stat("x", 0x1) = 0'], "ends before its first process did")])
def test_a_trace_the_parser_cannot_account_for_is_refused(tmp_path, lines, why):
    with pytest.raises(ValueError, match=why):
        strace_reads.accesses(lines_of(tmp_path, *lines), "/r")


def test_a_call_that_failed_reaches_nothing_so_an_unmodelled_one_that_failed_is_not_refused(tmp_path):
    assert accessed(tmp_path, "1  io_uring_setup(8, {...}) = -1 ENOSYS (Function not implemented)",
                    '1  mount("a", "b", "tmpfs", 0, NULL) = -1 EPERM (Operation not permitted)') == set()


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
    "later/.keep": "", "dotdot/real/f.txt": "f", "dotdot/real/inner/.keep": "", "dotdot/ln": Link("real/inner"),
    "procfd/f.txt": "p", "bin/.keep": "", "outside/.keep": "",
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
        dotdot="def test():\n    assert (ROOT / 'dotdot' / 'ln' / '..' / 'f.txt').read_text() == 'f'\n",
        procfd="import os\n\ndef test():\n    fd = os.open(ROOT / 'procfd', os.O_RDONLY | os.O_DIRECTORY)\n"
               "    try:\n        assert open(f'/proc/self/fd/{fd}/f.txt').read() == 'p'\n    finally:\n"
               "        os.close(fd)\n",
        shebang="import subprocess\n\ndef test():\n    subprocess.run([ROOT / 'bin' / 'run.sh'], check=True)\n",
        extern="def test():\n    assert (ROOT / 'ext' / 'f.txt').read_text() == 'o'\n",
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
    shutil.copy("/bin/true", root / "bin/interp")
    change(root, "bin/run.sh", f"#!{root}/bin/interp\n")
    (root / "bin/run.sh").chmod(0o755)
    outside = tmp_path_factory.mktemp("outside")
    change(outside, "f.txt", "o")
    (root / "ext").symlink_to(outside)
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


def test_a_read_through_a_symlink_is_a_read_of_the_link_and_of_its_target(recording, scenario):
    assert {"c:link/ln.txt", "c:link/real.txt"} <= set(recording[1]["runs"][unit("symlink")])
    change(scenario, "link/real.txt", "edited")
    assert selected(scenario) == picked("symlink")
    change(scenario, "link/real.txt", "r")
    change(scenario, "link/ln.txt", Link("other.txt"))
    assert selected(scenario) == picked("symlink")


def test_a_path_with_dot_dot_after_a_symlink_is_the_parent_of_what_the_link_leads_to(scenario):
    change(scenario, "dotdot/real/f.txt", "g")
    assert selected(scenario) == picked("dotdot")
    change(scenario, "dotdot/real/f.txt", "f")
    change(scenario, "dotdot/ln", Link("."))
    assert selected(scenario) == picked("dotdot")


def test_a_path_through_a_descriptor_in_proc_is_the_file_the_descriptor_holds_it_in(scenario):
    change(scenario, "procfd/f.txt", "q")
    assert selected(scenario) == picked("procfd")


def test_a_script_executed_by_the_kernel_reads_its_interpreter_and_needs_its_mode(scenario):
    change(scenario, "bin/interp", "other")
    assert selected(scenario) == picked("shebang")
    shutil.copy("/bin/true", scenario / "bin/interp")
    (scenario / "bin/run.sh").chmod(0o644)
    assert selected(scenario) == picked("shebang")


def test_a_read_through_a_link_that_leaves_the_repository_is_charged_as_written_and_compared_through_the_link(
        recording, scenario):
    assert "c:ext/f.txt" in recording[1]["runs"][unit("extern")]
    outside = scenario / "ext" / "f.txt"
    outside.write_text("changed")
    assert selected(scenario) == picked("extern")
    outside.write_text("o")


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
    assert selected(scenario) == WHOLE    # (the import system lists tests/ in every test file's process)


def test_an_entry_added_where_every_process_lists_or_probes_selects_every_test_file(scenario):
    for name in ("tests/helper.py", "tests/conftest.py"):
        change(scenario, name, "x = 1\n")
        assert selected(scenario) == WHOLE, name
        (scenario / name).unlink()
    change(scenario, "conftest.py", scenario.joinpath("conftest.py").read_text() + "\n")
    assert selected(scenario) == WHOLE
    change(scenario, "conftest.py", scenario.joinpath("conftest.py").read_text().rstrip("\n") + "\n")
    change(scenario, "common/session.txt", "t")
    assert selected(scenario) == WHOLE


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


CREATED = {
    "conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", "out/.keep": "",
    **files_of(
        a_make="def test():\n    path = ROOT / 'out' / 'made.txt'\n    path.write_text('m')\n"
               "    assert path.read_text() == 'm'\n",
        b_seen="def test():\n    assert (ROOT / 'out' / 'made.txt').read_text() == 'm'\n",
        c_unseen="def test():\n    assert not (ROOT / 'out' / 'other.txt').exists()\n",
        d_late="def test():\n    (ROOT / 'out' / 'other.txt').write_text('o')\n",
        e_plain="def test():\n    pass\n")}


def test_a_created_path_is_kept_at_its_start_state_for_its_creator_and_for_a_reader_that_saw_it_absent(tmp_path):
    root = repo(tmp_path, CREATED)
    found = record(root, serial=True)
    assert found["uncovered"] == {unit("b_seen"): "reads out/made.txt, which tests/test_a_make.py created while the "
                                                  "recording ran"}
    assert {key: found["fingerprints"][key] for key in ("c:out/made.txt", "p:out/other.txt")} == {
        "c:out/made.txt": fingerprint.absent("c"), "p:out/other.txt": fingerprint.absent("p")}
    assert selected(root) == only(*map(unit, ("a_make", "b_seen", "c_unseen", "d_late")))      # (what the run left)
    (root / "out/made.txt").unlink()
    (root / "out/other.txt").unlink()
    assert selected(root) == only(unit("b_seen"))
    change(root, "out/made.txt", "m")
    assert selected(root) == only(unit("a_make"), unit("b_seen"))
    (root / "out/made.txt").unlink()
    change(root, "out/other.txt", "o")
    assert selected(root) == only(unit("b_seen"), unit("c_unseen"), unit("d_late"))


GIT = ["-c", "user.name=t", "-c", "user.email=t@t"]


def worktree(tmp_path, files):
    """A git worktree (its git directory outside it) of a repository of ``files``, with an untracked `new.txt`."""
    main = repo(tmp_path / "main", files)
    for command in (["init", "-q", "-b", "main"], ["add", "-A"], [*GIT, "commit", "-q", "-m", "x"],
                    ["worktree", "add", "-q", str(tmp_path / "wt")]):
        subprocess.run(["git", *command], cwd=main, check=True, capture_output=True)
    change(tmp_path / "wt", "new.txt", "n")
    return tmp_path / "wt"


GIT_TESTS = {
    "conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s",
    **files_of(
        a_untracked="import subprocess\n\ndef test():\n    done = subprocess.run(\n"
                    "        ['git', 'ls-files', '--error-unmatch', 'new.txt'], cwd=ROOT, capture_output=True)\n"
                    "    assert done.returncode != 0\n",
        b_adds="import subprocess\n\ndef test():\n    (ROOT / 'other.txt').write_text('o')\n"
               "    subprocess.run(['git', 'add', 'other.txt'], cwd=ROOT, check=True)\n",
        c_plain="def test():\n    pass\n")}


def test_the_git_directories_of_a_worktree_are_tracked_so_adding_a_file_selects_a_test_of_its_being_untracked(tmp_path):
    root = worktree(tmp_path, {**GIT_TESTS, "tests/test_b_adds.py": PASS})
    found = record(root, serial=True)
    assert "c:@git/index" in found["runs"][unit("a_untracked")] + found["session"]
    assert selected(root) == [ALWAYS]
    subprocess.run(["git", "add", "new.txt"], cwd=root, check=True, capture_output=True)
    assert selected(root) == only(unit("a_untracked"))


def test_a_git_operation_while_the_run_goes_makes_the_readers_of_the_repository_state_uncovered(tmp_path):
    root = worktree(tmp_path, GIT_TESTS)
    found = record(root, serial=True)
    assert found["uncovered"][unit("a_untracked")] == "reads @git/index, which changed while the recording ran"


def test_a_suite_with_a_linked_directory_is_recorded_whole_and_a_collection_that_differs_from_it_is_refused(tmp_path):
    root = repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s",
                           "pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
                           "other/test_x.py": PASS, "tests/test_a.py": PASS})
    change(root, "tests/linked", Link("../other"))
    assert record(root)["runs"].keys() == {"tests/linked/test_x.py", "tests/test_a.py"}
    plain = (root / "conftest.py").read_text()
    for name, text, args, why in [("conftest.py", plain + "collect_ignore = ['tests/test_a.py']\n", (),
                                   "needs the whole suite"),
                                  ("helper.py", PASS, ("helper.py",), "which the suite does not have")]:
        change(root, "conftest.py", plain)
        change(root, name, text)
        done = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                               str(tmp_path / "again.json"), "-q", "tests", *args], cwd=root, capture_output=True,
                              text=True)
        assert why in done.stdout + done.stderr and not (tmp_path / "again.json").exists()


def test_a_test_module_s_top_level_runs_only_in_its_own_traced_process(tmp_path):
    root = repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", "out/.keep": "",
                           "tests/test_a.py": HERE + "(ROOT / 'out' / 'made.txt').write_text('m')\n" + PASS})
    found = record(root)
    assert "p:out/made.txt" in found["runs"]["tests/test_a.py"] + found["session"]
    assert found["fingerprints"]["p:out/made.txt"] == fingerprint.absent("p")


def built(root, product="lib"):
    """A repository with a build (`src/in.txt` to `out/lib.txt`, its sidecar) and a test file reading the product, with
    a record of it."""
    repo(root, {"src/in.txt": "i", "out/lib.txt": product, "tests/test_reader.py": "", **OTHER})
    scope = Scope(str(root))
    build_sidecar.write(scope, str(root / "out" / build_sidecar.NAME),
                        {"c:src/in.txt": scope.fingerprint("c:src/in.txt")}, ["out/lib.txt"])
    keys = ["c:out/lib.txt", "p:out/lib.txt"]
    repo(root, {}, {"tests/test_reader.py": keys})
    found = json.loads((root / RECORD).read_text())
    extra = build_sidecar.recorded(scope, [f"out/{build_sidecar.NAME}"], {"out/lib.txt"})
    (root / RECORD).write_text(json.dumps({**found, **extra}))
    return root


def rebuilt(root, product, inputs="i"):
    """``root``'s build run again: its product and sidecar as that build left them."""
    scope = Scope(str(root))
    change(root, "src/in.txt", inputs)
    change(root, "out/lib.txt", product)
    build_sidecar.write(scope, str(root / "out" / build_sidecar.NAME),
                        {"c:src/in.txt": scope.fingerprint("c:src/in.txt")}, ["out/lib.txt"])


def test_a_product_rebuilt_from_the_same_inputs_is_the_recorded_one_though_its_bytes_differ(tmp_path):
    root = built(tmp_path / "recorded")
    assert selected(root) == [ALWAYS]
    other = tmp_path / "other"
    shutil.copytree(root, other, symlinks=True)
    rebuilt(other, "another build of it, bytes and size apart")
    assert selected(other) == [ALWAYS]


@pytest.mark.parametrize("edit", [
    lambda root: rebuilt(root, "lib again", inputs="changed"),      # (rebuilt from another input)
    lambda root: change(root, "src/in.txt", "changed"),             # (an input changed, nothing rebuilt)
    lambda root: change(root, "out/lib.txt", "tampered"),           # (the product changed, the sidecar did not)
    lambda root: (root / "out" / build_sidecar.NAME).unlink()],     # (no sidecar: nothing says what built it)
    ids=["rebuilt from other inputs", "input edited", "product edited", "no sidecar"])
def test_a_product_is_the_recorded_one_only_while_its_sidecar_vouches_for_it(tmp_path, edit):
    root = built(tmp_path / "recorded")
    other = tmp_path / "other"
    shutil.copytree(root, other, symlinks=True)
    rebuilt(other, "a second build")
    edit(other)
    assert selected(other) == only("tests/test_reader.py")


BUILD = ("import pathlib\n\nroot = pathlib.Path(__file__).parent\n(root / 'out').mkdir(exist_ok=True)\n"
         "(root / 'tmp.txt').write_text('t')\n(root / 'tmp.txt').unlink()\n"
         "(root / 'out' / 'lib.txt').write_text((root / 'src' / 'in.txt').read_text() + str(root))\n")


def run_build(root):
    subprocess.run([sys.executable, str(ROOT / "tools" / "record_build.py"), "--root", str(root), "--sidecar",
                    f"out/{build_sidecar.NAME}", "--", sys.executable, "build.py"], check=True, capture_output=True)


def test_a_build_run_through_the_wrapper_leaves_a_sidecar_of_what_it_read_and_what_it_made(tmp_path):
    root = repo(tmp_path, {"build.py": BUILD, "src/in.txt": "i"})
    run_build(root)
    sidecar = json.loads((root / "out" / build_sidecar.NAME).read_text())
    assert {"c:build.py", "c:src/in.txt", "p:src/in.txt"} <= sidecar["inputs"].keys()
    assert not [key for key in sidecar["inputs"] if "tmp.txt" in key or "out" in key]
    assert sidecar["products"] == {"out/lib.txt": build_sidecar.hashed(str(root / "out" / "lib.txt"))}


def test_a_product_the_wrapper_built_in_another_checkout_selects_no_reader_until_an_input_changes(tmp_path):
    files = {"conftest.py": CONFTEST.format(root=str(ROOT)), "common/session.txt": "s", "build.py": BUILD,
             "src/in.txt": "i", **files_of(reader="def test():\n    assert (ROOT / 'out' / 'lib.txt').read_text()\n"),
             **OTHER}
    root = repo(tmp_path / "recorded", files)
    run_build(root)
    found = record(root)
    assert found["products"] == {"out/lib.txt": f"out/{build_sidecar.NAME}"} and unit("reader") in found["runs"]
    other = tmp_path / "other"
    shutil.copytree(root, other, ignore=shutil.ignore_patterns("out"), symlinks=True)
    run_build(other)
    assert (other / "out" / "lib.txt").read_text() != (root / "out" / "lib.txt").read_text()
    assert selected(other) == [ALWAYS]
    change(other, "src/in.txt", "j")
    run_build(other)
    assert selected(other) == only(unit("reader"))
