"""Change-based test selection: the test files a diff can affect, plus `tests/test_behaviour_dump.py`.

    python tools/affected.py [HEAD] [--seconds] [--pytest]

HEAD defaults to the working tree. Stdout is the selected test files, one per line, or the single line `tests` when
every test file is selected. Import it as `from tools import affected`: `selected(head)` returns that list.

The comparison point is the recording (`tests/file_reads.json`, `--record-reads` in `tests/read_stamp.py`), a snapshot:
the (mode, git blob) of every tracked file when it ran and, per test file, every access its process tree made, from the
kernel's view (`strace`): content read, directory listed, existence/type/mode/size probed. A test file is selected when
it is absent from the record or not covered by it, or when something it accessed differs now: a path it read changed, a
directory it listed gained, lost or retyped an entry, a path it probed appeared, vanished, changed type, mode or size
(an untracked path against the disk), or an ancestor of an accessed path was replaced (a symlink retargeted, a file
become a directory). A collectable test file (the head's pytest configuration) the record has no run of is selected.
The core's inputs changing counts as `tensor_engine/core.py` changing: the compiled library is untracked and built
from them, and a recorded read of it is a read of that file.
"""
import argparse
import configparser
import fnmatch
import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = "tests/test_behaviour_dump.py"
RECORD = "tests/file_reads.json"
CORE_LIBRARY = "tensor_engine/core.py"
# pytest's configuration files in its order of precedence, and the section holding it (None: pyproject's own table)
CONFIGURATIONS = (("pytest.ini", "pytest"), ("pyproject.toml", None), ("tox.ini", "pytest"),
                  ("setup.cfg", "tool:pytest"))
PYTHON_FILES = ("test_*.py", "*_test.py")
NORECURSEDIRS = (".*", "*.egg", "_darcs", "build", "CVS", "dist", "node_modules", "venv", "{arch}")


def git(root, *args, input=None):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, input=input).stdout


def names(output):
    return {name for name in output.decode().split("\0") if name}


def ancestors(path):
    """The directories above a path, nearest first (not the repository root)."""
    parts = path.split("/")
    return ["/".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


def kinds(blobs):
    """{path: "f" file, "l" link or "d" directory} of the tree whose files are ``blobs``."""
    found = {path: "l" if value.startswith("120000") else "f" for path, value in blobs.items()}
    return {**dict.fromkeys((parent for path in blobs for parent in ancestors(path)), "d"), **found}


def working_blobs(root):
    """{path: "mode blob"} of the working tree: tracked and untracked files, not the ignored."""
    blobs, regular = {}, {}
    for name in sorted(names(git(root, "ls-files", "-co", "--exclude-standard", "-z"))):
        try:
            status = (root / name).lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISLNK(status.st_mode):
            target = git(root, "hash-object", "--stdin", input=os.readlink(root / name).encode())
            blobs[name] = f"120000 {target.decode().strip()}"
        elif stat.S_ISREG(status.st_mode):
            regular[name] = "100755" if status.st_mode & 0o100 else "100644"
    if "\n" in "".join(regular):
        raise RuntimeError("tools/affected.py: a file name with a line break cannot be hashed")
    hashes = git(root, "hash-object", "--stdin-paths", input="".join(f"{name}\n" for name in regular).encode())
    return {**blobs, **{name: f"{mode} {blob}" for (name, mode), blob in zip(regular.items(), hashes.decode().split())}}


class Tree:
    """The files of a revision (`rev`) or of the working tree (None, untracked files included) with their modes and git
    blobs."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev
        if rev is None:
            self.blobs = working_blobs(root)
        else:
            lines = git(root, "ls-tree", "-r", "-z", rev).decode().split("\0")
            self.blobs = {line.split("\t", 1)[1]: f"{line.split()[0]} {line.split()[2]}" for line in lines if line}

    def read(self, name):
        """A file's contents, or None where it does not exist."""
        if name not in self.blobs:
            return None
        return (self.root / name).read_bytes() if self.rev is None else git(self.root, "cat-file", "blob",
                                                                            self.blobs[name].split()[1])


def load_record(tree, record):
    """The recording `record` (a file) or else the tree's `RECORD` holds, or None."""
    text = Path(record).read_bytes() if record else tree.read(RECORD)
    return None if text is None else json.loads(text)


def core_inputs(snapshot, tree):
    """The paths the core library is built from in the snapshot or in `tree` (a path ending in "/" is a directory
    prefix)."""
    from tools import build_core

    def old(path):
        if path not in snapshot:
            return None
        return tree.read(path) if snapshot[path] == tree.blobs.get(path) else git(tree.root, "cat-file", "blob",
                                                                                 snapshot[path].split()[1])
    return set().union(*(build_core.inputs(lambda path, read=read: (read(path) or b"").decode())
                         for read in (old, tree.read)))


def listed(option):
    return option.split() if isinstance(option, str) else list(option)


def pytest_options(tree):
    """The pytest configuration the tree holds: the first of its configuration files that has one."""
    for name, section in CONFIGURATIONS:
        if (text := tree.read(name)) is None:
            continue
        if section is None:
            options = tomllib.loads(text.decode()).get("tool", {}).get("pytest", {}).get("ini_options")
            if options is not None:
                return options
            continue
        parser = configparser.ConfigParser()
        parser.read_string(text.decode())
        if parser.has_section(section) or name == "pytest.ini":
            return dict(parser[section]) if parser.has_section(section) else {}
    return {}


def suite(paths, options):
    """The test files pytest collects among ``paths``: under `testpaths`, named by `python_files`, in no
    `norecursedirs` directory."""
    roots = [root.removeprefix("./").rstrip("/") or "." for root in listed(options.get("testpaths") or ".")]
    patterns = listed(options.get("python_files", PYTHON_FILES))
    skipped = listed(options.get("norecursedirs", NORECURSEDIRS))

    def collected(path):
        directories, _, name = path.rpartition("/")
        return (any(root == "." or path.startswith(root + "/") for root in roots)
                and any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
                and not any(fnmatch.fnmatch(part, pattern) for part in directories.split("/") for pattern in skipped))
    return {path for path in paths if collected(path)}


class Delta:
    """What differs between the snapshot and a tree: the paths whose (mode, blob) changed, those whose type (directory,
    file, link) did, and the directories one of whose entries' type did."""

    def __init__(self, tree, snapshot):
        self.tree, self.old, self.new = tree, snapshot, tree.blobs
        self.kinds_old, self.kinds_new = kinds(snapshot), kinds(tree.blobs)
        self.changed = {path for path in snapshot.keys() | self.new.keys() if snapshot.get(path) != self.new.get(path)}
        self.flipped = {path for path in self.kinds_old.keys() | self.kinds_new.keys()
                        if self.kinds_old.get(path) != self.kinds_new.get(path)}
        self.listings = {path.rpartition("/")[0] or "." for path in self.flipped}

    def blob_size(self, value):
        """The size of a git blob (None: unknown)."""
        done = subprocess.run(["git", "cat-file", "-s", value.split()[1]], cwd=self.tree.root, capture_output=True,
                              text=True)
        return int(done.stdout) if done.returncode == 0 else None

    def probed(self, path):
        """Whether a probe of a tracked path (its existence, type, mode, size) sees a difference."""
        if path in self.flipped:
            return True
        if path not in self.changed:
            return False
        old, new = self.old[path], self.new[path]
        grown = (self.tree.root / path).lstat().st_size if self.tree.rev is None else self.blob_size(new)
        sizes = self.blob_size(old), grown
        return old.split()[0] != new.split()[0] or sizes[0] != sizes[1] or None in sizes

    def now(self, path):
        """What an untracked path is now: "a" absent, "d" directory or "f" file."""
        if path in self.kinds_new:
            return "d" if self.kinds_new[path] == "d" else "f"
        disk = self.tree.root / path
        return "a" if not os.path.lexists(disk) else "d" if disk.is_dir() else "f"

    def touched(self, read):
        """Whether a recorded access ("c:path" content, "l:path" listing, "p:path" probe of a tracked path, "a:", "d:",
        "f:" or "e:path" probe of an untracked one that found it absent, a directory, a file or present) is affected."""
        kind, path = read[0], read[2:]
        if any(parent in self.changed or parent in self.flipped for parent in ancestors(path)):
            return True
        if kind == "c":
            return path in self.changed
        if kind == "l":
            return path in self.listings or path in self.flipped
        if kind == "p":
            return self.probed(path)
        return (self.now(path) == "a") if kind == "e" else self.now(path) != kind


def selected(head=None, root=ROOT, record=None):
    """The test files to run for `head` (None: the working tree), or ["tests"]; `record` names a record file to use in
    place of the head tree's. The record's snapshot is what `head` is compared with."""
    tree = Tree(root, head)
    recorded = load_record(tree, record)
    if recorded is None:
        return ["tests"]
    snapshot = {path: blob for path, blob in recorded["blobs"].items() if path != RECORD}
    tree.blobs = {path: blob for path, blob in tree.blobs.items() if path != RECORD}
    delta = Delta(tree, snapshot)
    inputs = core_inputs(snapshot, tree)
    if any(path in inputs or any(path.startswith(i) for i in inputs if i.endswith("/")) for path in delta.changed):
        delta.changed.add(CORE_LIBRARY)
    runs, uncovered = recorded["runs"], recorded["uncovered"]
    files = suite(tree.blobs, pytest_options(tree))
    shared = any(map(delta.touched, recorded["session"]))
    tests = {path for path in files if shared or path not in runs or path in uncovered
             or any(map(delta.touched, runs[path]))}
    return ["tests"] if files <= tests else sorted(tests | {ALWAYS})


def seconds(files):
    """The selected units' projected `-n 14` makespan and the full suite's, as `tests/test_file_times.py` computes
    it."""
    sys.path.insert(0, str(ROOT))
    from tests.schedule import (FILE_MEMORY, FILE_TIMES, MARGIN_GIB, REFERENCE_GIB, WORKERS, file_of, projected_run,
                                read)
    times, memory = read(FILE_TIMES), read(FILE_MEMORY)

    def run(keep):
        part = {"seconds": {unit: row for unit, row in times["seconds"].items() if keep(unit)}}
        units = {unit: row for unit, row in memory["units"].items() if unit in part["seconds"]}
        return projected_run(part, {**memory, "units": units}, WORKERS, REFERENCE_GIB - MARGIN_GIB)[0]

    chosen = set(files)
    whole = files == ["tests"]
    return run(lambda unit: whole or file_of(unit) in chosen), run(lambda unit: True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("head", nargs="?")
    parser.add_argument("--seconds", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    files = selected(args.head)
    print("\n".join(files))
    if args.seconds:
        part, full = seconds(files)
        print(f"projected -n 14: {part:.0f} s of {full:.0f} s")
    if args.pytest:
        print("python -m pytest -n 14 --dist loadfile --basetemp=<dir> " + " ".join(files))


if __name__ == "__main__":
    main()
