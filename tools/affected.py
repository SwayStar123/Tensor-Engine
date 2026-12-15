"""Change-based test selection: the test files a diff can affect, plus `tests/test_behaviour_dump.py`.

    python tools/affected.py [BASE [HEAD]] [--seconds] [--pytest]

HEAD defaults to the working tree. Stdout is the selected test files, one per line, or the single line `tests` when
every test file is selected. Import it as `from tools import affected`: `selected(base, head)` returns that list.

The comparison point is the recording (`tests/file_reads.json`, `--record-reads` in `tests/read_stamp.py`), a snapshot:
the git blob of every tracked file when it ran and, per test file, what its process read. A test file is selected when it
is absent from the record or not covered by it, or when a path it read changed, a directory it listed gained or lost
an entry, a path it probed or a module name it looked for appeared or vanished (in a `sys.path` directory), or it read
the whole repository or a tree that changed. Everything is selected without a record, when a
top-level entry was added or removed, and when a file pytest or setuptools read before the recording hook installed or a
`conftest.py` changed. The core's inputs changing counts as `tensor_engine/core.py` changing.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = "tests/test_behaviour_dump.py"
RECORD = "tests/file_reads.json"
TEST_FILE = re.compile(r"tests/test_[^/]*\.py")
# read before any hook installs
READ_BEFORE_RECORDING = ("pyproject.toml", "setup.py", "pytest.ini", "setup.cfg", "tox.ini")
CONFTEST = "conftest.py"        # one anywhere (added, say) changes what pytest collects
CORE_LIBRARY = "tensor_engine/core.py"


def git(root, *args, input=None):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, input=input).stdout


def names(output):
    return {name for name in output.decode().split("\0") if name}


def ancestors(path):
    """The directories above a path, nearest first (not the repository root)."""
    parts = path.split("/")
    return ["/".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


class Tree:
    """The files of a revision (`rev`) or of the working tree (None, untracked files included) with their git blobs."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev
        if rev is None:
            listed = sorted(name for name in names(git(root, "ls-files", "-co", "--exclude-standard", "-z"))
                            if (root / name).is_file())
            hashes = git(root, "hash-object", "--stdin-paths", input="".join(f"{name}\n" for name in listed).encode())
            self.blobs = dict(zip(listed, hashes.decode().split()))
            if len(self.blobs) != len(listed):
                raise RuntimeError("tools/affected.py: a file name with a line break cannot be hashed")
        else:
            lines = git(root, "ls-tree", "-r", "-z", rev).decode().split("\0")
            self.blobs = {line.split("\t", 1)[1]: line.split()[2] for line in lines if line}

    def read(self, name):
        """A file's contents, or None where it does not exist."""
        if name not in self.blobs:
            return None
        return (self.root / name).read_bytes() if self.rev is None else git(self.root, "cat-file", "blob",
                                                                            self.blobs[name])


def load_record(tree, record):
    """The recording `record` (a file) or else the tree's `RECORD` holds, or None."""
    text = Path(record).read_bytes() if record else tree.read(RECORD)
    return None if text is None else json.loads(text)


def core_inputs(snapshot, tree):
    """The paths the core library is built from in the snapshot (blob hashes) or in `tree` (a path ending in "/" is a
    directory prefix)."""
    from tools import build_core

    def old(path):
        if path not in snapshot:
            return None
        return tree.read(path) if snapshot[path] == tree.blobs.get(path) else git(tree.root, "cat-file", "blob",
                                                                                 snapshot[path])
    return set().union(*(build_core.inputs(lambda path, read=read: (read(path) or b"").decode())
                         for read in (old, tree.read)))


def entries(paths):
    """The files and directories of a tree whose files are `paths`."""
    return {*paths, *(parent for path in paths for parent in ancestors(path))}


def touched(read, changed, moved, listings, shadows):
    """Whether a recorded read ("dir/": listed, "path?": its existence, "import:name": a module looked for, "dir/**": a
    tree, "**": the repository) is affected by the changed paths; `moved` are the files and directories that appeared
    or vanished, `listings` the directories that gained or lost an entry, `shadows` the module names such an entry in
    a `sys.path` directory could provide."""
    if read == "**":
        return bool(changed)
    if read.startswith("import:"):
        return read[7:] in shadows
    if read.endswith("?"):
        return read[:-1] in moved
    if read.endswith("/**"):
        return any(path.startswith(read[:-2]) for path in changed)
    if read.endswith("/"):
        return read[:-1] in listings
    return read in changed


def selected(base, head=None, root=ROOT, record=None):
    """The test files to run for `head` (None: the working tree), or ["tests"]; `record` names a record file to use in
    place of the head tree's. The record's snapshot is what `head` is compared with: `base` does not matter."""
    tree = Tree(root, head)
    recorded = load_record(tree, record)
    if recorded is None:
        return ["tests"]
    snapshot = {path: blob for path, blob in recorded["blobs"].items() if path != RECORD}
    now = {path: blob for path, blob in tree.blobs.items() if path != RECORD}
    changed = {path for path in snapshot.keys() | now.keys() if snapshot.get(path) != now.get(path)}
    tops = {path.split("/")[0] for path in snapshot} ^ {path.split("/")[0] for path in now}
    if tops or changed & set(READ_BEFORE_RECORDING) or any(path.rsplit("/", 1)[-1] == CONFTEST for path in changed):
        return ["tests"]
    inputs = core_inputs(snapshot, tree)
    if any(path in inputs or any(path.startswith(i) for i in inputs if i.endswith("/")) for path in changed):
        changed.add(CORE_LIBRARY)
    moved = entries(snapshot) ^ entries(now)
    listings = {path.rpartition("/")[0] or "." for path in moved}
    shadows = {path.rpartition("/")[2].split(".")[0] for path in moved
               if (path.rpartition("/")[0] or ".") in recorded["roots"]}
    session, runs, uncovered = recorded["session"], recorded["runs"], recorded["uncovered"]
    suite = {path for path in now if TEST_FILE.fullmatch(path)}
    tests = {path for path in suite if path not in runs or path in uncovered
             or any(touched(read, changed, moved, listings, shadows) for read in (*session, *runs[path]))}
    return ["tests"] if suite <= tests else sorted(tests | {ALWAYS})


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
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    parser.add_argument("--seconds", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    files = selected(args.base, args.head)
    print("\n".join(files))
    if args.seconds:
        part, full = seconds(files)
        print(f"projected -n 14: {part:.0f} s of {full:.0f} s")
    if args.pytest:
        print("python -m pytest -n 14 --dist loadfile --basetemp=<dir> " + " ".join(files))


if __name__ == "__main__":
    main()
