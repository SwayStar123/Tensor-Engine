"""Change-based test selection: the test files the disk can have changed for, plus `tests/test_behaviour_dump.py`.

    python tools/affected.py [--seconds] [--pytest]

Stdout is the selected test files, one per line, or the single line `tests` when every test file is selected. Import it
as `from tools import affected`: `selected()` returns that list.

The comparison point is the recording (`tests/file_reads.json`, `--record-reads` in `tests/record_reads.py`): per test
file, the keys of everything its process tree accessed, from the kernel's view (`strace`), each with the fingerprint of
what that access revealed (`tests/fingerprint.py`: content, probe, listing, ancestor), taken from the disk. A test file
is selected when it is collectable now (pytest's configuration: its locator, `testpaths`, `python_files`,
`norecursedirs`; ignored files included) and the record has no run of it, does not cover it, or a key of its accesses
has another fingerprint on the disk now.
"""
import argparse
import fnmatch
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = "tests/test_behaviour_dump.py"
RECORD = "tests/file_reads.json"
PYTHON_FILES = ("test_*.py", "*_test.py")
NORECURSEDIRS = (".*", "*.egg", "_darcs", "build", "CVS", "dist", "node_modules", "venv", "{arch}")


def listed(option):
    return option.split() if isinstance(option, str) else list(option)


def suite(root):
    """The test files pytest collects under ``root`` on the disk, as sorted paths relative to it."""
    from _pytest.config.findpaths import determine_setup
    base, _, found, *_ = determine_setup(inifile=None, override_ini=None, args=[str(root)], rootdir_cmd_arg=None,
                                         invocation_dir=Path(root))
    options = {name: getattr(value, "value", value) for name, value in found.items()}
    patterns = listed(options.get("python_files", PYTHON_FILES))
    skipped = listed(options.get("norecursedirs", NORECURSEDIRS))
    files = set()
    for top in listed(options.get("testpaths", ["."])):
        for directory, names, entries in os.walk(base / top):
            names[:] = [name for name in names if not any(fnmatch.fnmatch(name, pattern) for pattern in skipped)]
            files |= {Path(directory, name).relative_to(root).as_posix() for name in entries
                      if any(fnmatch.fnmatch(name, pattern) for pattern in patterns)}
    return sorted(files)


def selected(root=ROOT, record=None):
    """The test files to run for the disk of ``root``, or ["tests"]; ``record`` names a record file to use in place of
    the root's."""
    from tests import fingerprint
    path = Path(record) if record else root / RECORD
    if not path.exists():
        return ["tests"]
    recorded = json.loads(path.read_text())
    cache = {}

    def differs(key):
        if key not in cache:
            cache[key] = fingerprint.fingerprint(key[0], f"{root}/{key[2:]}") != recorded["fingerprints"][key]
        return cache[key]
    runs, uncovered = recorded["runs"], recorded["uncovered"]
    files = suite(root)
    shared = any(map(differs, recorded["session"]))
    tests = {file for file in files if shared or file not in runs or file in uncovered or any(map(differs, runs[file]))}
    return ["tests"] if set(files) <= tests else sorted(tests | {ALWAYS})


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
    parser.add_argument("--seconds", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    files = selected()
    print("\n".join(files))
    if args.seconds:
        part, full = seconds(files)
        print(f"projected -n 14: {part:.0f} s of {full:.0f} s")
    if args.pytest:
        print("python -m pytest -n 14 --dist loadfile --basetemp=<dir> " + " ".join(files))


if __name__ == "__main__":
    main()
