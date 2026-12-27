"""Checkpointed runs: `--verdicts PATH` appends a line per finished scheduling unit (`schedule.unit_of`) to an
append-only JSON-lines file headed by the run's identity; `--resume-from PATH` drops the units PATH has a verdict for
and refuses a run of another identity (tree, core, selection, workers, cores). `--record-times` rewrites the tables
from a complete file (also `python -m tests.verdicts tables PATH`); `--record-reads` adds each unit's reads.
`python -m tests.verdicts carry OLD NEW` seeds NEW, for this checkout, with OLD's verdicts of the units that read no
file the two trees differ in (`carry`), so a resume from NEW runs the rest.

Lines: the header {"tree": `git`'s tree of a clean checkout (None otherwise: not resumable), "core": the core
library's SHA-256, "selection", "partial", "workers", "cores"}; per segment (one pytest session) {"segment": start}
and {"units": what it collected}, then per finished unit {"unit", "worker", "items", "seconds", "failed" and "passed":
node ids, "settled", "memory": [increase, retained] or None, "start_gib", "reads", "at"}, and {"end": time}; a seeded
file has {"carried": OLD's tree} after its header. A unit's last line wins. A line is one append, synced to disk; a
torn last line (a killed run) is cut before the next segment appends.
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests import read_stamp, schedule
from tests.child_process import cores
from tests.lean_runner import LEAN_SKIP_REASON
from tests.schedule import END_GIB, PEAK_GIB, START_GIB, file_of, unit_of

ROOT = Path(__file__).resolve().parents[1]
READS = "unit_reads"    # a user property: the unit's reads, on its last report
WATCH = pytest.StashKey["ReadWatch"]()
FINISHED = "verdicts_finished"      # a worker's input: the units the controller found finished at its start
TEST_MODULE = re.compile(r"tests/test_[^/]*\.py")     # `schedule.suite_files`' pattern
CHILD = "<child process>"       # in a unit's reads: it started a process, whose reads are not seen


def addoption(parser):
    parser.addoption("--verdicts", metavar="PATH",
                     help="append a verdict per finished scheduling unit to PATH (an existing PATH only with "
                          "--resume-from PATH)")
    parser.addoption("--resume-from", metavar="PATH",
                     help="skip the units PATH has a verdict for; refuse a run of another tree, core or selection")
    parser.addoption("--record-times", action="store_true",
                     help="with --verdicts, once the file is complete rewrite the file_times.json, file_memory.json "
                          "and file_reads.json rows of its settled units")
    parser.addoption("--record-only", choices=("times", "memory"), help="with --record-times, only this table")
    parser.addoption("--record-reads", action="store_true",
                     help="with --verdicts, record the repository files each unit executes or opens")
    parser.addoption("--nodes-from", metavar="PATH",
                     help="run only the collected tests whose node ids PATH lists (one per line; absent ones are "
                          "not an error)")


def identity(config) -> dict:
    """What a resumed run must share with the file it resumes."""
    partial = [f"{flag}={getattr(config.option, dest)}" for flag, dest in schedule.PARTIAL_RUN_OPTIONS
               if getattr(config.option, dest, None)]
    partial += [arg for arg in config.args if "::" in arg]      # a node id runs part of its file
    return {"tree": tree(config.rootpath), "core": core_digest(), "selection": list(config.args), "partial": partial,
            "workers": getattr(config.option, "numprocesses", None), "cores": cores()}


def core_digest() -> str | None:
    """The SHA-256 of the core library this process loads."""
    from tensor_engine import core
    library = Path(core.LIBRARY)
    return hashlib.sha256(library.read_bytes()).hexdigest() if library.exists() else None


def tree(root: Path) -> str | None:
    """The tree of ``root``'s HEAD when no tracked file differs from it, else None."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    status = git("status", "--porcelain", "--untracked-files=no")
    found = git("rev-parse", "HEAD^{tree}")
    return found.stdout.strip() if status.returncode == 0 == found.returncode and not status.stdout.strip() else None


def lines(path: Path) -> list[dict]:
    """The complete lines of ``path`` (a torn last one left out)."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines()]


def configure(config):
    """Check the options, refuse a mismatched resume, register the controller's `Verdicts`, a worker's `ReadWatch`."""
    worker = hasattr(config, "workerinput")
    here = config.invocation_params.dir
    path = config.getoption("verdicts")
    resume = config.getoption("resume_from")
    path, resume = (here / path).resolve() if path else None, (here / resume).resolve() if resume else None
    if path is None and (config.getoption("record_times") or config.getoption("record_reads")):
        raise pytest.UsageError("--record-times and --record-reads need --verdicts PATH")
    if path is not None and path.exists() and path != resume and not worker:   # (a worker sees the controller's)
        raise pytest.UsageError(f"{path} exists: resume from it (--resume-from {path}) or remove it")
    if resume is not None and not worker:
        if not resume.exists():
            if resume != path:
                raise pytest.UsageError(f"--resume-from {resume}: no such file")
        else:
            header, ours = lines(resume)[0], identity(config)
            if ours["tree"] is None or header != ours:
                differ = sorted(key for key in ours if header.get(key) != ours[key])
                raise pytest.UsageError(f"--resume-from {resume}: another run ({', '.join(differ) or 'tree'} differ; "
                                        "a tree with modified tracked files is never resumed)")
    worker = hasattr(config, "workerinput")
    if config.getoption("record_reads") and (worker or not getattr(config.option, "numprocesses", None)):
        config.stash[WATCH] = ReadWatch()       # where the units run: a worker, or a serial run
    if not worker:
        done = {line["unit"] for line in lines(resume) if "unit" in line} if resume and resume.exists() else set()
        config.pluginmanager.register(Finished(done), "verdicts finished")
        if path is not None:
            config.pluginmanager.register(Verdicts(config, path), "verdicts")


class Finished:
    """The units the resumed file had a verdict for when the run started (read once: the workers, a replacement for a
    crashed one included, must collect alike)."""

    def __init__(self, done: set[str]):
        self.done = done

    @pytest.hookimpl(optionalhook=True)
    def pytest_configure_node(self, node):
        node.workerinput[FINISHED] = sorted(self.done)


def deselect(config, items):
    """Drop the units a resumed file has a verdict for, and the tests `--nodes-from` does not list."""
    if hasattr(config, "workerinput"):
        done = set(config.workerinput.get(FINISHED, ()))
    else:
        done = config.pluginmanager.get_plugin("verdicts finished").done
    listed = config.getoption("nodes_from")
    nodes = set((config.invocation_params.dir / listed).read_text(encoding="utf-8").split("\n")) if listed else None
    dropped = [item for item in items if unit_of(item.nodeid) in done or nodes is not None and item.nodeid not in nodes]
    if dropped:
        gone = set(map(id, dropped))
        items[:] = [item for item in items if id(item) not in gone]
        config.hook.pytest_deselected(items=dropped)


class Unit:
    def __init__(self):
        self.seconds, self.failed, self.passed, self.worker = 0.0, set(), set(), None
        self.settled, self.ran = True, False
        self.sizes, self.reads = {}, None


class Verdicts:
    """The controller's (or a serial run's) recorder."""

    def __init__(self, config, path: Path):
        self.config, self.path = config, path
        self.units: dict[str, Unit] = {}
        self.pending: dict[str, set[str]] = {}
        self.items: dict[str, int] = {}
        self.collected = False
        if path.exists():
            text = path.read_bytes()
            with open(path, "r+b") as file:     # cut a torn last line
                file.truncate(text.rfind(b"\n") + 1)
        else:
            temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temp.write_text(json.dumps(identity(config)) + "\n", encoding="utf-8")
            os.replace(temp, path)
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        self._append({"segment": time.time()})

    def _append(self, line: dict):
        os.write(self.fd, (json.dumps(line) + "\n").encode())
        os.fsync(self.fd)

    def _collected(self, ids):
        if self.collected:
            return
        self.collected = True
        for nodeid in ids:
            self.pending.setdefault(unit_of(nodeid), set()).add(nodeid)
            self.items[unit_of(nodeid)] = self.items.get(unit_of(nodeid), 0) + 1
        self._append({"units": sorted(self.pending)})

    def pytest_collection_finish(self, session):
        self._collected([item.nodeid for item in session.items])

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self._collected(ids)

    def pytest_collectreport(self, report):
        if report.failed:
            unit = unit_of(report.nodeid)
            self._append({"unit": unit, "worker": None, "items": 0, "seconds": 0.0, "failed": [report.nodeid],
                          "passed": [], "settled": False, "memory": None, "start_gib": None, "reads": None,
                          "at": time.time()})

    def pytest_runtest_logreport(self, report):
        unit = unit_of(report.nodeid)
        state = self.units.setdefault(unit, Unit())
        state.seconds += report.duration
        node = getattr(report, "node", None)
        state.worker = node.gateway.id if node is not None else state.worker
        for name, value in report.user_properties:
            if name in (START_GIB, END_GIB, PEAK_GIB):
                state.sizes[name] = value
            elif name == READS:
                state.reads = value
        if report.failed:
            state.failed.add(report.nodeid)
        if report.failed or (report.skipped and LEAN_SKIP_REASON in str(report.longrepr)):
            state.settled = False
        if report.when == "call" and (report.passed or hasattr(report, "wasxfail")):    # an expected failure ran
            state.ran = True
        if report.when == "call" and report.passed:
            state.passed.add(report.nodeid)
        if report.when in ("teardown", "???") and unit in self.pending:     # "???": xdist's crashed item
            self.pending[unit].discard(report.nodeid)
            if not self.pending[unit]:
                del self.pending[unit]
                self._finish(unit, self.units.pop(unit))

    def _finish(self, unit: str, state: Unit):
        sizes = state.sizes
        memory = [round(sizes[PEAK_GIB] - sizes[START_GIB], 2), round(sizes[END_GIB] - sizes[START_GIB], 2)] \
            if all(sizes.get(name) is not None for name in (START_GIB, END_GIB, PEAK_GIB)) else None
        self._append({"unit": unit, "worker": state.worker, "items": self.items[unit], "seconds": state.seconds,
                      "failed": sorted(state.failed), "passed": sorted(state.passed - state.failed),
                      "settled": state.settled and state.ran, "memory": memory,
                      "start_gib": sizes.get(START_GIB), "reads": state.reads, "at": time.time()})

    def pytest_sessionfinish(self, session):
        self._append({"end": time.time()})
        os.close(self.fd)
        if self.config.getoption("record_times"):
            record = Record(self.path)
            message = "the file is incomplete: no tables written" if record.missing else \
                tables(record, self.config.getoption("record_only"))
            session.config.get_terminal_writer().line(f"--record-times: {message}", yellow=True)


class Record:
    """A verdicts file read whole: ``header``; ``verdicts`` {unit: its last line}; ``collected`` (every segment's
    units); ``missing`` (collected units without a verdict); ``segments``; ``wall`` (each segment's span to its end or
    last verdict, summed); ``fresh`` (the median of each segment's workers' first start)."""

    def __init__(self, path: Path):
        found = lines(path)
        self.header, self.verdicts, self.collected, self.wall = found[0], {}, set(), 0.0
        self.carried = None
        firsts, start, last, worker_seen, self.segments = [], None, None, set(), 0
        for line in [*found[1:], {"segment": None}]:
            if "segment" in line:
                if start is not None and last is not None:
                    self.wall += last - start
                start, last, worker_seen = line["segment"], line["segment"], set()
                self.segments += line["segment"] is not None
            elif "units" in line:
                self.collected.update(line["units"])
            elif "end" in line:
                last = line["end"]
            elif "carried" in line:
                self.carried = line["carried"]
            else:
                self.verdicts[line["unit"]] = line
                last = line["at"]
                if line["worker"] not in worker_seen and line["start_gib"] is not None:
                    worker_seen.add(line["worker"])
                    firsts.append(line["start_gib"])
        self.collected |= self.verdicts.keys()
        self.missing = self.collected - self.verdicts.keys()
        self.fresh = round(statistics.median(firsts), 2) if firsts else None

    def nodes(self, outcome: str) -> set[str]:
        """The node ids whose last verdict has them ``outcome`` ("failed" or "passed")."""
        return {nodeid for line in self.verdicts.values() for nodeid in line[outcome]}


def tables(record: Record, only=None) -> str:
    """Rewrite the tables from a complete ``record``; what was written."""
    header = record.header
    if header["partial"]:
        return f"not a run of whole files ({', '.join(header['partial'])}): no tables written"
    whole = {file_of(unit) for unit in record.collected} >= set(schedule.suite_files())
    reference = whole and header["cores"] == schedule.REFERENCE_CORES and header["workers"] == schedule.WORKERS \
        and record.carried is None
    units = {unit: {"seconds": line["seconds"], "items": line["items"], "memory": line["memory"],
                    "reads": line["reads"]} for unit, line in record.verdicts.items() if line["settled"]}
    written = schedule.update_tables(units, record.collected, reference, whole, only, record.fresh, record.wall)
    unsettled = sorted(record.verdicts.keys() - units.keys())
    unpeaked = sum(row["memory"] is None for row in units.values())
    notes = [f"kept the old rows of {unsettled}"] * bool(unsettled)
    notes += [f"kept the memory rows of {unpeaked} units without a peak reading"] * bool(unpeaked)
    if not reference and only != "memory":
        notes.append(f"time rows kept (not one run of the whole suite on {schedule.WORKERS} workers on "
                     f"{schedule.REFERENCE_CORES} cores)")
    return "; ".join([f"{' and '.join(written) or 'no'} tables written", *notes])


class ReadWatch:
    """A worker's reads per unit: the Python files whose code starts (`sys.monitoring`, each code object's first start
    per unit), the files `tests.read_stamp` sees opened, listed (a directory: its path and "/"; the root: "/") or merged
    from a disk-cache stamp, and `CHILD` when it starts a process (whose reads are not seen, but a disk-cache build's).
    The worker's first unit also gets the modules loaded before the watch and its collection's reads (but a directory
    listed or a process started then: collection's own). What an earlier unit of the worker read and cached is
    its, not this one's (`carry` adds them)."""
    TOOL = 4    # a `sys.monitoring` tool id no standard tool takes
    SPAWNS = frozenset({"subprocess.Popen", "os.posix_spawn", "os.exec", "os.system", "os.fork"})

    def __init__(self):
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:
            raise pytest.UsageError("--record-reads needs Python 3.12 (sys.monitoring)")
        if monitoring.get_tool(self.TOOL) is not None:
            raise pytest.UsageError(f"--record-reads: sys.monitoring tool {self.TOOL} is taken")
        monitoring.use_tool_id(self.TOOL, "tests.verdicts")
        monitoring.register_callback(self.TOOL, monitoring.events.PY_START, self._started)
        monitoring.set_events(self.TOOL, monitoring.events.PY_START)
        self.files = {module.__file__ for module in list(sys.modules.values())
                      if isinstance(getattr(module, "__file__", None), str)}
        self.started = False
        self.disable = monitoring.DISABLE
        read_stamp.sinks.append(self.files)
        sys.addaudithook(self._audit)

    def _audit(self, event, args):
        if event in self.SPAWNS and self.started:     # (not the worker's start-up: xdist runs `uname`)
            self.files.add(CHILD)

    def _started(self, code, offset):
        self.files.add(code.co_filename)
        return self.disable

    def begin(self):
        if self.started:
            self.files.clear()
        else:
            self.files -= {name for name in self.files if os.path.isdir(name)}     # (collection's listings)
        self.started = True
        sys.monitoring.restart_events()

    def end(self) -> list[str]:
        """The repository paths read since `begin`."""
        found = {CHILD} & self.files
        for name in self.files - found:
            try:
                relative = Path(os.path.realpath(name)).relative_to(ROOT).as_posix()
            except ValueError:
                continue
            if relative == ".":
                found.add("/")
            elif not any(part.startswith(".") or part == "__pycache__" for part in relative.split("/")) and \
                    (ROOT / relative).exists():
                found.add(relative + "/" if (ROOT / relative).is_dir() else relative)
        return sorted(found)


def carry(old: Path, new: Path) -> list[str]:
    """Write ``new``: ``old``'s header for this checkout (its tree and core) and, when the core is ``old``'s (a worker
    loads it once, so a unit's reads miss it), the verdicts of the units of a file the checkout still has that failed
    nothing and read none of the files ``old``'s tree and this one differ in (nor `CHILD`, nor unrecorded reads), with
    a unit's reads taken as its own and those of every unit its worker ran before it (whose cached results it may have
    used) but test modules this checkout no longer has (an importer of one fails to collect); the units it leaves out
    (returned)."""
    record, root, core = Record(old), ROOT, core_digest()
    found = subprocess.run(["git", "diff", "--name-only", "--no-renames", record.header["tree"], "HEAD"], cwd=root,
                           capture_output=True, text=True, check=True)
    changed = found.stdout.split()
    reads, before, segment = {}, {}, 0
    for line in lines(old)[1:]:
        segment += "segment" in line
        if "unit" in line:
            worker = (segment, line["worker"])
            earlier = before.get(worker, set())
            reads[line["unit"]] = None if earlier is None or line["reads"] is None else earlier | set(line["reads"])
            before[worker] = None if reads[line["unit"]] is None else \
                earlier | {read for read in line["reads"] if not TEST_MODULE.fullmatch(read) or (root / read).exists()}

    def untouched(unit):
        seen = reads[unit]
        if seen is None or CHILD in seen or seen & set(changed):
            return False
        listed = [read.lstrip("/") for read in seen if read.endswith("/")]
        return not any(path.startswith(directory) for directory in listed for path in changed)

    kept = {unit: {**line, "reads": sorted(reads[unit])} for unit, line in record.verdicts.items()
            if not line["failed"] and untouched(unit) and (root / file_of(unit)).exists() and
            record.header["core"] == core}
    header = {**record.header, "tree": tree(root), "core": core}
    text = "".join(json.dumps(line) + "\n" for line in [header, {"carried": record.header["tree"]}, *kept.values()])
    temp = new.with_name(f"{new.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, new)
    return sorted(record.verdicts.keys() - kept.keys())


def main():
    """`tables PATH`: write the tables from a complete file; `summary PATH ROOT`: its state as JSON, ``whole`` when
    it collected every test file of the checkout ROOT (`tools/train.py`); `carry OLD NEW` (`carry`: the units left to
    run, as JSON)."""
    if len(sys.argv) == 4 and sys.argv[1] == "carry":
        print(json.dumps(carry(Path(sys.argv[2]), Path(sys.argv[3]))))
        return
    if not (len(sys.argv) == 3 and sys.argv[1] == "tables" or len(sys.argv) == 4 and sys.argv[1] == "summary"):
        raise SystemExit("usage: python -m tests.verdicts tables PATH | summary PATH ROOT | carry OLD NEW")
    record = Record(Path(sys.argv[2]))
    if sys.argv[1] == "summary":
        files = {path.relative_to(sys.argv[3]).as_posix() for path in Path(sys.argv[3]).glob("tests/test_*.py")}
        print(json.dumps({"tree": record.header["tree"], "segments": record.segments,
                          "missing": len(record.missing), "verdicts": len(record.verdicts),
                          "whole": {file_of(unit) for unit in record.collected} >= files,
                          "failed": sorted(record.nodes("failed")), "passed": sorted(record.nodes("passed")),
                          "wall": record.wall, "carried": record.carried}))
    elif record.missing:
        raise SystemExit(f"{sys.argv[2]} is incomplete: {len(record.missing)} units without a verdict")
    else:
        print(tables(record))


if __name__ == "__main__":
    main()
