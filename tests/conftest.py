"""Test-suite configuration: markers, shared fixtures and the `--dist loadfile` schedule.

    python -m pytest -n 14 --dist loadfile --basetemp=<dir>                        # the suite
    python -m pytest -n 14 --dist loadfile --basetemp=<dir> --record-times LOG tests     # and refresh the tables
    ... --record-times LOG --record-only memory tests      # only the peaks (box-independent, unlike the times)

(`tests` is named so the xdist workers load this file, which defines the options, before parsing them.)

Markers: ``corpus`` (needs `tests/requirements-corpus.txt`; selecting one with a package missing aborts the run) and
``torch_threads(n)`` (the test runs with n torch threads). A Lean test carries `tests.lean_runner.requires_lean` and
aborts the run without `lake`; ``TE_REQUIRE_LEAN=0`` skips it instead.

Under `--dist loadfile` the units (files; each test of a `PER_TEST` file; the tests of each first parameter of a
`BY_FIRST_PARAMETER` file) go out longest first by `file_times.json` (`{unit: seconds}`), each only while the workers'
units' peak RSS (`file_memory.json`) fit `--memory-budget GiB` (Linux default: MemTotal minus 1.5 GiB; required
elsewhere).
`--record-times LOG` appends each report's file and seconds (and a unit's Linux peak RSS) to LOG as the run goes, so a
killed run keeps them; at the end of a run of whole files it rewrites the rows of each unit that ran without a failure
(`--record-only` limits that to one table).
"""
import ctypes
import gc
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

# An xdist worker gets its share of the cores (every worker with every core's threads oversubscribes the machine);
# torch and OpenBLAS read OMP_NUM_THREADS at import, so set it first; the user's own setting wins.
if "PYTEST_XDIST_WORKER" in os.environ:
    from tests.child_process import cores
    share = max(1, cores() // int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")))
    os.environ.setdefault("OMP_NUM_THREADS", str(share))

import pytest
import torch
from packaging.requirements import Requirement

from tests import cached, derive_cache, disk_cache
from tests.lean_runner import LAKE, LEAN_SKIP_REASON, lean_required

ROOT = Path(__file__).parent.parent
# whether this run freezes survivors (`module_boundary`): only if nothing was frozen when it configured
FREEZING = pytest.StashKey[bool]()
FILE_TIMES = Path(__file__).with_name("file_times.json")
FILE_MEMORY = Path(__file__).with_name("file_memory.json")
MEMORY_PLAN = pytest.StashKey[tuple[float, dict[str, float]]]()
UNPEAKED = pytest.StashKey[int]()     # collected files without a recorded peak (`Budgeted` counts the median)
RSS_RESET = pytest.StashKey[bool]()
CLEAR_REFS = Path("/proc/self/clear_refs")
PEAK_RSS = "unit_peak_rss_gb"
CORPUS_REQUIREMENTS = Path(__file__).with_name("requirements-corpus.txt")
WORKERS = 14                # the suite command's `-n` on its reference box, an xlarge (16 vCPU, 32 GB)
REFERENCE_GIB = 32e9 / 2**30
MARGIN_GIB = 1.5            # `--memory-budget`'s Linux default: MemTotal less this
SUITE_SECONDS = 3600.0      # the full suite's budget on the reference box
# (flag, option destination) of the selections that run part of a file; the cache options exist only with the
# cacheprovider plugin
PARTIAL_RUN_OPTIONS = (("-m", "markexpr"), ("-k", "keyword"), ("--deselect", "deselect"), ("--lf", "lf"),
                       ("--sw", "stepwise"), ("--sw-skip", "stepwise_skip"))


@pytest.fixture(scope="session")
def default_derivation_case():
    """The default grid cases (`derivation_grid.default_case`) the golden, claims, rule-findings and grid tests share."""
    from tests.derivation_grid import default_case
    return default_case


@pytest.fixture(scope="session")
def rulecheck_corpus():
    """The rulecheck attribute corpus and its encoding witnesses, built (or read) once per process."""
    from tests.rulecheck_differential_shared import prebuild
    prebuild()


@pytest.fixture(scope="session")
def cross_arch_gpt_setup():
    from tests.cross_arch_gpt import gpt_setup
    return gpt_setup


@pytest.fixture(scope="session")
def primcheck_replays():
    def read(args, sources):
        return disk_cache.payload("primcheck-replays", "tests.primcheck_replay:build_replays", args, sources)
    return read


def pytest_addoption(parser):
    parser.addoption("--record-times", metavar="LOG",
                     help="append each report's seconds (and Linux peak RSS) to LOG as the run goes; at its end, "
                          "rewrite the file_times.json and file_memory.json rows of the files it ran without a failure")
    parser.addoption("--record-only", choices=("times", "memory"),
                     help="with --record-times, rewrite only this table (a unit's peak does not depend on the box, "
                          "its time does)")
    parser.addoption("--memory-budget", type=float, metavar="GiB",
                     help="loadfile test-worker memory budget in GiB "
                          "(Linux default: MemTotal minus 1.5 GiB; required elsewhere)")


def file_of(nodeid):
    return nodeid.split("::", 1)[0]


# files over one worker's share whose tests share at most a few in-process caches (derivations are shared on disk,
# `tests/derive_cache.py`): scheduled, timed and capped test by test
PER_TEST = frozenset({
    "tests/test_behaviour_dump.py",
    "tests/test_conformance.py",
    "tests/test_conformance_coverage_replica.py",
    "tests/test_damped.py",
    "tests/test_generality_audit_lean.py",
    "tests/test_lineage.py",
    "tests/test_plants.py",
    "tests/test_rule_findings_grid.py",
    "tests/test_rulecheck_differential_attributes_core.py",
    "tests/test_rulecheck_differential_corpus.py",
})
# files whose tests share process state by their first parameter (a conformance case's runs): a unit per first
# parameter id (up to its first "-"), and one for the tests without parameters
BY_FIRST_PARAMETER = frozenset({"tests/test_conformance_cases.py"})


def unit_of(nodeid):
    """The scheduling unit of a test: itself in a `PER_TEST` file, ``file::[id]`` in a `BY_FIRST_PARAMETER` file, else
    its file."""
    file = file_of(nodeid)
    if file in PER_TEST:
        return nodeid
    if file in BY_FIRST_PARAMETER and nodeid.endswith("]"):
        return f"{file}::[{nodeid.split('[', 1)[1].split('-', 1)[0].removesuffix(']')}]"
    return file


def suite_files():
    return [path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("test_*.py")]


class RecordTimes:
    """The controller's (or a serial run's) `--record-times`: each report streams to LOG as it ends. A file keeps its
    old rows when a test of it failed, skipped for want of Lean, has no report (a crashed worker), or none of its
    tests ran (a skip is not its cost). A unit's peak conservatively includes memory its worker
    retained from earlier units."""

    def __init__(self, log, only=None):
        self.log = open(log, "a", encoding="utf-8")
        self.only = only
        self.seconds, self.peaks = {}, {}
        self.collected, self.reported, self.failed, self.ran = set(), set(), set(), set()
        self.rss_reset_failed = False

    def pytest_collection_finish(self, session):
        self.collected.update(item.nodeid for item in session.items)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collected.update(ids)      # the xdist controller collects nothing itself

    def pytest_runtest_logreport(self, report):
        file = unit_of(report.nodeid)
        record = {"file": file_of(report.nodeid), "test": report.nodeid, "when": report.when, "seconds": report.duration}
        for name, peak in report.user_properties:
            if name == PEAK_RSS:
                if peak is None:
                    self.rss_reset_failed = True
                else:
                    self.peaks[file] = record["peak"] = max(self.peaks.get(file, 0.0), peak)
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()
        self.seconds[file] = self.seconds.get(file, 0.0) + report.duration
        self.reported.add(report.nodeid)
        if report.failed or (report.skipped and LEAN_SKIP_REASON in str(report.longrepr)):
            self.failed.add(file)
        if report.when == "call" and report.passed:
            self.ran.add(file)

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.add(unit_of(report.nodeid))

    def pytest_sessionfinish(self, session, exitstatus):
        self.log.close()
        writer = session.config.get_terminal_writer()
        partial = [flag for flag, dest in PARTIAL_RUN_OPTIONS if getattr(session.config.option, dest, None)]
        partial += [arg for arg in session.config.args if "::" in arg]      # a node id runs part of its file
        if exitstatus in (pytest.ExitCode.INTERRUPTED, pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERNAL_ERROR):
            partial.append(f"exit status {exitstatus!s}")
        if partial:
            writer.line(f"--record-times: not a run of whole files ({', '.join(partial)}), tables not written",
                        yellow=True)
            return
        unsettled = (self.failed | {unit_of(nodeid) for nodeid in self.collected - self.reported}
                     | self.seconds.keys() - self.ran)
        # a row per unit: a suite file's, or a part's of a split file (of a file this run collected, a collected one's)
        ran = {file_of(nodeid) for nodeid in self.collected}
        split = PER_TEST | BY_FIRST_PARAMETER
        current = (set(suite_files()) - split) | {unit_of(nodeid) for nodeid in self.collected}

        def kept(unit):
            # a split file that did not run keeps its parts' rows (and a `BY_FIRST_PARAMETER` file its own)
            return unit in current or file_of(unit) in split - ran and (unit != file_of(unit)
                                                                        or unit in BY_FIRST_PARAMETER)
        tables = {"times": (FILE_TIMES, {unit: max(round(seconds, 1), 0.1) for unit, seconds in self.seconds.items()}),
                  "memory": (FILE_MEMORY, {unit: round(peak, 1) for unit, peak in self.peaks.items()})}
        for name, (table, rows) in tables.items():
            if self.only not in (None, name):
                continue
            merged = json.loads(table.read_text()) | {unit: v for unit, v in rows.items() if unit not in unsettled}
            temp = table.with_suffix(".tmp")
            temp.write_text(json.dumps({unit: merged[unit] for unit in sorted(merged) if kept(unit)}, indent=1)
                            + "\n")
            os.replace(temp, table)
        writer.line(f"--record-times: {self.only or 'both'} table{'s' * (self.only is None)} written"
                    + (f", kept the old rows of {sorted(unsettled)}" if unsettled else ""), yellow=True)

    def pytest_terminal_summary(self, terminalreporter):
        if self.rss_reset_failed:
            terminalreporter.write_line(f"WARNING: --record-times could not write {CLEAR_REFS} "
                                        "(no peaks recorded for affected files)", yellow=True)


def pytest_configure(config):
    budget = config.getoption("memory_budget")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise pytest.UsageError("--memory-budget needs a positive, finite number of GiB")
    if budget is None and sys.platform != "linux" and config.getoption("dist", None) == "loadfile":
        raise pytest.UsageError("--dist loadfile off Linux needs --memory-budget GiB (no MemTotal default)")
    config.stash[FREEZING] = gc.get_freeze_count() == 0     # a caller's own freeze (an outer run's) is left alone
    for line in ("corpus: needs tests/requirements-corpus.txt (aborts when missing)",
                 "torch_threads(count): run the test (or module) with this many torch intra-op threads"):
        config.addinivalue_line("markers", line)
    if hasattr(config, "workerinput"):
        config.stash[disk_cache.RUN_NONCE] = config.workerinput["run_nonce"]
    else:
        config.stash[disk_cache.RUN_NONCE] = uuid.uuid4().hex
        os.environ["DISK_CACHE_SOURCE_KEY"] = disk_cache.build_key(disk_cache.default_sources())
        if config.getoption("record_times"):     # under xdist only the controller sees every report
            config.pluginmanager.register(RecordTimes(config.getoption("record_times"), config.getoption("record_only")),
                                          "record times")
    derive_cache.install()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After a module's last item, once its fixtures are released: `module_boundary` (freezing the survivors spares
    later collections walking them: ~9 % of a derivation-heavy file's time). Under `--record-times` the peak RSS is
    reset at a unit's first item and read after its last."""
    config = item.config
    last = nextitem is None or nextitem.module is not item.module
    unit_ends = nextitem is None or unit_of(nextitem.nodeid) != unit_of(item.nodeid)
    if config.getoption("record_times") and sys.platform == "linux":
        if RSS_RESET not in config.stash:
            try:
                CLEAR_REFS.write_text("5")
            except OSError:
                config.stash[RSS_RESET] = False
            else:
                config.stash[RSS_RESET] = True
        if unit_ends:
            item.stash[RSS_RESET] = config.stash[RSS_RESET]
            del config.stash[RSS_RESET]
    result = yield
    if last:
        module_boundary(config)
    return result


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    result = yield
    if RSS_RESET in item.stash:
        peak = proc_gib("/proc/self/status", "VmHWM:") if item.stash[RSS_RESET] else None
        item.user_properties.append((PEAK_RSS, peak))
    return result


def proc_gib(path, field):
    with open(path) as lines:
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith(field))


def pytest_unconfigure(config):
    if config.stash.get(FREEZING, False):
        gc.unfreeze()       # `module_boundary`'s freezes end with the run


def module_boundary(config):
    """A module's end, in every run: cached values and a failure's frames dropped, every cyclic garbage collected (also
    among survivors of earlier boundaries since released), the freed pages returned; in a run that owns its freezes
    (`FREEZING`), the survivors frozen out of later collections."""
    sys.last_exc = sys.last_type = sys.last_value = sys.last_traceback = None
    cached.clear()
    freezing = config.stash[FREEZING]
    if freezing:
        gc.unfreeze()
    gc.collect()
    if freezing:
        gc.freeze()
    release_freed_memory()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput["run_nonce"] = node.config.stash[disk_cache.RUN_NONCE]


def file_weights(files):
    """Recorded seconds per file; a file without a row weighs the median of the others' (1.0 if none)."""
    times = json.loads(FILE_TIMES.read_text())
    known = [times[file] for file in files if file in times]
    default = statistics.median(known) if known else 1.0
    return {file: times.get(file, default) for file in files}


def next_unit(queue, weights, peak, others, mine, budget):
    """`Budgeted`'s choice for a worker holding ``mine`` GiB beside the other workers' ``others``: the longest queued
    unit whose peak fits the budget (beside nothing, any unit fits), or None."""
    fits = [unit for unit in queue if not others or others + max(mine, peak(unit)) <= budget]
    return min(fits, key=lambda unit: (-weights[unit], unit), default=None)


def memory_plan(config):
    """The budget in GiB and the recorded peaks (`file_memory.json`)."""
    if MEMORY_PLAN not in config.stash:
        budget = config.getvalue("memory_budget")
        if budget is None:
            budget = proc_gib("/proc/meminfo", "MemTotal:") - MARGIN_GIB
        config.stash[MEMORY_PLAN] = budget, json.loads(FILE_MEMORY.read_text())
    return config.stash[MEMORY_PLAN]


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler import LoadFileScheduling

    class Budgeted(LoadFileScheduling):
        """Hand out the files longest first, each only while the peaks of every worker's unfinished files fit the
        budget (a file alone always runs). A worker waits for memory on its last item (xdist runs an item once the
        next one or a shutdown arrives); when every worker waits, the one holding the most memory is shut down."""

        def __init__(self, config, log):
            super().__init__(config, log)
            self.budget, self.peaks = memory_plan(config)
            self.weights = None

        def _plan(self):
            """Weigh the collected files, once."""
            if self.weights is None:
                files = {unit_of(nodeid) for nodeid in self.collection}
                self.weights = file_weights(files)
                self.default_peak = statistics.median(self.peaks.values()) if self.peaks else 0.0
                self.config.stash[UNPEAKED] = len(files - self.peaks.keys())

        def _split_scope(self, nodeid):
            return unit_of(nodeid)

        def _load(self, node):
            """The largest peak among the node's unfinished files (it runs them one after another)."""
            return max((self.peaks.get(scope, self.default_peak) for scope, unit in self.assigned_work[node].items()
                        if not all(unit.values())), default=0.0)

        def _assign_work_unit(self, node):
            self._plan()
            others = math.fsum(self._load(other) for other in self.assigned_work if other is not node)
            mine = self._load(node)
            scope = next_unit(self.workqueue, self.weights, lambda unit: self.peaks.get(unit, self.default_peak),
                              others, mine, self.budget)
            if scope is not None:
                self.workqueue.move_to_end(scope, last=False)
                super()._assign_work_unit(node)
                return
            pending = {other: self._pending_of(work) for other, work in self.assigned_work.items()}
            blocked = [other for other, count in pending.items() if count == 1 and not other.shutting_down]
            if blocked and not any(count > 1 or (count and other.shutting_down) for other, count in pending.items()):
                max(blocked, key=self._load).shutdown()

        def _reschedule(self, node):
            if node not in self.registered_collections:  # A replacement may still be collecting.
                return
            work = self.assigned_work[node]
            waiting = not work
            super()._reschedule(node)
            if waiting and self._pending_of(work) == 1:
                super()._reschedule(node)  # A worker needs a next item or shutdown to run its first item.

        def _admit_waiting(self):
            if self.workqueue:
                for node, work in self.assigned_work.items():
                    if not node.shutting_down and self._pending_of(work) <= 1:
                        self._reschedule(node)

        def mark_test_complete(self, node, item_index, duration=0):
            super().mark_test_complete(node, item_index, duration)
            self._admit_waiting()

        def remove_node(self, node):
            workload = self.assigned_work[node]
            crashed = next((nodeid for unit in workload.values() for nodeid, done in unit.items() if not done), None)
            if crashed:
                workload[self._split_scope(crashed)][crashed] = True    # xdist would re-queue it for the next worker
                for scope in [scope for scope, unit in workload.items() if all(unit.values())]:
                    del workload[scope]     # xdist re-queues every unit: a finished one goes out empty, and hangs
            super().remove_node(node)
            self._admit_waiting()
            return crashed
    return Budgeted(config, log)


def corpus_distributions():
    """The distribution names of `requirements-corpus.txt`."""
    with open(CORPUS_REQUIREMENTS) as lines:
        specs = [line.split("#")[0].strip() for line in lines]
    return [Requirement(spec).name for spec in specs if spec]


def missing_corpus_packages():
    """The distributions of `requirements-corpus.txt` that are not installed."""
    missing = []
    for name in corpus_distributions():
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    return missing


def needs_lean(item):
    return any(mark.kwargs.get("reason") == LEAN_SKIP_REASON for mark in item.iter_markers("skipif"))


def pytest_collection_finish(session):
    """Abort the run (never skip) when a selected ``corpus`` test lacks a package of `requirements-corpus.txt`, or
    a selected Lean test has no `lake` (unless ``TE_REQUIRE_LEAN=0``)."""
    if any(item.get_closest_marker("corpus") for item in session.items) and (missing := missing_corpus_packages()):
        raise pytest.UsageError(f"corpus tests are selected but {missing} are not installed: "
                                "pip install -r tests/requirements-corpus.txt")
    if lean_required() and LAKE is None and any(needs_lean(item) for item in session.items):
        raise pytest.UsageError("Lean tests are selected but `lake` is not on PATH (TE_REQUIRE_LEAN=0 skips them)")


def pytest_terminal_summary(terminalreporter):
    lean_skip = f"Skipped: {LEAN_SKIP_REASON}"
    skipped = sum(report.longrepr[2] == lean_skip for report in terminalreporter.stats.get("skipped", ()))
    terminalreporter.write_line(f"lean skips: {skipped}")
    unpeaked = terminalreporter.config.stash.get(UNPEAKED, None)
    if unpeaked is not None:
        terminalreporter.write_line(f"--memory-budget: collected files without a recorded peak (counted at the "
                                    f"median) = {unpeaked}")


@contextmanager
def torch_threads(count):
    """Small matrices: few intra-op threads are faster, in particular on a loaded machine (restored afterwards). Under
    `-n 4` on 4 cores a worker has one thread already (`OMP_NUM_THREADS`): ``torch_threads(1)`` changes serial runs."""
    threads = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def one_thread():
    """One torch thread for a module that opts in with `pytestmark = pytest.mark.usefixtures("one_thread")`."""
    with torch_threads(1):
        yield


@pytest.fixture(autouse=True)
def _marked_torch_threads(request):
    """`@pytest.mark.torch_threads(n)` on a test, or `pytestmark` on a module: that test runs with n threads. Any test's
    own setting is undone after it (an experiment's ``main`` sets its own count; kept, it oversubscribes the worker's
    cores for every later test)."""
    marker = request.node.get_closest_marker("torch_threads")
    if marker:
        assert len(marker.args) == 1 and isinstance(marker.args[0], int) and not marker.kwargs, (
            f"torch_threads takes exactly one int (the thread count), got {marker.args} {marker.kwargs}")
    with torch_threads(marker.args[0] if marker else torch.get_num_threads()):
        yield


@pytest.fixture(autouse=True)
def _primitive_instances_unchanged():
    """Fails a test that leaves an attribute on a registered primitive instance, after resetting the instances."""
    from tests import primitive_leaks
    before = primitive_leaks.snapshot()
    yield
    leaked = primitive_leaks.restored(before)
    if leaked:
        pytest.fail(f"left on primitive instances (patch through vars(instance) instead): {', '.join(leaked)}")


@pytest.fixture(autouse=True, scope="session")
def _disk_cache_root(pytestconfig):
    """Where the processes of this run share `tests.disk_cache` entries (`disk_cache.cache_root`; entries are keyed on
    their sources, so a ``DISK_CACHE_ROOT`` directory may outlive the run)."""
    if disk_cache.ROOT is None:
        disk_cache.ROOT = disk_cache.cache_root(pytestconfig)


def release_freed_memory():
    """Give glibc's freed-but-unreturned heap pages back to the OS (no-op elsewhere). A worker's RSS otherwise only
    grows over its files: after a module the live objects are the same, but the heap keeps ~3x as many pages."""
    if sys.platform == "linux" and platform.libc_ver()[0] == "glibc":
        ctypes.CDLL("libc.so.6").malloc_trim(0)
