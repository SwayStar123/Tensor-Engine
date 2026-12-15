"""Test-suite configuration: markers, shared fixtures and the `--dist loadfile` schedule.

    python -m pytest -n 14 --dist loadfile --basetemp=<dir>                        # the suite
    python -m pytest -n 14 --dist loadfile --basetemp=<dir> --record-times LOG tests     # and refresh the tables
    ... --record-times LOG --record-only memory tests      # only the memory rows
    ... --record-reads tests/file_reads.json tests          # the files each file reads (`tools/affected.py`)

(`tests` is named so the xdist workers load this file, which defines the options, before parsing them.)

Markers: ``corpus`` (needs `tests/requirements-corpus.txt`; selecting one with a package missing aborts the run) and
``torch_threads(n)`` (the test runs with n torch threads). A Lean test carries `tests.lean_runner.requires_lean` and
aborts the run without `lake`; ``TE_REQUIRE_LEAN=0`` skips it instead.

Under `--dist loadfile` the units (files; each test of a `PER_TEST` file; the tests of each first parameter of a
`BY_FIRST_PARAMETER` file) go out longest first, a shared entry's builders (`FIRST`) before all and its readers
(`READERS`) once they all started (`tests/schedule.py`: `file_times.json`), each only while every worker's live memory
(`tree_gib`) plus its units' recorded increases (`file_memory.json`) fit `--memory-budget GiB` (Linux default:
MemTotal, or the memory cgroup's cap when lower, minus 1.5 GiB; required elsewhere).
`--record-times LOG` appends each report's unit, seconds and memory readings (the peak on Linux only) to LOG as the run
goes, so a killed run keeps them; at the end of a run of whole files it rewrites the rows of each unit that ran
without a failure (`--record-only` limits that to one table); time rows only from the suite command on the reference
box (`schedule.WORKERS` workers on `schedule.REFERENCE_CORES` cores).
"""
import ctypes
import gc
import importlib.metadata
import math
import os
import platform
import shutil
import sys
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from tests import read_stamp, record_reads

read_stamp.install()     # first: the stamps of the shared caches cover every file this process reads (`tests.disk_cache`)

# An xdist worker gets its share of the cores (every worker with every core's threads oversubscribes the machine);
# torch and OpenBLAS read OMP_NUM_THREADS at import, so set it first; the user's own setting wins.
if "PYTEST_XDIST_WORKER" in os.environ:
    from tests.child_process import share
    os.environ.setdefault("OMP_NUM_THREADS", str(share()))

import psutil
import pytest
import torch
from packaging.requirements import Requirement

from tests import cached, derive_cache, disk_cache, schedule
from tests.lean_runner import LAKE, LEAN_SKIP_REASON, lean_required
from tests.schedule import unit_of
from tensor_engine import core

ROOT = Path(__file__).parent.parent
# whether this run freezes survivors (`module_boundary`): only if nothing was frozen when it configured
FREEZING = pytest.StashKey[bool]()
UNIT = pytest.StashKey[str]()      # the unit a worker runs
PEAK = pytest.StashKey["TreePeak"]()  # the running unit's peak watch (`--record-times`)
CLEAR_REFS = Path("/proc/self/clear_refs")
CORPUS_REQUIREMENTS = Path(__file__).with_name("requirements-corpus.txt")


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
def primcheck_replays():
    def read(args):
        return disk_cache.payload("primcheck-replays", "tests.primcheck_replay:build_replays", args)
    return read


def pytest_addoption(parser):
    parser.addoption("--record-times", metavar="LOG",
                     help="append each report's seconds and memory readings to LOG as the run goes; at its end, "
                          "rewrite the file_times.json and file_memory.json rows of the units it ran without a failure")
    record_reads.addoption(parser)
    parser.addoption("--record-only", choices=("times", "memory"),
                     help="with --record-times, rewrite only this table")
    parser.addoption("--memory-budget", type=float, metavar="GiB",
                     help="loadfile test-worker memory budget in GiB "
                          "(Linux default: MemTotal or the cgroup cap, minus 1.5 GiB; required elsewhere)")


def check_core_built() -> None:
    """The suite needs the verified core: without it every position read is TOP and derived exponents differ from
    execution. Tests of the conservative path switch the core off in-process."""
    if not core.available():
        raise pytest.UsageError(f"the verified core is not built ({core.LIBRARY}): run python tools/build_core.py")


def pytest_configure(config):
    record_reads.configure(config)
    check_core_built()
    budget = config.getoption("memory_budget")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise pytest.UsageError("--memory-budget needs a positive, finite number of GiB")
    if budget is None and sys.platform != "linux" and config.getoption("dist", None) == "loadfile":
        raise pytest.UsageError("--dist loadfile off Linux needs --memory-budget GiB (no MemTotal default)")
    if config.getoption("record_reads") and (partial := [flag for flag, dest in schedule.PARTIAL_RUN_OPTIONS
                                                        if getattr(config.option, dest, None)]):
        raise pytest.UsageError(f"--record-reads records the whole suite: not with {', '.join(partial)}")
    if config.getoption("record_reads") and config.getoption("numprocesses", None):
        raise pytest.UsageError("--record-reads runs each test file in a process of its own: not with -n")
    config.stash[FREEZING] = gc.get_freeze_count() == 0     # a caller's own freeze (an outer run's) is left alone
    for line in ("corpus: needs tests/requirements-corpus.txt (aborts when missing)",
                 "torch_threads(count): run the test (or module) with this many torch intra-op threads"):
        config.addinivalue_line("markers", line)
    if hasattr(config, "workerinput"):
        config.stash[disk_cache.RUN_NONCE] = config.workerinput["run_nonce"]
    else:
        config.stash[disk_cache.RUN_NONCE] = uuid.uuid4().hex
        if config.getoption("record_times"):     # under xdist only the controller sees every report
            recorder = schedule.RecordTimes(config.getoption("record_times"), config.getoption("record_only"))
            config.pluginmanager.register(recorder, "record times")
    if not record_reads.recording(config):    # (an entry carries no stamp: a recording's test file reads what it derives)
        derive_cache.install(config.stash[disk_cache.RUN_NONCE])


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """A unit's first item reports its worker's `tree_gib` (`schedule.START_GIB`, the live memory `Budgeted` gates on);
    under `--record-times` on Linux it also starts watching the tree's peak (`TreePeak`)."""
    config = item.config
    unit = unit_of(item.nodeid)
    if config.stash.get(UNIT, None) != unit:
        config.stash[UNIT] = unit
        if config.getoption("record_times") and sys.platform == "linux":
            config.stash[PEAK] = TreePeak()
        item.user_properties.append((schedule.START_GIB, tree_gib()))
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    """After a module's last item, once its fixtures are released: `module_boundary` (freezing the survivors spares
    later collections walking them: ~9 % of a derivation-heavy file's time). Then a unit's last item reports the
    worker's `tree_gib` (`schedule.END_GIB`) and, under `--record-times`, its peak."""
    try:
        return (yield)
    finally:
        if nextitem is None or nextitem.module is not item.module:
            module_boundary(item.config)
        if nextitem is None or unit_of(nextitem.nodeid) != unit_of(item.nodeid):
            item.user_properties.append((schedule.END_GIB, tree_gib()))
            if PEAK in item.config.stash:
                item.user_properties.append((schedule.PEAK_GIB, item.config.stash[PEAK].stop()))
                del item.config.stash[PEAK]


OWN = ("RssAnon", "RssShmem")     # a process's own pages in /proc/<pid>/status: file pages are page cache
SMAPS = Path("/proc/self/smaps_rollup")


def tree_gib() -> float:
    """The memory this process's tree holds of its own, live (Linux): this process's `OWN` pages plus the pages each
    running descendant wrote and maps alone (`descendants_gib`). Elsewhere: this process's RSS plus the descendants'
    USS."""
    if sys.platform == "linux":
        return sum(status_gib("self")[field] for field in OWN) + descendants_gib()[0]
    tree = psutil.Process()
    total = tree.memory_info().rss
    for child in tree.children(recursive=True):
        try:
            total += child.memory_full_info().uss
        except psutil.NoSuchProcess:     # it ended since the listing
            continue
    return total / 2**30


class TreePeak:
    """An estimate of the peak of `tree_gib` over a unit (Linux), sampled every `INTERVAL` s: this process's peak (its
    sampled `OWN` pages, or its VmHWM, reset at the start, less the most file pages sampled), plus the largest sum of
    its live descendants' own pages, plus a reaped descendant's peak RSS (`RUSAGE_CHILDREN`) above the largest sampled
    descendant's VmHWM (one that peaked after its last sample, or lived between two) when it rose above this process's
    VmHWM (a fork's RSS before its exec copies this process's), the earlier units' reaped peak and, once a descendant
    alive at the start ended, this process's VmHWM before the start (which a fork's peak carries). Over-counts: peaks
    that did not coincide, file pages this process maps and drops between samples, an unsampled descendant's file pages
    and an unsampled fork's copy of this process. Under-counts: an own peak while fewer file pages were mapped than the
    most sampled, unsampled descendants beyond the largest or below those peaks, descendants not reaped in the unit;
    pages no process maps (tmpfs files); descendants' shared memory. None when VmHWM did not reset."""
    INTERVAL = 0.2      # smaps_rollup walks a child's page tables: ~75 ms for a Lean process's 7.5 GiB

    def __init__(self):
        import resource     # POSIX only: Linux reports this
        self.resource = resource
        self.before = status_gib("self")["VmHWM"]
        self.alive = {child.pid for child in psutil.Process().children(recursive=True)}
        self.reset = reset_peak()
        self.ended = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20     # ru_maxrss is in KiB
        self.own = self.files = self.held = self.sampled = 0.0
        self.failed = None
        self._sample()      # the file pages mapped at the reset, which VmHWM counts
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _watch(self):
        try:
            while not self.done.wait(self.INTERVAL):
                self._sample()
        except Exception as error:      # raised by `stop`
            self.failed = error

    def _sample(self):
        status = status_gib("self")
        self.own = max(self.own, sum(status[field] for field in OWN))
        self.files = max(self.files, status["RssFile"])
        held, largest = descendants_gib()
        self.held = max(self.held, held)
        self.sampled = max(self.sampled, largest)

    def stop(self) -> float | None:
        self.done.set()
        self.thread.join()
        if self.failed is not None:
            raise self.failed
        self._sample()
        ended = self.resource.getrusage(self.resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        hwm = status_gib("self")["VmHWM"]
        ended_since = self.alive - {child.pid for child in psutil.Process().children(recursive=True)}
        floor = max(self.ended, self.sampled, hwm, self.before if ended_since else 0.0)
        reaped = ended - self.sampled if ended > floor else 0.0
        return max(self.own, hwm - self.files) + self.held + reaped if self.reset else None


def descendants_gib() -> tuple[float, float]:
    """The pages this process's live descendants wrote and map alone (smaps_rollup's Private_Dirty: a fork's pages it
    still shares with this process are this process's, file pages are cache), summed, and the largest of their VmHWM.
    A zombie (no memory left) counts nothing."""
    if not SMAPS.exists():
        raise RuntimeError("/proc/<pid>/smaps_rollup needs Linux 4.14")
    total = largest = 0.0
    for child in psutil.Process().children(recursive=True):
        try:
            status = status_gib(child.pid)
            if "VmHWM" not in status:     # a zombie
                continue
            rollup = Path(f"/proc/{child.pid}/smaps_rollup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):     # it ended since the listing
            continue
        total += sum(int(line.split()[1]) for line in rollup if line.startswith("Private_Dirty:")) / 2**20
        largest = max(largest, status["VmHWM"])
    return total, largest


def reset_peak():
    """Reset this process's peak RSS (VmHWM) to its current RSS; whether that worked."""
    try:
        CLEAR_REFS.write_text("5")
    except OSError:
        return False
    return True


CGROUP_LIMITS = {"memory": ("/sys/fs/cgroup/memory", "memory.limit_in_bytes"), "": ("/sys/fs/cgroup", "memory.max")}


def proc_gib(path, field):
    with open(path) as lines:
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith(field))


def status_gib(pid) -> dict[str, float]:
    """/proc/<pid>/status's sizes, in GiB."""
    with open(f"/proc/{pid}/status") as lines:
        return {key: int(value.split()[0]) / 2**20 for key, value in (line.split(":", 1) for line in lines)
                if value.strip().endswith(" kB")}


def memory_gib() -> float:
    """MemTotal, or less when this process's memory cgroup or one above it is capped (v1 or v2)."""
    limits = [proc_gib("/proc/meminfo", "MemTotal:")]
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        root, name = CGROUP_LIMITS.get(controllers, (None, None))
        for group in (Path(path), *Path(path).parents) if root else ():
            found = Path(root, group.relative_to("/"), name)
            value = found.read_text().strip() if found.exists() else "max"
            if value != "max":
                limits.append(int(value) / 2**30)
    return min(limits)


def pytest_unconfigure(config):
    if config.stash.get(FREEZING, False):
        gc.unfreeze()       # `module_boundary`'s freezes end with the run
    if not hasattr(config, "workerinput") and "DISK_CACHE_ROOT" in os.environ:   # a root that outlives the run
        shutil.rmtree(disk_cache.cache_root(config) / "derive_cache" / config.stash[disk_cache.RUN_NONCE],
                      ignore_errors=True)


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


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """`schedule.Budgeted` under `--dist loadfile` (default budget: `memory_gib` less `schedule.MARGIN_GIB`)."""
    if config.getvalue("dist") != "loadfile":
        return None
    budget = config.getvalue("memory_budget")
    if budget is None:
        budget = memory_gib() - schedule.MARGIN_GIB
    scheduler = schedule.Budgeted(config, log, budget=budget, times=schedule.read(schedule.FILE_TIMES),
                                  memory=schedule.read(schedule.FILE_MEMORY))
    config.pluginmanager.register(scheduler, "budgeted scheduler")
    return scheduler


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
    unpeaked = terminalreporter.config.stash.get(schedule.UNPEAKED, None)
    if unpeaked is not None:
        terminalreporter.write_line(f"--memory-budget: collected units without a memory row (counted at the "
                                    f"largest rows) = {unpeaked}")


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
    """Where the processes of this run share `tests.disk_cache` entries (`disk_cache.cache_root`; an entry's stamp
    says which repository files it depends on, so a ``DISK_CACHE_ROOT`` directory may outlive the run)."""
    if disk_cache.ROOT is None:
        disk_cache.ROOT = disk_cache.cache_root(pytestconfig)


def release_freed_memory():
    """Give glibc's freed-but-unreturned heap pages back to the OS (no-op elsewhere). A worker's RSS otherwise only
    grows over its files: after a module the live objects are the same, but the heap keeps ~3x as many pages."""
    if sys.platform == "linux" and platform.libc_ver()[0] == "glibc":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(autouse=True)
def markers_restored():
    """The `multiplier` markers' process-global values (`Traced.set_multipliers`) as a test found them after it."""
    from tensor_engine import frontend
    saved = dict(frontend._MULTIPLIERS)
    yield
    frontend._MULTIPLIERS.clear()
    frontend._MULTIPLIERS.update(saved)


@pytest.fixture
def isolated_markers(markers_restored):
    """The marker values empty for a test."""
    from tensor_engine import frontend
    frontend._MULTIPLIERS.clear()
