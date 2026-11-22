"""The run's shared disk-cache builds (`tests.disk_cache`), each declared by a fixture (`shared_build`): in a test run,
only a test requesting it (directly or through its fixtures) reads its entries. The run starts selected builds in the
background unless they build on demand. Conftest hands their files out last and keeps them in one `--shard` unit."""
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

import pytest

from tests import disk_cache
from tests.child_process import REPO, child_env, cores


def file_of(nodeid):
    """The test file of a node id."""
    return nodeid.split("::", 1)[0]


BUILDS: dict[str, str] = {}     # fixture name -> "module:function" that builds (or reads) every entry of the build
ON_DEMAND: set[str] = set()
READERS = pytest.StashKey[dict]()   # the xdist controller's readers ({build: node ids}), from its workers


def shared_build(builder: str, entries: tuple[str, ...], *, on_demand=False):
    """Decorates a function into the session fixture declaring a shared build: ``builder`` builds (or reads) its
    `tests.disk_cache` ``entries``, which a test reads only by requesting the fixture (`disk_cache.payload` checks).
    An on-demand build takes arguments from its readers and runs only when they request an entry."""
    def declare(function):
        name = function.__name__
        assert BUILDS.setdefault(name, builder) == builder, f"two builders for {name}"
        if on_demand:
            ON_DEMAND.add(name)
        for entry in entries:
            assert disk_cache.DECLARED.setdefault(entry, name) == name, f"two builds declare the entry {entry}"
        return pytest.fixture(scope="session")(function)
    return declare


@shared_build("tests.derivation_grid:build_default_case", ("derivation-grid-default",), on_demand=True)
def default_derivation_case():
    """The reader of the default grid cases (`derivation_grid.default_case`) the golden, claims, rule-findings and
    grid tests share."""
    from tests.derivation_grid import default_case
    return default_case


@shared_build("tests.understate_calibration:build_run", ("understate-run",), on_demand=True)
def confirmation_measurements(request):
    from tests.understate_calibration import measure_runs
    root = run_root(request.config)
    total = cores()
    other_files = len({item.path for item in request.session.items}) - 1
    worker = getattr(request.config, "workerinput", None)

    def budget():
        if worker is None or not other_files:
            return total
        # Reserve each live sibling's xdist CPU share until it exits.
        live = sum(1 for _ in root.glob("readers-*.json"))  # test-select: live workers of this run
        siblings = min(other_files, max(0, live - 1))
        share = max(1, total // worker["workercount"])
        return max(1, total - siblings * share)

    return partial(measure_runs, cpu_budget=budget, root=root)


def guard() -> None:
    """This process is a test run's: from now on an entry is read only by a test that requests its build."""
    if disk_cache.reading is None:
        disk_cache.reading = frozenset()


@contextlib.contextmanager
def running(item):
    """Around ``item``'s setup, call and teardown: it reads the entries of the builds it requests."""
    outer, disk_cache.reading = disk_cache.reading, frozenset(builds_of(item))
    try:
        yield
    finally:
        disk_cache.reading = outer


def builds_of(item) -> set[str]:
    """The shared builds ``item`` requests, directly or through its fixtures (their closure)."""
    return BUILDS.keys() & set(getattr(item, "fixturenames", ()))


def readers(items) -> dict[str, list[str]]:
    """The node ids of ``items`` per shared build they request (only builds with a reader)."""
    found: dict = {}
    for item in items:
        for build in sorted(builds_of(item)):
            found.setdefault(build, []).append(item.nodeid)
    return found


def run_root(config) -> Path:
    """The run's base temp (an xdist worker's parent)."""
    base = config._tmp_path_factory.getbasetemp()
    return base.parent if hasattr(config, "workerinput") else base


def cache_root(config) -> Path:
    """Where the processes of a run share entries: ``DISK_CACHE_ROOT``, else `run_root`."""
    if "DISK_CACHE_ROOT" in os.environ:
        return Path(os.environ["DISK_CACHE_ROOT"]).resolve()
    return run_root(config)


def published(config, worker: str, what: str = "readers") -> Path:
    """Where the xdist worker ``worker`` leaves ``what`` of its collection (its readers, its time classes) for the
    controller."""
    return run_root(config) / f"{what}-{worker}.json"


class Prebuild:
    """Plugin of a run's processes. A worker publishes its readers before it reports its collection; the controller
    (or a serial run) starts the selected readers' builds in one background process and stops it with the run."""

    def __init__(self, config):
        self.config = config
        self.process = None
        self.log = None

    def start(self, builds, alongside: bool) -> None:
        """``alongside``: other files run meanwhile, so the build's process pool takes half the cores, not all."""
        builds = set(builds) - ON_DEMAND
        if self.process is not None or not builds:
            return
        root = cache_root(self.config)
        root.mkdir(parents=True, exist_ok=True)
        log, path = tempfile.mkstemp(prefix="prebuild-", suffix=".log", dir=root)
        self.log = Path(path)
        script = "import importlib, tests.prebuild_watchdog\n" + "".join(
            f"importlib.import_module({module!r}).{function}()\n"
            for module, function in (BUILDS[build].split(":") for build in sorted(builds)))
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        workers = max(1, cores() // 2) if alongside else cores()
        with os.fdopen(log, "wb") as out:
            self.process = subprocess.Popen(  # test-select: tests.prebuild_watchdog, the builders
                [sys.executable, "-c", script], cwd=REPO, stdin=subprocess.PIPE, stdout=out,
                stderr=subprocess.STDOUT, env=child_env(DISK_CACHE_ROOT=str(root), CORPUS_BUILD_WORKERS=str(workers)),
                **group)

    def stop(self) -> None:
        """Kill the build if it still runs, with the processes it started, and remove the entries it left half
        written (`tests.disk_cache`'s temporary files: the run's readers are done; not in a ``DISK_CACHE_ROOT``, which
        another run may share)."""
        if self.process is None:
            return
        if self.process.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
            else:
                with contextlib.suppress(ProcessLookupError):       # it ended meanwhile
                    os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
            if "DISK_CACHE_ROOT" not in os.environ:
                for temp in (cache_root(self.config) / "disk_cache").glob("tmp*"):  # test-select: cache entries
                    temp.unlink(missing_ok=True)
        self.process.stdin.close()         # the pipe `tests.prebuild_watchdog` watches: nothing is left to end

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        """Every worker's readers (they must agree), kept for `LongestScopeFirst`'s first assignment."""
        found = json.loads(published(self.config, node.workerinput["workerid"]).read_text())
        assert self.config.stash.setdefault(READERS, found) == found, "the workers' collections declare other readers"
        files = {file_of(nodeid) for nodeids in found.values() for nodeid in nodeids}
        self.start(found, alongside=any(file_of(nodeid) not in files for nodeid in ids))

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        # Once collected, READERS holds the data. The files track which workers can still take CPU time.
        published(self.config, node.workerinput["workerid"]).unlink(missing_ok=True)

    @pytest.hookimpl(tryfirst=True)     # a worker publishes before xdist reports its collection
    def pytest_collection_finish(self, session):
        found = readers(session.items)
        if hasattr(self.config, "workerinput"):
            published(self.config, self.config.workerinput["workerid"]).write_text(json.dumps(found))
            return
        self.start(found, alongside=False)    # serial: its tests take one core

    @pytest.hookimpl(trylast=True)
    def pytest_terminal_summary(self, terminalreporter):
        if self.process is None or self.process.poll() in (None, 0):
            return
        terminalreporter.write_sep("=", "background shared build failed", red=True)
        terminalreporter.write_line(self.log.read_text(errors="replace")[-4000:])
        terminalreporter.write_line(f"WARNING: the background shared build failed (log: {self.log}); its readers "
                                    "built the entries themselves", yellow=True, bold=True)

    def pytest_unconfigure(self, config):
        self.stop()
