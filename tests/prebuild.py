"""The run's shared disk-cache builds (`tests.disk_cache`). A test reads one only by requesting its fixture
(`shared_build`; through a fixture of its own counts), and `require` fails any other read, so the declaration is
complete. From it the run finds the readers among its items: their build starts in the background as soon as the run
is known to select one, so it overlaps the other files (`Prebuild`); conftest hands their files out last under xdist
and puts them in one `--shard` unit. Readers keep going through the entries' locks: one that arrives first waits for
this build (or builds itself if it failed: a failure there is the reader's failure)."""
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests import disk_cache

BUILDS: dict[str, str] = {}     # fixture name -> "module:function" that builds (or reads) every entry of the build
READERS = pytest.StashKey[dict]()   # the run's readers ({build: node ids}): the controller's, or a serial run's
_reading: frozenset | None = None   # the builds the running test requests; None: not a test run (a builder, a tool)


def shared_build(builder: str):
    """Decorates a function into the session fixture declaring a shared build, which ``builder`` builds or reads."""
    def declare(function):
        assert BUILDS.setdefault(function.__name__, builder) == builder, f"two builders for {function.__name__}"
        return pytest.fixture(scope="session")(function)
    return declare


def require(name: str) -> None:
    """Raise unless the running test requests the fixture ``name``; outside a test run (a builder's process, a tool)
    every read is allowed."""
    if _reading is not None and name not in _reading:
        raise RuntimeError(f"the shared build {name!r} is read only by a test that requests its fixture: the run "
                           "schedules its readers by that declaration")


def guard() -> None:
    """This process is a test run's: from now on only a test that requests a shared build's fixture reads it."""
    global _reading
    if _reading is None:
        _reading = frozenset()


@contextlib.contextmanager
def running(item):
    """Around ``item``'s setup, call and teardown: `require` lets it read the builds it requests."""
    global _reading
    outer, _reading = _reading, frozenset(builds_of(item))
    try:
        yield
    finally:
        _reading = outer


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


def published(config, worker: str) -> Path:
    """Where the xdist worker ``worker`` leaves its collection's readers for the controller."""
    return run_root(config) / f"readers-{worker}.json"


class Prebuild:
    """Plugin of every process of a run that runs tests. An xdist worker publishes its collection's readers before it
    reports the collection; the controller (or a serial run) keeps them in ``config.stash[READERS]``, starts the
    builds of the selected readers in one background process, and stops it (with every process it started) when the
    run ends."""

    def __init__(self, config):
        self.config = config
        self.process = None
        self.log = None

    def start(self, builds, alongside: bool) -> None:
        """``alongside``: other files run meanwhile, so the build's process pool takes half the cores, not all."""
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
        workers = max(1, disk_cache.cores() // 2) if alongside else disk_cache.cores()
        with os.fdopen(log, "wb") as out:
            self.process = subprocess.Popen(
                [sys.executable, "-c", script], cwd=disk_cache.REPO, stdin=subprocess.PIPE, stdout=out,
                stderr=subprocess.STDOUT, env=disk_cache.child_env(DISK_CACHE_ROOT=str(root),
                                                                   CORPUS_BUILD_WORKERS=str(workers)), **group)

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
        """Every worker's readers, which must agree (as xdist requires of their collections), before the first
        assignment (`LongestScopeFirst` reads them)."""
        found = json.loads(published(self.config, node.workerinput["workerid"]).read_text())
        assert self.config.stash.setdefault(READERS, found) == found, "the workers' collections declare other readers"
        files = {nodeid.split("::", 1)[0] for nodeids in found.values() for nodeid in nodeids}
        self.start(found, alongside=any(nodeid.split("::", 1)[0] not in files for nodeid in ids))

    @pytest.hookimpl(tryfirst=True)     # a worker publishes before xdist reports its collection
    def pytest_collection_finish(self, session):
        found = readers(session.items)
        if hasattr(self.config, "workerinput"):
            published(self.config, self.config.workerinput["workerid"]).write_text(json.dumps(found))
            return
        self.config.stash[READERS] = found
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
