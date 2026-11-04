"""The run's shared disk-cache builds (`tests.disk_cache`), started in the background as soon as the run is known to
select a test file that reads them, so they overlap the other files. Readers keep going through the entries' locks: one
that arrives first waits for this build (or builds itself if it failed: a failure there is the reader's failure)."""
import contextlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests import disk_cache

# what the run's background process does: build (or read) every entry the shared-build files read
SCRIPT = "from tests import rulecheck_differential_shared as shared\nshared.prebuild()\n"


def cache_root(config) -> Path:
    """Where the processes of a run share entries: ``DISK_CACHE_ROOT``, else the run's base temp (an xdist worker's
    parent)."""
    if "DISK_CACHE_ROOT" in os.environ:
        return Path(os.environ["DISK_CACHE_ROOT"]).resolve()
    base = config._tmp_path_factory.getbasetemp()
    return base.parent if hasattr(config, "workerinput") else base


class Prebuild:
    """Plugin of the run's controller (or a serial run): starts `SCRIPT` once a selected node id is in ``files``, with
    half the cores for its process pool; stops it (and every process it started) when the run ends."""

    def __init__(self, config, files):
        self.config = config
        self.files = files
        self.process = None
        self.log = None

    def start(self, nodeids) -> None:
        if self.process is not None or not any(nodeid.split("::", 1)[0] in self.files for nodeid in nodeids):
            return
        root = cache_root(self.config)
        root.mkdir(parents=True, exist_ok=True)
        self.log = root / "prebuild.log"
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        python_path = os.pathsep.join([str(disk_cache.REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        with open(self.log, "wb") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-c", SCRIPT], cwd=disk_cache.REPO, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": python_path, "DISK_CACHE_ROOT": str(root),
                     "CORPUS_BUILD_WORKERS": str(max(1, cores // 2))}, **group)

    def stop(self) -> None:
        """Kill the build if it still runs, with the processes it started."""
        if self.process is None or self.process.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
        else:
            with contextlib.suppress(ProcessLookupError):       # it ended meanwhile
                os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.start(ids)

    def pytest_collection_finish(self, session):
        self.start(item.nodeid for item in session.items)

    def pytest_terminal_summary(self, terminalreporter):
        if self.process is not None and self.process.poll() not in (None, 0):
            terminalreporter.write_sep("=", "background shared build failed (a reader builds it itself)", red=True)
            terminalreporter.write_line(self.log.read_text(errors="replace")[-4000:])

    def pytest_unconfigure(self, config):
        self.stop()
