"""The run's shared disk-cache builds (`tests.disk_cache`), started in the background as soon as the run is known to
select a test file that reads them, so they overlap the other files. Readers keep going through the entries' locks: one
that arrives first waits for this build (or builds itself if it failed: a failure there is the reader's failure)."""
import contextlib
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests import disk_cache

# what the run's background process does: build (or read) every entry the shared-build files read
SCRIPT = "from tests import rulecheck_differential_shared as shared\nshared.prebuild()\n"

# runs first: the build lives no longer than the run that started it. Its stdin is a pipe from the run, which ends
# when the run does, however it ends (SIGKILL included); it then kills its process group: itself and all it started.
WATCHDOG = """
import os, subprocess, sys, threading


def _end_with_the_run():
    sys.stdin.buffer.read()
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(os.getpid())], capture_output=True)
    else:
        os.killpg(0, 9)


threading.Thread(target=_end_with_the_run, daemon=True).start()
"""


def cache_root(config) -> Path:
    """Where the processes of a run share entries: ``DISK_CACHE_ROOT``, else the run's base temp (an xdist worker's
    parent)."""
    if "DISK_CACHE_ROOT" in os.environ:
        return Path(os.environ["DISK_CACHE_ROOT"]).resolve()
    base = config._tmp_path_factory.getbasetemp()
    return base.parent if hasattr(config, "workerinput") else base


class Prebuild:
    """Plugin of the run's controller (or a serial run): starts `SCRIPT` once a selected node id is in ``files``; stops
    it (and every process it started) when the run ends."""

    def __init__(self, config, files):
        self.config = config
        self.files = files
        self.process = None
        self.log = None

    def start(self, nodeids, alongside: bool) -> None:
        """``alongside``: other files run meanwhile, so the build's process pool takes half the cores, not all."""
        if self.process is not None or not any(nodeid.split("::", 1)[0] in self.files for nodeid in nodeids):
            return
        root = cache_root(self.config)
        root.mkdir(parents=True, exist_ok=True)
        log, self.log = tempfile.mkstemp(prefix="prebuild-", suffix=".log", dir=root)
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        workers = max(1, disk_cache.cores() // 2) if alongside else disk_cache.cores()
        with os.fdopen(log, "wb") as out:
            self.process = subprocess.Popen(
                [sys.executable, "-c", WATCHDOG + SCRIPT], cwd=disk_cache.REPO, stdin=subprocess.PIPE, stdout=out,
                stderr=subprocess.STDOUT, env=disk_cache.child_env(DISK_CACHE_ROOT=str(root),
                                                                   CORPUS_BUILD_WORKERS=str(workers)), **group)

    def stop(self) -> None:
        """Kill the build if it still runs, with the processes it started, and remove the entries it left half
        written (`tests.disk_cache`'s temporary files: the run's readers are done)."""
        if self.process is None:
            return
        if self.process.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
            else:
                with contextlib.suppress(ProcessLookupError):       # it ended meanwhile
                    os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
            for temp in (cache_root(self.config) / "disk_cache").glob("tmp*"):
                temp.unlink(missing_ok=True)
        self.process.stdin.close()

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.start(ids, alongside=any(nodeid.split("::", 1)[0] not in self.files for nodeid in ids))

    def pytest_collection_finish(self, session):
        self.start([item.nodeid for item in session.items], alongside=False)    # serial: its tests take one core

    @pytest.hookimpl(trylast=True)
    def pytest_terminal_summary(self, terminalreporter):
        if self.process is None or self.process.poll() in (None, 0):
            return
        terminalreporter.write_sep("=", "background shared build failed", red=True)
        terminalreporter.write_line(Path(self.log).read_text(errors="replace")[-4000:])
        terminalreporter.write_line(f"WARNING: the background shared build failed (log: {self.log}); its readers "
                                    "built the entries themselves", yellow=True, bold=True)

    def pytest_unconfigure(self, config):
        self.stop()
