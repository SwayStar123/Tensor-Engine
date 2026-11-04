"""`tests/prebuild.py`: the run's background build makes the entry its readers read (one per run), in a serial run and
under xdist; a failed one leaves the build to the readers and is reported; a run that selects no reader (another shard,
`--collect-only`) starts none; and the build ends with the run, however the run ends."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import tests.prebuild
from tests.conftest import (FILE_TIMES, ROOT, SHARED_BUILD, SHARED_BUILD_UNIT, assign_shards, file_weights,
                            shard_units, suite_files)

DRIVER = """
import os, sys
import pytest
import tests.conftest as conftest
import tests.prebuild as prebuild
conftest.SHARED_BUILD = frozenset({"t/test_reader.py", "t/test_other_reader.py"})
prebuild.SCRIPT = os.environ["PREBUILD_SCRIPT"]
sys.exit(pytest.main(sys.argv[1:]))
"""
BUILD = ("import os\nfrom pathlib import Path\nfrom tests import disk_cache\n"
         "def probe():\n"
         "    return bytes(disk_cache.payload('probe', 'os:urandom', (16,), [Path(os.environ['PROBE_SOURCE'])]))\n")
PREBUILT = BUILD + "Path(os.environ['PROBE_OUT'], 'prebuild').write_bytes(probe())\n"
FAILING = 'raise SystemExit("boom")'
READER = BUILD + """import time

def test_read():
    if os.environ['PROBE_WAIT'] == 'built':
        while not Path(os.environ['PROBE_OUT'], 'prebuild').exists():     # the background build made the entry
            time.sleep(0.1)
        time.sleep(2)                       # and ends well before the run does: a success, not reported
    if os.environ['PROBE_WAIT'] == 'failed':        # the background build ended before the run does
        while not any('boom' in log.read_text() for log in Path(os.environ['PROBE_BASE']).glob('prebuild-*.log')):
            time.sleep(0.1)
        time.sleep(1)
    Path(os.environ['PROBE_OUT'], os.environ.get('PYTEST_XDIST_WORKER', 'serial')).write_bytes(probe())
"""


def _run(tmp_path, script, reader, *args, **popen):
    """The two-reader suite under the driver, with ``script`` as the background build."""
    suite = tmp_path / "t"
    suite.mkdir()
    for name in ("test_reader.py", "test_other_reader.py"):
        (suite / name).write_text(reader)
    (tmp_path / "source.py").write_text("keyed")
    out = tmp_path / "out"
    out.mkdir()
    env = {key: value for key, value in os.environ.items()       # not this run's cache, nor its xdist worker's name
           if key != "DISK_CACHE_ROOT" and not key.startswith("PYTEST_XDIST")}
    env.update(PYTHONPATH=str(ROOT), PYTEST_ADDOPTS="", PREBUILD_SCRIPT=script, PROBE_OUT=str(out),
               PROBE_SOURCE=str(tmp_path / "source.py"), PROBE_BASE=str(tmp_path / "base"),
               PROBE_WAIT={PREBUILT: "built", FAILING: "failed"}.get(script, ""))
    command = [sys.executable, "-c", DRIVER, str(suite), "--rootdir", str(tmp_path), "-p", "tests.conftest",
               "-p", "no:cacheprovider", "--import-mode=importlib", "--basetemp", str(tmp_path / "base"), *args]
    return subprocess.Popen(command, cwd=tmp_path, env=env, **popen)


@pytest.mark.parametrize("script", [PREBUILT, FAILING], ids=["builds", "fails"])
@pytest.mark.parametrize("workers", [["-n", "2", "--dist", "loadfile"], ["-p", "no:xdist"]], ids=["xdist", "serial"])
def test_the_background_build_is_the_entry_the_readers_read(tmp_path, script, workers):
    run = _run(tmp_path, script, READER, *workers, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = run.communicate(timeout=300)[0]
    assert run.returncode == 0, output
    entries = list((tmp_path / "base" / "disk_cache").glob("probe-*.bin"))
    read = {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()}
    readers = {"gw0", "gw1"} if "-n" in workers else {"serial"}
    assert len(entries) == 1 and readers <= set(read) and len(set(read.values())) == 1
    assert ("prebuild" in read) == (script == PREBUILT)
    assert ("WARNING: the background shared build failed" in output) == ("boom" in output) == (script == FAILING)


class _NoTests:
    """Runs nothing; records whether the run started a background build (None: it has no `Prebuild`)."""
    started = None

    def pytest_runtestloop(self, session):
        return True

    def pytest_sessionfinish(self, session):
        prebuild = session.config.pluginmanager.get_plugin("prebuild")
        self.started = None if prebuild is None else prebuild.process is not None


def _started(tmp_path, monkeypatch, *args):
    monkeypatch.setattr(tests.prebuild, "SCRIPT", "")
    monkeypatch.setenv("DISK_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    probe = _NoTests()
    pytest.main(["-q", "-p", "no:xdist", "-p", "no:cacheprovider", "--basetemp", str(tmp_path / "base"), *args],
                plugins=[probe])
    return probe.started


def test_only_a_run_selecting_a_reader_starts_the_build_and_never_one_that_only_collects(tmp_path, monkeypatch):
    reader = str(ROOT / sorted(SHARED_BUILD)[0])
    other = str(ROOT / "tests/test_branch_coverage.py")
    assert _started(tmp_path, monkeypatch, other) is False
    assert _started(tmp_path, monkeypatch, reader) is True
    assert _started(tmp_path, monkeypatch, reader, "--collect-only") is None


def test_a_shard_without_the_shared_build_unit_starts_no_build(tmp_path, monkeypatch):
    count = 3
    shard_of = assign_shards(shard_units(file_weights(json.loads(FILE_TIMES.read_text()), suite_files())), count)
    other = next(file for file in sorted(shard_of) if file != SHARED_BUILD_UNIT
                 and shard_of[file] != shard_of[SHARED_BUILD_UNIT])
    files = [str(ROOT / sorted(SHARED_BUILD)[0]), str(ROOT / other)]
    assert _started(tmp_path, monkeypatch, *files, "--shard", f"{shard_of[other] + 1}/{count}") is False
    assert _started(tmp_path, monkeypatch, *files, "--shard", f"{shard_of[SHARED_BUILD_UNIT] + 1}/{count}") is True


def _alive(group: int) -> int:
    """The live (not zombie) processes of the process group (Linux `/proc`)."""
    count = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        count += fields[0] != "Z" and int(fields[2]) == group
    return count


def _wait(condition, seconds, why):
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, why
        time.sleep(0.1)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process group from /proc")
@pytest.mark.parametrize("how", ["stop", signal.SIGTERM, signal.SIGKILL], ids=["stop", "SIGTERM", "SIGKILL"])
def test_the_build_and_the_processes_it_started_end_with_the_run(tmp_path, monkeypatch, how):
    """Stopped at the run's end (`Prebuild.stop`), or the run killed: no process of the build's group survives."""
    script = ("import os, subprocess, sys, time\nfrom pathlib import Path\n"
              "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
              "Path(os.environ['PROBE_OUT'], 'group').write_text(str(os.getpgid(0)))\ntime.sleep(600)\n")
    marker = tmp_path / "out" / "group"
    if how == "stop":
        marker.parent.mkdir()
        monkeypatch.setenv("DISK_CACHE_ROOT", str(tmp_path))
        monkeypatch.setenv("PROBE_OUT", str(marker.parent))
        monkeypatch.setattr(tests.prebuild, "SCRIPT", script)
        prebuild = tests.prebuild.Prebuild(None, frozenset({"tests/reader.py"}))
        prebuild.start(["tests/reader.py::test_a"], alongside=False)
        _wait(lambda: marker.exists() and _alive(int(marker.read_text())) == 2, 60, "no build started")
        prebuild.stop()
    else:
        run = _run(tmp_path, script, "import time\n\ndef test_read():\n    time.sleep(600)\n", "-p", "no:xdist",
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _wait(lambda: marker.exists() and _alive(int(marker.read_text())) == 2, 120, "no build started")
        run.send_signal(how)
        run.wait(timeout=60)
    _wait(lambda: not _alive(int(marker.read_text())), 10, "a process of the build survived the run")
