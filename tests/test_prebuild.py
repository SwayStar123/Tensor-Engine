"""`tests/prebuild.py`: the run's background build makes the entry its readers read (one per run), a failed one leaves
the build to the reader and is reported, and stopping it kills every process it started."""
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import ROOT
from tests.prebuild import Prebuild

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
READER = BUILD + """import time

def test_read():
    if os.environ['PROBE_WAIT']:
        while not Path(os.environ['PROBE_OUT'], 'prebuild').exists():     # the background build made the entry
            time.sleep(0.1)
    Path(os.environ['PROBE_OUT'], os.environ['PYTEST_XDIST_WORKER']).write_bytes(probe())
"""


@pytest.mark.parametrize("script", [PREBUILT, 'raise SystemExit("boom")'], ids=["builds", "fails"])
def test_the_background_build_is_the_entry_the_workers_read(tmp_path, script):
    suite = tmp_path / "t"
    suite.mkdir()
    for name in ("test_reader.py", "test_other_reader.py"):
        (suite / name).write_text(READER)
    (tmp_path / "source.py").write_text("keyed")
    out = tmp_path / "out"
    out.mkdir()
    env = {key: value for key, value in os.environ.items() if key != "DISK_CACHE_ROOT"}
    env.update(PYTHONPATH=str(ROOT), PYTEST_ADDOPTS="", PREBUILD_SCRIPT=script, PROBE_OUT=str(out),
               PROBE_SOURCE=str(tmp_path / "source.py"),
               PROBE_WAIT="1" if script == PREBUILT else "")
    done = subprocess.run([sys.executable, "-c", DRIVER, str(suite), "--rootdir", str(tmp_path), "-p", "tests.conftest",
                           "-p", "no:cacheprovider", "--import-mode=importlib", "-n", "2", "--dist", "loadfile",
                           "--basetemp", str(tmp_path / "base")],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    entries = list((tmp_path / "base" / "disk_cache").glob("probe-*.bin"))
    read = {path.name: path.read_bytes() for path in out.iterdir()}
    assert len(entries) == 1 and {"gw0", "gw1"} <= set(read) and len(set(read.values())) == 1
    assert ("prebuild" in read) == (script == PREBUILT)
    assert ("background shared build failed" in done.stdout and "boom" in done.stdout) == (script != PREBUILT)


def test_no_background_build_without_a_selected_reader(tmp_path):
    prebuild = Prebuild(SimpleNamespace(), frozenset({"tests/reader.py"}))
    prebuild.start(["tests/other.py::test_a", "tests/reader_too.py::test_b"])
    assert prebuild.process is None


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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process group from /proc")
def test_stopping_kills_the_build_and_the_processes_it_started(tmp_path, monkeypatch):
    monkeypatch.setenv("DISK_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr("tests.prebuild.SCRIPT", "import subprocess, sys, time\n"
                        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\ntime.sleep(600)\n")
    prebuild = Prebuild(SimpleNamespace(), frozenset({"tests/reader.py"}))
    prebuild.start(["tests/reader.py::test_a"])
    group = prebuild.process.pid
    deadline = time.time() + 60
    while _alive(group) < 2:
        assert time.time() < deadline, "the build did not start its child"
        time.sleep(0.1)
    prebuild.stop()
    assert prebuild.process.returncode is not None
    deadline = time.time() + 10
    while _alive(group):
        assert time.time() < deadline, "a process the build started survived"
        time.sleep(0.1)
