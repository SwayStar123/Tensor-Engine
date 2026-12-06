"""`tests/prebuild.py`: a test declares a shared build by requesting its fixture, directly or through another fixture,
in any file; the run's background build then makes the entry its readers read (one per run), in a serial run and under
xdist; a failed one leaves the build to the readers and is reported; a run that selects no reader (another shard,
`--collect-only`) starts none; a read without the declaration fails; and the build ends with the run, however the run
ends."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import tests.prebuild
from tests import disk_cache
from tests.conftest import (FILE_TIMES, ROOT, SPLIT_SECONDS, TIME_CLASSES, class_rows, file_weights, shard_plan,
                            suite_files)
from tests.prebuild import readers

pytestmark = pytest.mark.on_change("tests/prebuild.py", "tests/disk_cache.py")

TRAIN = TIME_CLASSES - {"release"}     # a train's run: every class but the release tier
BUILDER = """import os, subprocess, sys, time
from pathlib import Path
from tests import disk_cache

def probe():
    return bytes(disk_cache.payload("probe", "os:urandom", (16,), [Path(os.environ["PROBE_SOURCE"])]))

def built():
    Path(os.environ["PROBE_OUT"], "prebuild").write_bytes(probe())

def fails():
    raise SystemExit("boom")

def sleeps():      # a child, then the group's id
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    Path(os.environ["PROBE_OUT"], "group").write_text(str(os.getpgid(0)))
    time.sleep(600)
"""
DECLARES = """import os
import pytest
from tests.prebuild import shared_build

@shared_build(os.environ.get("PROBE_BUILDER", "os:getpid"), ("probe",))
def probe_entry():
    "The probe's entry."

@pytest.fixture
def helper(probe_entry):
    "Reads the entry for its test."

@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_terminal_summary(terminalreporter):
    if os.environ.get("PROBE_WAIT") in {"built", "failed"}:
        prebuild = terminalreporter.config.pluginmanager.get_plugin("prebuild")
        prebuild.process.wait(timeout=30)
    return (yield)
"""
READER = """import os, time
from pathlib import Path
from probe_build import probe

def test_read(probe_entry):
    if os.environ['PROBE_WAIT'] == 'built':
        while not Path(os.environ['PROBE_OUT'], 'prebuild').exists():     # the background build made the entry
            time.sleep(0.1)
    if os.environ['PROBE_WAIT'] == 'failed':        # the background build logged its failure
        while not any('boom' in log.read_text() for log in Path(os.environ['PROBE_BASE']).glob('prebuild-*.log')):
            time.sleep(0.1)
    if os.environ['PROBE_WAIT'] == 'forever':
        time.sleep(600)
    Path(os.environ['PROBE_OUT'], os.environ.get('PYTEST_XDIST_WORKER', 'serial')).write_bytes(probe())
"""


def _suite(tmp_path, files) -> Path:
    """``files`` (name -> source) in ``tmp_path/t`` with the probe build declared (`DECLARES`) and its builder module
    importable (`BUILDER`)."""
    suite = tmp_path / "t"
    suite.mkdir()
    for name, source in {"conftest.py": DECLARES, **files}.items():
        (suite / name).write_text(source)
    (tmp_path / "probe_build.py").write_text(BUILDER)
    (tmp_path / "source.py").write_text("keyed")
    (tmp_path / "out").mkdir()
    return suite


def _run(tmp_path, builder, wait, *args, **popen):
    """Two readers, one through a helper fixture, under pytest, with ``builder`` as the background build."""
    suite = _suite(tmp_path, {"test_reader.py": READER,
                              "test_other_reader.py": READER.replace("(probe_entry)", "(helper)")})
    env = {key: value for key, value in os.environ.items()       # not this run's cache, nor its xdist worker's name
           if key != "DISK_CACHE_ROOT" and not key.startswith("PYTEST_XDIST")}
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT), str(tmp_path)]), PYTEST_ADDOPTS="", PROBE_OUT=str(tmp_path / "out"),
               PROBE_BUILDER=f"probe_build:{builder}", PROBE_SOURCE=str(tmp_path / "source.py"),
               PROBE_BASE=str(tmp_path / "base"), PROBE_WAIT=wait)
    command = [sys.executable, "-m", "pytest", str(suite), "--rootdir", str(tmp_path), "-p", "tests.conftest",
               "-p", "no:cacheprovider", "--import-mode=importlib", "--basetemp", str(tmp_path / "base"), *args]
    return subprocess.Popen(command, cwd=tmp_path, env=env, **popen)


@pytest.mark.parametrize("builder", ["built", "fails"])
@pytest.mark.parametrize("workers", [["-n", "2", "--dist", "loadfile"], ["-p", "no:xdist"]], ids=["xdist", "serial"])
def test_the_background_build_is_the_entry_the_readers_read(tmp_path, builder, workers):
    run = _run(tmp_path, builder, builder.replace("fails", "failed"), *workers, stdout=subprocess.PIPE,
               stderr=subprocess.STDOUT, text=True)
    output = run.communicate(timeout=300)[0]
    assert run.returncode == 0, output
    entries = list((tmp_path / "base" / "disk_cache").glob("probe-*.bin"))
    read = {path.name: path.read_bytes() for path in (tmp_path / "out").iterdir()}
    readers = {"gw0", "gw1"} if "-n" in workers else {"serial"}
    assert len(entries) == 1 and readers <= set(read) and len(set(read.values())) == 1
    assert ("prebuild" in read) == (builder == "built")
    assert ("WARNING: the background shared build failed" in output) == ("boom" in output) == (builder == "fails")


class _NoTests:
    """Runs nothing; records whether the run started a background build (None: it has no `Prebuild`)."""
    started = None

    def pytest_runtestloop(self, session):
        return True

    def pytest_sessionfinish(self, session):
        prebuild = session.config.pluginmanager.get_plugin("prebuild")
        self.started = None if prebuild is None else prebuild.process is not None


def _main(tmp_path, *args, plugins=()):
    """An in-process run of ``args`` (a temporary suite's files take ``-p tests.conftest``). Its suite's declaration
    stays in `BUILDS` (a later run may reuse its conftest module): no test of this run requests it."""
    return pytest.main(["-q", "-rA", "-p", "no:xdist", "-p", "no:cacheprovider", "--import-mode=importlib",
                        "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "base"), *args], plugins=plugins)


def _started(tmp_path, monkeypatch, *args):
    monkeypatch.setitem(tests.prebuild.BUILDS, "rulecheck_corpus", "os:getpid")    # a real reader builds nothing
    monkeypatch.setenv("DISK_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    probe = _NoTests()
    _main(tmp_path, *args, plugins=[probe])
    return probe.started


TESTS = {"test_direct.py": "def test_a(probe_entry):\n    pass\n",
         "test_helper.py": "def test_a(helper):\n    pass\n",
         "test_neither.py": "def test_a(tmp_path):\n    pass\n"}


def test_only_a_run_selecting_a_reader_starts_the_build_and_never_one_that_only_collects(tmp_path, monkeypatch):
    suite = _suite(tmp_path, TESTS)
    for name, started in (("test_neither.py", False), ("test_direct.py", True), ("test_helper.py", True)):
        assert _started(tmp_path, monkeypatch, "-p", "tests.conftest", str(suite / name)) is started, name
    assert _started(tmp_path, monkeypatch, "-p", "tests.conftest", str(suite), "--collect-only") is None


class _Items:
    def pytest_collection_finish(self, session):
        self.items = list(session.items)


def test_a_shard_without_the_shared_build_unit_starts_no_build(tmp_path, monkeypatch):
    """The real reader files of `rulecheck_corpus`, found by their declaration (all of them: the unit is read off the
    collection), and unsplit files of other shards, the run collecting the same files as the plan."""
    times, count = json.loads(FILE_TIMES.read_text()), 3
    weights = file_weights(class_rows(times, TRAIN), suite_files())
    reading_files = sorted(map(str, ROOT.glob("tests/test_rulecheck_differential*.py")))
    light = [str(ROOT / file) for file in sorted(weights) if 0 < weights[file] <= SPLIT_SECONDS
             and str(ROOT / file) not in reading_files][:8]
    files = [*reading_files, *light]
    found = _Items()
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    assert pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider", "--basetemp",
                        str(tmp_path / "collect"), *files], plugins=[found]) == pytest.ExitCode.OK
    unit_of, shard_of, _ = shard_plan(found.items, times, count, TRAIN)
    (unit,) = {unit_of[nodeid] for nodeid in readers(found.items)["rulecheck_corpus"]}
    others = [file for file in (Path(path).relative_to(ROOT).as_posix() for path in light)
              if shard_of[file] != shard_of[unit]]
    assert others, "every light file landed on the readers' shard"
    other = others[0]
    files += ["--rootdir", str(ROOT)]
    assert _started(tmp_path, monkeypatch, *files, "--shard", f"{shard_of[other] + 1}/{count}") is False
    assert _started(tmp_path, monkeypatch, *files, "--shard", f"{shard_of[unit] + 1}/{count}") is True


def test_a_release_shard_splits_a_per_machine_builds_readers_and_a_train_shard_drops_them(tmp_path, monkeypatch):
    """`shard_plan` on the real collection: with ``--release`` the replica coverage tests (`replica_conformance`, a
    `per_machine` build) spread over the shards while `rulecheck_corpus`'s readers stay one unit; without it the
    release tests are deselected before the plan."""
    files = [*map(str, ROOT.glob("tests/test_rulecheck_differential*.py")),
             str(ROOT / "tests/test_conformance_coverage_replica.py")]
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    collected = {}
    for release in (True, False):
        found = _Items()
        assert pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider", "--basetemp",
                            str(tmp_path / f"collect-{release}"), *files, *["--release"] * release],
                           plugins=[found]) == pytest.ExitCode.OK
        collected[release] = found.items
    replica = readers(collected[True])["replica_conformance"]
    assert len(replica) > 8 and not {item.nodeid for item in collected[False]} & set(replica)
    unit_of, shard_of, _ = shard_plan(collected[True], json.loads(FILE_TIMES.read_text()), 8, TIME_CLASSES)
    assert len({shard_of[unit_of[nodeid]] for nodeid in replica}) > 1
    assert len({unit_of[nodeid] for nodeid in readers(collected[True])["rulecheck_corpus"]}) == 1


UNDECLARED = {"test_undeclared.py": "from probe_build import probe\n\ndef test_a():\n    probe()\n",
              "test_declared.py": "from probe_build import probe\n\ndef test_a(helper):\n    probe()\n",
              "test_at_collection.py": "from probe_build import probe\n\nprobe()\n"}
UNDECLARED_READ = "RuntimeError: the entry 'probe' is read in a test only by one that requests its build's fixture"


def test_a_read_without_the_declaration_fails_in_a_test_and_at_collection(tmp_path, monkeypatch, capsys):
    suite = _suite(tmp_path, UNDECLARED)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PROBE_SOURCE", str(tmp_path / "source.py"))
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    run = ["-p", "tests.conftest", str(suite / "test_undeclared.py"), str(suite / "test_declared.py")]
    assert _main(tmp_path, *run) == pytest.ExitCode.TESTS_FAILED
    report = capsys.readouterr().out
    outcomes = {line.split("::")[0].rsplit("/", 1)[-1]: line.split()[0] for line in report.splitlines()
                if line.startswith(("PASSED", "FAILED"))}
    assert outcomes == {"test_undeclared.py": "FAILED", "test_declared.py": "PASSED"} and UNDECLARED_READ in report
    assert _main(tmp_path, "-p", "tests.conftest", str(suite / "test_at_collection.py")) == pytest.ExitCode.INTERRUPTED
    assert UNDECLARED_READ in capsys.readouterr().out


def test_the_corpus_accessors_and_an_undeclared_entry_refuse_a_test_that_does_not_request_them():
    from tests import rulecheck_differential_shared as shared
    for accessor in (shared._attribute_summary, shared._attribute_calls, shared.collected,
                     shared._attribute_encoding_witnesses):
        with pytest.raises(RuntimeError, match=r"requests its build's fixture \(rulecheck_corpus;"):
            accessor()
    with pytest.raises(RuntimeError, match=r"'undeclared' .* \(none declares it;"):
        disk_cache.payload("undeclared", "os:urandom", (1,))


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


def _group_alive(marker) -> bool:
    """Whether the group the build wrote to ``marker`` has its two processes (the file may exist before its text)."""
    text = marker.read_text() if marker.exists() else ""
    return bool(text) and _alive(int(text)) == 2


def _wait(condition, seconds, why):
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, why
        time.sleep(0.1)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process group from /proc")
@pytest.mark.parametrize("how", ["stop", signal.SIGTERM, signal.SIGKILL], ids=["stop", "SIGTERM", "SIGKILL"])
def test_the_build_and_the_processes_it_started_end_with_the_run(tmp_path, monkeypatch, how):
    """Stopped at the run's end (`Prebuild.stop`), or the run killed: no process of the build's group survives."""
    marker = tmp_path / "out" / "group"
    if how == "stop":
        _suite(tmp_path, {})
        monkeypatch.setenv("DISK_CACHE_ROOT", str(tmp_path))
        monkeypatch.setenv("PROBE_OUT", str(marker.parent))
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))
        monkeypatch.setitem(tests.prebuild.BUILDS, "probe_entry", "probe_build:sleeps")
        prebuild = tests.prebuild.Prebuild(None)
        prebuild.start(["probe_entry"], alongside=False)
        _wait(lambda: _group_alive(marker), 60, "no build started")
        prebuild.stop()
    else:
        run = _run(tmp_path, "sleeps", "forever", "-p", "no:xdist", stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
        _wait(lambda: _group_alive(marker), 120, "no build started")
        run.send_signal(how)
        run.wait(timeout=60)
    _wait(lambda: not _alive(int(marker.read_text())), 10, "a process of the build survived the run")
