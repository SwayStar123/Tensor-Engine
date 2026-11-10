"""Test-result cache: a test whose recorded dependencies (`tests.result_record`) all hash as they did when it passed,
starting from the same process-wide settings, markers and earlier tests of its file, is reported ``cached`` instead of
run. Only passes are reused; a failure, a flaky outcome (a pass and a failure on the same dependencies) or an
untrackable test always runs. Within a file only a prefix is reused: once a test of the file runs, every later one runs
too, so a test that runs sees exactly the state its file's earlier tests leave in a plain run. Every run
records the tests it ran and stores one blob: the new records plus the reused ones carried over, so the newest blob of
an environment holds every reusable pass.

    --no-result-cache               a plain run: nothing recorded, read or stored (trains, releases)
    --result-cache-verify hits|all  run the tests the cache would reuse (``hits``) or every test, for real; a failing
                                    would-be hit is a hidden failure (`tools/result_cache_check.py` drives this)

The store is ``RESULT_CACHE_STORE`` (a directory) or the R2 bucket (`tools.r2`). A missing store or a failed transfer
prints a loud line and runs everything. Blobs live under ``test-results/<environment>/``; one older than ``EXPIRY`` is
deleted by the run that stores a blob after it. A pytest run started inside a test is a plain run. Out of reach (the
plain suite is order-dependent there too): state a test of another file leaves outside what `tests.result_record`
tracks.
"""
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from tests import result_record
from tests.result_blob import HIT, Segment, decide, dump, load, merge

PREFIX = "test-results"
FETCHED = 3         # newest blobs of the environment read
EXPIRY = timedelta(days=7)
DECISIONS = "result-cache-decisions.json"
OFF = "RESULT_CACHE_OFF"            # --no-result-cache, for the workers
PARENT = "RESULT_CACHE_PARENT"      # the pid of the run whose workers (its children) record with it
NATIVE = ("OMP_", "MKL_", "OPENBLAS_", "PYTHONHASHSEED")      # read by native code, not seen by the recorder
UNKEYED = {     # options that select, schedule or report; every other option is part of the environment key
    "basetemp", "cacheclear", "cacheshow", "code_highlight", "color", "collectonly", "confcutdir", "deselect",
    "durations", "durations_min", "failedfirst", "file_or_dir", "fold_skipped", "force_short_summary",
    "fulltrace", "help", "ignore", "ignore_glob", "inifilename", "junitprefix", "keyword", "last_failed_no_failures",
    "lf", "loadscopereorder", "looponfail", "markers", "markexpr", "maxfail", "maxprocesses", "maxschedchunk",
    "maxworkerrestart", "newfirst", "no_header", "no_summary", "numprocesses", "pastebin", "px", "quiet",
    "reportchars", "rootdir", "rsyncdir", "rsyncignore", "setupplan", "show_fixtures_per_test", "showcapture",
    "showfixtures", "showlocals", "stepwise", "stepwise_reset", "stepwise_skip", "tbstyle", "testrunuid", "tx",
    "verbose", "version", "xfail_tb", "xmlpath", "no_result_cache", "result_cache_verify", "changed_since",
    "write_file_times", "expect_failure"}
RECORDER: result_record.Recorder | None = None
OWNER = None        # the config of the run that installed the recorder (not a run inside one of its tests)
CACHE = pytest.StashKey["Cache"]()
FRESH_SEED: list = []     # torch's global seed before the first test
REASON = pytest.StashKey[str]()
EARLIER = pytest.StashKey[str]()     # digest of the node ids before the test in its file, in this run
FIRST = result_record.source_index.digest("")     # that digest for a file's first test


def environment(config) -> dict:
    """What every record depends on: interpreter, platform, installed distributions, the recorder itself, pytest's
    configuration file, every option that is not selection, scheduling or reporting, and the worker count."""
    import torch
    distributions = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    cpu = next((line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
               platform.processor()) if Path("/proc/cpuinfo").is_file() else platform.processor()
    return {"python": sys.version, "platform": (platform.system(), platform.libc_ver()), "machine": platform.machine(), "cpu": cpu,
            "kernels": torch.backends.cpu.get_cpu_capability(), "cores": os.cpu_count(),
            "workers": str(getattr(config.option, "numprocesses", None) or 1),
            "native": {k: v for k, v in sorted(os.environ.items()) if k.startswith(NATIVE)},
            "distributions": hashlib.sha256("\n".join(distributions).encode()).hexdigest()[:20],
            "sources": {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()[:20]
                        for path in sorted(result_record.OWN_FILES)} | {"pyproject": result_record.file_digest(
                            "pyproject.toml")},
            "options": {name: str(value) for name, value in sorted(vars(config.option).items())
                        if name not in UNKEYED}}


def environment_key(env: dict) -> str:
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:16]


# ---- the store
class DirStore:
    """A directory as the store (tests, experiments)."""

    def __init__(self, root):
        self.root = Path(root)

    def get(self, key):
        path = self.root / key
        return path.read_bytes() if path.is_file() else None

    def put(self, key, data):
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(data)
        os.replace(temp, path)

    def delete(self, key):
        (self.root / key).unlink(missing_ok=True)

    def list(self, prefix):
        for path in sorted(self.root.glob(f"{prefix}*")):  # test-select: the store's blobs, not sources
            yield (path.relative_to(self.root).as_posix(),
                   datetime.fromtimestamp(path.stat().st_mtime, timezone.utc), path.stat().st_size)


def open_store():
    """The configured store, or the reason there is none."""
    from tools import r2
    if os.environ.get("RESULT_CACHE_STORE"):
        return DirStore(os.environ["RESULT_CACHE_STORE"]), None
    try:
        return r2.Store(), None
    except r2.CacheError as error:
        return None, str(error)


def store_errors():
    from tools import r2
    return r2.CacheError, OSError, ValueError, KeyError, SyntaxError    # SyntaxError: a malformed listing (XML)


def loud(config, message):
    line = f"RESULT CACHE: {message}"
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(line, red=True, bold=True)
    else:
        print(line, file=sys.stderr)


def worker_name(config) -> str:
    return config.workerinput["workerid"] if hasattr(config, "workerinput") else "main"


class Cache:
    """The plugin's per-process state."""

    def __init__(self, config):
        self.config = config
        self.worker = getattr(config, "workerinput", None)
        self.verify = config.getoption("result_cache_verify")
        self.decisions: dict[str, str] = {}
        self.starts: dict[str, str] = {}        # node id of a hit -> its record's `start_digest`
        self.reasons: Counter = Counter()
        self.details: dict[str, Counter] = {}
        self.entries = []           # (node id, outcome, flags, start, bits) of the tests this process ran
        self.phases: dict[str, dict] = {}
        self.collected: dict[str, result_record.Record] = {}
        self.ran_files: set[str] = set()       # the test files of which a test ran (their later tests run too)
        self.hidden = []
        self.store = None
        self.segments: list[Segment] = []
        self.reused: dict[str, tuple[int, int]] = {}
        self.env = environment(config)
        self.shared = Path(self.worker["result_cache_shared"]) if self.worker else (
            Path(config._tmp_path_factory.getbasetemp()) / "result-cache")

    # controller
    def prepare(self):
        self.shared.mkdir(parents=True, exist_ok=True)
        self.store, missing = open_store()
        if self.store is None:
            loud(self.config, f"no store ({missing}): every test runs and nothing is stored")
        else:
            try:
                self.segments = self.fetch()
            except store_errors() as error:
                loud(self.config, f"fetching records failed ({type(error).__name__}: {error}): every test runs")
        self.decisions, self.reused = decide(self.segments)
        self.starts = {n: self.segments[s].starts[r] for n, (s, r) in self.reused.items()}
        (self.shared / DECISIONS).write_text(json.dumps([self.decisions, self.starts]))

    def prefix(self):
        return f"{PREFIX}/{environment_key(self.env)}/"

    def fetch(self):
        blobs = sorted(self.store.list(self.prefix()), key=lambda entry: entry[1], reverse=True)[:FETCHED]
        return [segment for key, _, _ in blobs if (data := self.store.get(key)) is not None for segment in load(data)]

    def finish(self):
        """Store this run's records and the reused ones (not after an interrupted run, nor if a source changed)."""
        records = sorted(self.shared.glob("records-*.npz"))  # test-select: the workers' records, not sources
        segments = [s for path in records for s in load(path.read_bytes())]
        now = result_record.Pieces()    # parsed afresh: a source edited during the run is seen
        moved = [key for s in segments for key, value in zip(s.keys, s.hashes) if key[0] != "v"
                 and now.current(key) != value]
        if moved:
            return f"sources changed during the run ({moved[0][1]}): nothing stored"
        for segment in segments:    # a pass and a failure on the same dependencies
            for row, nodeid in enumerate(segment.nodeids):
                before, now = self.decisions.get(nodeid), segment.outcomes[row]
                if (now == "passed" and before in ("failed", "flaky")) or (now == "failed" and before == HIT):
                    segment.outcomes[row] = "flaky"
        fresh = {nodeid for s in segments for nodeid in s.nodeids}
        carried = {}
        for nodeid, (number, row) in self.reused.items():     # the reused passes, each by its own record
            if nodeid not in fresh:
                carried.setdefault(number, []).append(row)
        kept = [self.segments[number].take(rows) for number, rows in sorted(carried.items())]
        blob = dump(self.env, segments + ([merge(kept)] if kept else []))
        key = f"{self.prefix()}{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{os.getpid()}.npz"
        try:
            self.store.put(key, blob)
            self.collect_garbage()
        except store_errors() as error:
            return f"storing the records failed ({type(error).__name__}: {error})"
        return f"stored {key} ({len(blob) / 1e6:.1f} MB)"

    def collect_garbage(self):
        cutoff = datetime.now(timezone.utc) - EXPIRY
        for key, modified, _ in list(self.store.list(f"{PREFIX}/")):
            if modified < cutoff:
                self.store.delete(key)

    # every process
    def count(self, reason):
        kind, _, detail = reason.partition(": ")
        self.reasons[kind] += 1
        for part in detail.split("; ") if detail else ():
            self.details.setdefault(kind, Counter())[part] += 1

    def write_records(self):
        if not self.entries:
            return
        pieces = RECORDER.pieces
        width = (len(pieces.keys) + 7) // 8
        rows = [np.frombuffer(entry[-1].to_bytes(width, "little"), dtype=np.uint8) for entry in self.entries]
        bits = np.array(rows, dtype=np.uint8).reshape(len(rows), width)
        columns = [[entry[field] for entry in self.entries] for field in range(4)]
        segment = Segment(pieces.keys, pieces.hashes, *columns, bits)
        (self.shared / f"records-{worker_name(self.config)}.npz").write_bytes(dump({}, [segment]))


def pytest_addoption(parser):
    group = parser.getgroup("result cache")
    group.addoption("--no-result-cache", action="store_true", help="a plain run: nothing recorded, read or stored")
    group.addoption("--result-cache-verify", choices=("hits", "all"),
                    help="run the would-be cached tests (hits) or every test for real; report hidden failures")


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config, parser, args):
    """Install the recorder before any conftest or test module is imported, unless this is a plain run."""
    global RECORDER, OWNER
    if RECORDER is not None:        # a pytest run inside a test of this process: a plain run
        return
    if early_config.known_args_namespace.no_result_cache:
        os.environ[OFF] = "1"
    parent = os.environ.get(PARENT)
    worker = os.environ.get("PYTEST_XDIST_WORKER") and parent == str(os.getppid())
    if os.environ.get(OFF) or (parent is not None and not worker):
        return
    if parent is None:
        os.environ[PARENT] = str(os.getpid())
    RECORDER = result_record.RECORDER = result_record.Recorder()
    OWNER = early_config
    RECORDER.install()
    RECORDER.push(result_record.Record())       # configure- and collection-time code outside imports and modules


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """In every run, plain or not: torch's global generator starts each test in its state in a fresh process (it is
    deterministic per process, so otherwise set by the tests of other files the worker ran before)."""
    if (torch := sys.modules.get("torch")) is not None:
        if not FRESH_SEED:
            FRESH_SEED.append(torch.initial_seed())
        torch.default_generator.manual_seed(FRESH_SEED[0])


class FileSettings:
    """In every run, plain or not: after a test file's last test (its fixtures torn down), the process-wide settings
    return to what they were at its first, so no file starts from what another file's tests left changed."""

    def __init__(self):
        self.start = None

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        if self.start is None:
            self.start = result_record.Settings()
        try:
            return (yield)
        finally:
            if nextitem is None or nextitem.path != item.path:
                self.start.restore()
                self.start = None


@pytest.hookimpl(trylast=True)       # after the temporary-directory plugin
def pytest_configure(config):
    config.pluginmanager.register(FileSettings(), "file settings")
    if config is not OWNER:
        return
    result_record.patch_seeds()
    cache = config.stash[CACHE] = Cache(config)
    RECORDER.temp = str(cache.shared.parent)       # the run's temporary root, the workers' directories included
    config.pluginmanager.register(Recording(cache), "result cache recording")
    with RECORDER.quiet():
        if cache.worker is None:
            cache.prepare()
        else:
            cache.decisions, cache.starts = json.loads((cache.shared / DECISIONS).read_text())


def pytest_unconfigure(config):
    if config is OWNER:
        RECORDER.stop()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    if CACHE in node.config.stash:
        node.workerinput["result_cache_shared"] = str(node.config.stash[CACHE].shared)     # under the run's root


def pytest_report_header(config):
    if CACHE not in config.stash:
        return "result cache: off (a plain run)"
    cache = config.stash[CACHE]
    hits = sum(v == HIT for v in cache.decisions.values())
    return (f"result cache: {'verify ' + cache.verify if cache.verify else 'on'}; {len(cache.segments)} record "
            f"segments, {hits} reusable passes (environment {environment_key(cache.env)})")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Note each test's earlier tests of its file (in this run's final order); a verify-hits run keeps only hits."""
    if CACHE not in config.stash:
        return
    earlier: dict[str, list] = {}
    for item in items:
        before = earlier.setdefault(str(item.path), [])
        item.stash[EARLIER] = result_record.source_index.digest("\n".join(before))
        before.append(item.nodeid)
    if config.stash[CACHE].verify != "hits":
        return
    decisions = config.stash[CACHE].decisions
    dropped = [item for item in items if decisions.get(item.nodeid) != HIT]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = [item for item in items if decisions.get(item.nodeid) == HIT]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """A reused pass: reported ``cached`` without running (the recording wrapper decided)."""
    if item.stash.get(REASON, None) != HIT:
        return None
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for when in ("setup", "call"):
        report = pytest.TestReport(item.nodeid, item.location, {}, "passed", None, when, result_cache=HIT)
        item.ihook.pytest_runtest_logreport(report=report)
    # release what the previous test set up and the next one does not use (the teardown hooks expect a setup)
    call = pytest.CallInfo.from_call(lambda: item.session._setupstate.teardown_exact(nextitem), when="teardown")
    report = (item.ihook.pytest_runtest_makereport(item=item, call=call) if call.excinfo else
              pytest.TestReport(item.nodeid, item.location, {}, "passed", None, "teardown", result_cache=HIT))
    item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


@pytest.hookimpl(tryfirst=True)
def pytest_report_teststatus(report, config):
    if getattr(report, "result_cache", None) == HIT:
        return ("cached", "c", "CACHED") if report.when == "call" else ("", "", "")
    return None


def pytest_sessionfinish(session, exitstatus):
    if CACHE not in session.config.stash:
        return
    cache = session.config.stash[CACHE]
    name = worker_name(session.config)
    with RECORDER.quiet():
        if exitstatus != pytest.ExitCode.INTERRUPTED:
            cache.write_records()
    for kind, value in (("reasons", cache.reasons), ("details", cache.details), ("hidden", cache.hidden)):
        (cache.shared / f"{kind}-{name}.json").write_text(json.dumps(value))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if CACHE not in config.stash or config.stash[CACHE].worker is not None:
        return
    cache, write = config.stash[CACHE], terminalreporter.write_line

    def gathered(kind):  # test-select: the workers' reports, not sources
        return [json.loads(path.read_text()) for path in cache.shared.glob(f"{kind}-*.json")]
    reasons = sum((Counter(found) for found in gathered("reasons")), Counter())
    ran = sum(n for r, n in reasons.items() if r != HIT)
    why = ", ".join(f"{n} {r}" for r, n in reasons.most_common() if r != HIT)
    if cache.verify:
        write(f"result cache verify: {reasons[HIT]} would-be hits ran for real, {ran} other tests ran ({why or 'none'})")
    else:
        write(f"result cache: {ran} ran, {reasons[HIT]} cached ({why or 'no misses'})")
    for kind in ("changed", "untrackable", "start differs", "leaks global state"):
        detail = sum((Counter(found.get(kind, {})) for found in gathered("details")), Counter())
        if detail:
            write(f"result cache: {kind}: " + ", ".join(f"{n} {d}" for d, n in detail.most_common(12)))
    if cache.verify:
        hidden = [nodeid for found in gathered("hidden") for nodeid in found]
        write(f"result cache verify: {len(hidden)} hidden failures", red=bool(hidden), bold=True)
        for nodeid in hidden:
            write(f"  HIDDEN {nodeid}", red=True)
    if cache.store is None:
        return
    with RECORDER.quiet():
        outcome = ("interrupted: nothing stored" if exitstatus == pytest.ExitCode.INTERRUPTED else cache.finish())
    if outcome.startswith("stored"):
        write(f"result cache: {outcome}")
    else:
        loud(config, outcome)


class Recording:
    """Around each test that runs: its frame, its outcome, and its entry (dependency bits, or why it is untrackable)."""

    def __init__(self, cache):
        self.cache = cache

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        if not isinstance(collector, pytest.Module):
            return (yield)
        before = result_record.State()
        record = RECORDER.push(result_record.Record())
        try:
            return (yield)
        finally:
            RECORDER.pop(record)
            self.cache.collected[str(collector.path)] = record
            self.leaked(before, f"collecting {collector.nodeid}")

    def pytest_collectreport(self, report):
        """In a verify run, a module that fails to collect while it holds would-be hits hides their failure."""
        cache = self.cache
        if cache.verify and report.failed and any(nodeid.startswith(report.nodeid + "::")
                                                  for nodeid, verdict in cache.decisions.items() if verdict == HIT):
            cache.hidden.append(f"collection of {report.nodeid}")

    def leaked(self, before, what):
        """Report a frame that left process-wide settings or the environment changed. A later test reads such state
        safely: its reuse needs its recorded starting settings, and a variable a frame wrote links the writer."""
        after = result_record.State()
        if before.leaked(after):
            self.cache.details.setdefault("leaks global state", Counter())[what] += 1
        return after

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        cache = self.cache
        reason = cache.decisions.get(item.nodeid, "no record")
        before = result_record.State()
        start = start_digest(item, before)
        if reason == HIT and not cache.verify and str(item.path) in cache.ran_files:
            reason = "an earlier test of its file ran"
        elif reason == HIT and cache.starts[item.nodeid] != start:
            reason = "start differs: the settings, markers or earlier tests of its file"
        reused = reason == HIT and not cache.verify
        cache.count(reason)
        item.stash[REASON] = HIT if reused else "runs"     # a verify run runs its would-be hits
        if reused:
            return (yield)
        cache.ran_files.add(str(item.path))
        record = RECORDER.push(result_record.Record())
        try:
            return (yield)
        finally:
            RECORDER.pop(record)
            for fixturedef in fixturedefs(item):
                if (linked := getattr(fixturedef, "result_record", None)) is not None:
                    record.links.add(linked)
                    record.watching.add(f"fixture {fixturedef.argname} {id(fixturedef)}")
            if (collected := cache.collected.get(str(item.path))) is not None:
                record.links.add(collected)
            bits, flags = RECORDER.close(record)
            after = self.leaked(before, item.nodeid)
            flags = set(flags) | result_record.random_flags(before, after)
            outcome = outcome_of(cache.phases.pop(item.nodeid, {}))
            if flags:
                cache.entries.append((item.nodeid, "untrackable", "; ".join(sorted(flags)), "", 0))
            elif outcome is not None:
                cache.entries.append((item.nodeid, outcome, "", start, bits))

    def pytest_runtest_logreport(self, report):
        cache = self.cache
        cache.phases.setdefault(report.nodeid, {})[report.when] = (
            "xfail" if hasattr(report, "wasxfail") else report.outcome)
        if report.failed and cache.decisions.get(report.nodeid) == HIT:
            cache.hidden.append(report.nodeid)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope == "function":
            return (yield)
        record = RECORDER.push(result_record.Record())
        try:
            return (yield)
        finally:
            RECORDER.pop(record)
            fixturedef.result_record = record
            if fixturedef.cached_result is not None:    # its value: what a test changes in it, a later one reads
                RECORDER.watch(f"fixture {fixturedef.argname} {id(fixturedef)}", fixturedef.cached_result[0])


def start_digest(item, state) -> str:
    """What a test starts from besides its recorded pieces: its markers (hooks may add them), the earlier tests of its
    file in this run, and, for a file's first test, the process-wide settings. A later test is reused only after every
    earlier one of its file was (the same ones as recorded), so it starts from the state those leave from that start;
    its own settings then differ only by what the file's fixtures, set up in the recorded run, still hold."""
    marks = [(mark.name, [a if isinstance(a, (str, int, float, bool, type(None))) else type(a).__name__
                          for a in (*mark.args, *sorted(mark.kwargs.items()))]) for mark in item.iter_markers()]
    first = item.stash[EARLIER] == FIRST
    return result_record.source_index.digest(repr((state.settings_digest() if first else None, marks,
                                                   item.stash[EARLIER])))


def outcome_of(phases: dict) -> str | None:
    """A test's stored outcome: failed, passed (setup, call and teardown all passed), or None (skipped, xfail or
    interrupted: not stored)."""
    if "failed" in phases.values():
        return "failed"
    return "passed" if phases == {"setup": "passed", "call": "passed", "teardown": "passed"} else None


def fixturedefs(item):
    """Every fixture definition ``item`` can use (all overriding levels: a superset of the ones it used)."""
    info = getattr(item, "_fixtureinfo", None)
    names = set(getattr(item, "fixturenames", ()))
    request = getattr(item, "_request", None)
    if request is not None:
        names |= set(getattr(request, "_fixture_defs", {}))
    return [d for name in names for d in (info.name2fixturedefs.get(name, ()) if info else ())]
