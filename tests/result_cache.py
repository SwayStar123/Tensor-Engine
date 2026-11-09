"""Test-result cache: a test whose recorded dependencies (`tests.result_record`) all hash as they did when it passed is
reported ``cached`` instead of run. Only passes are reused; a failure, a flaky outcome (a pass and a failure on the same
dependencies) or an untrackable test always runs. Every run records the tests it ran and stores one blob: the new
records plus the reused ones carried over, so the newest blob of an environment holds every reusable pass.

    --no-result-cache               run everything (still records)
    --result-cache-verify hits|all  run the tests the cache would reuse (``hits``) or every test, for real; a failing
                                    would-be hit is a hidden failure (`tools/result_cache_check.py` drives this)

The store is ``RESULT_CACHE_STORE`` (a directory) or the R2 bucket (`tools.r2`). A missing store or a failed transfer
prints a loud line and runs everything. Blobs live under ``test-results/<environment>/``; one older than ``EXPIRY`` is
deleted by the run that stores a blob after it.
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

from tests import result_record
from tests.result_blob import HIT, Segment, decide, dump, load, merge

RECORDER = result_record.RECORDER = result_record.Recorder()
RECORDER.install()
RECORDER.push(result_record.Record())       # collection-time code outside imports and module collections

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools import r2  # noqa: E402

REPO = result_record.REPO
PREFIX = "test-results"
FETCHED = 3         # newest blobs of the environment read
EXPIRY = timedelta(days=7)
DECISIONS = "result-cache-decisions.json"
NESTED = "RESULT_CACHE_PARENT"     # set by a run for the pytest runs its tests start
OPTIONS = ("replicas", "shard")     # the options a test's outcome may depend on (the environment key holds them)


def environment(config) -> dict:
    """What every record depends on: interpreter, platform, installed distributions, the recorder itself, pytest's
    configuration, the outcome-relevant options and the worker's thread count."""
    distributions = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    workers = getattr(config.option, "numprocesses", None) or 1
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "cores": os.cpu_count(), "workers": str(workers),
            "distributions": hashlib.sha256("\n".join(distributions).encode()).hexdigest()[:20],
            "sources": {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()[:20]
                        for path in sorted(result_record.OWN_FILES)} | {"pyproject": result_record.file_digest(
                            "pyproject.toml")},
            "options": {name: str(config.getoption(name, None)) for name in OPTIONS}}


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
    if os.environ.get("RESULT_CACHE_STORE"):
        return DirStore(os.environ["RESULT_CACHE_STORE"]), None
    try:
        return r2.Store(), None
    except r2.CacheError as error:
        return None, str(error)


def loud(config, message):
    line = f"RESULT CACHE: {message}"
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(line, red=True, bold=True)
    else:
        print(line, file=sys.stderr)


class Cache:
    """The plugin's per-process state."""

    def __init__(self, config):
        self.config = config
        self.worker = getattr(config, "workerinput", None)
        self.enabled = not config.getoption("no_result_cache")
        self.verify = config.getoption("result_cache_verify")
        self.decisions: dict[str, str] = {}
        self.reasons: Counter = Counter()
        self.details: dict[str, Counter] = {}
        self.entries = []           # (nodeid, outcome, flags, bits) of the tests this process ran
        self.outcomes: dict[str, str] = {}
        self.collected: dict[str, result_record.Record] = {}
        self.leaks = result_record.Fills()     # the records of the tests that left global state changed
        self.hidden = []
        self.fixture_events = 0
        self.shared = None
        self.store = self.segments = self.env = None

    # controller
    def prepare(self):
        self.env = environment(self.config)
        self.shared = Path(self.config._tmp_path_factory.getbasetemp()) / "result-cache"
        self.shared.mkdir(parents=True, exist_ok=True)
        self.segments = []
        if os.environ.get(NESTED):      # a run inside a test: that test is untrackable and always runs
            self.enabled, self.store = False, None
            (self.shared / DECISIONS).write_text("{}")
            return
        os.environ[NESTED] = "1"
        self.store, missing = open_store()
        if self.store is None:
            loud(self.config, f"no store ({missing}): every test runs and nothing is stored")
        elif self.enabled or self.verify:
            try:
                self.segments = self.fetch()
            except (r2.CacheError, OSError, ValueError, KeyError) as error:
                loud(self.config, f"fetching records failed ({type(error).__name__}: {error}): every test runs")
                self.segments = []
        decisions = decide(self.segments) if (self.enabled or self.verify) else {}
        (self.shared / DECISIONS).write_text(json.dumps(decisions))
        self.decisions = decisions

    def prefix(self):
        return f"{PREFIX}/{environment_key(self.env)}/"

    def fetch(self):
        blobs = sorted(self.store.list(self.prefix()), key=lambda entry: entry[1], reverse=True)[:FETCHED]
        segments = []
        for key, _, _ in blobs:
            data = self.store.get(key)
            if data is not None:
                segments += load(data)
        return segments

    def finish(self, session):
        if self.store is None or self.verify == "hits":     # a partial run: its blob would drop the other records
            return
        records = sorted(self.shared.glob("records-*.npz"))  # test-select: the workers' records, not sources
        segments = [s for path in records for s in load(path.read_bytes())]
        for segment in segments:    # a pass and a failure on the same dependencies
            for row, nodeid in enumerate(segment.nodeids):
                before, now = self.decisions.get(nodeid), segment.outcomes[row]
                if (now == "passed" and before in ("failed", "flaky")) or (now == "failed" and before == HIT):
                    segment.outcomes[row] = "flaky"
        fresh = {nodeid for s in segments for nodeid in s.nodeids}
        carried = []
        for segment in self.segments:     # the reused passes
            rows = [r for r, n in enumerate(segment.nodeids) if n not in fresh and self.decisions.get(n) == HIT
                    and segment.outcomes[r] == "passed"]
            if rows:
                carried.append(segment.take(rows))
                fresh |= {segment.nodeids[r] for r in rows}
        blob = dump(self.env, segments + ([merge(carried)] if carried else []))
        key = f"{self.prefix()}{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{os.getpid()}.npz"
        try:
            self.store.put(key, blob)
            self.collect_garbage()
        except (r2.CacheError, OSError, ValueError) as error:
            loud(self.config, f"storing the records failed ({type(error).__name__}: {error})")
            return
        self.stored = (key, len(blob))

    def collect_garbage(self):
        cutoff = datetime.now(timezone.utc) - EXPIRY
        for key, modified, _ in list(self.store.list(f"{PREFIX}/")):
            if modified < cutoff:
                self.store.delete(key)

    # every process
    def load_decisions(self):
        shared = self.worker["result_cache_shared"] if self.worker else str(self.shared)
        self.shared = Path(shared)
        self.decisions = json.loads((self.shared / DECISIONS).read_text())

    def count(self, reason):
        kind, _, detail = reason.partition(": ")
        self.reasons[kind] += 1
        for part in detail.split("; ") if detail else ():
            self.details.setdefault(kind, Counter())[part] += 1

    def reason(self, nodeid) -> str:
        if not self.enabled and not self.verify:
            return "--no-result-cache"
        return self.decisions.get(nodeid, "no record")

    def write_records(self):
        if not self.entries:
            return
        pieces = RECORDER.pieces
        width = (len(pieces.keys) + 7) // 8
        bits = np.array([np.frombuffer(b.to_bytes(width, "little"), dtype=np.uint8) for *_, b in self.entries])
        segment = Segment(pieces.keys, pieces.hashes, [e[0] for e in self.entries], [e[1] for e in self.entries],
                          [e[2] for e in self.entries], bits.reshape(len(self.entries), width))
        name = self.worker["workerid"] if self.worker else "main"
        (self.shared / f"records-{name}.npz").write_bytes(dump({}, [segment]))


CACHE = pytest.StashKey[Cache]()
CONFIG = [None]     # the run's config, for the hooks that are not given it


def pytest_addoption(parser):
    group = parser.getgroup("result cache")
    group.addoption("--no-result-cache", action="store_true", help="run every test (the run still records)")
    group.addoption("--result-cache-verify", choices=("hits", "all"),
                    help="run the would-be cached tests (hits) or every test for real; report hidden failures")


@pytest.hookimpl(trylast=True)       # after the temporary-directory plugin
def pytest_configure(config):
    cache = config.stash[CACHE] = Cache(config)
    CONFIG[0] = config
    result_record.patch_seeds()
    config.pluginmanager.register(Recording(cache), "result cache recording")
    with RECORDER.quiet():
        if cache.worker is None:
            cache.prepare()
        else:
            cache.load_decisions()


def pytest_unconfigure(config):
    RECORDER.stop()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput["result_cache_shared"] = str(node.config.stash[CACHE].shared)


def pytest_report_header(config):
    cache = config.stash[CACHE]
    hits = sum(v == HIT for v in cache.decisions.values())
    mode = "verify " + cache.verify if cache.verify else "on" if cache.enabled else "off (--no-result-cache)"
    return (f"result cache: {mode}; {len(cache.segments or [])} record segments, {hits} reusable passes "
            f"(environment {environment_key(cache.env)})")


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        return (yield)
    record = RECORDER.push(result_record.Record())
    try:
        return (yield)
    finally:
        RECORDER.pop(record)
        collector.config.stash[CACHE].collected[str(collector.path)] = record


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    cache = config.stash[CACHE]
    if cache.verify != "hits":
        return
    keep = [item for item in items if cache.reason(item.nodeid) == HIT]
    dropped = [item for item in items if cache.reason(item.nodeid) != HIT]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = keep


REASON = pytest.StashKey[str]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """A reused pass: reported ``cached`` without running (the recording wrapper decided)."""
    if item.stash[REASON] != HIT:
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


def pytest_collectreport(report):
    """In a verify run, a module that fails to collect while it holds would-be hits hides their failure."""
    config = CONFIG[0]
    cache = config.stash[CACHE] if config is not None else None
    if cache is not None and cache.verify and report.failed and any(
            nodeid.startswith(report.nodeid + "::") for nodeid, verdict in cache.decisions.items() if verdict == HIT):
        cache.hidden.append(f"collection of {report.nodeid}")


@pytest.hookimpl(tryfirst=True)
def pytest_report_teststatus(report, config):
    if getattr(report, "result_cache", None) == HIT:
        return ("cached", "c", "CACHED") if report.when == "call" else ("", "", "")
    return None


def pytest_sessionfinish(session):
    cache = session.config.stash[CACHE]
    with RECORDER.quiet():
        cache.write_records()
    name = cache.worker["workerid"] if cache.worker else "main"
    (cache.shared / f"reasons-{name}.json").write_text(json.dumps(cache.reasons))
    (cache.shared / f"details-{name}.json").write_text(json.dumps(cache.details))
    (cache.shared / f"hidden-{name}.json").write_text(json.dumps(cache.hidden))


def pytest_terminal_summary(terminalreporter, config):
    cache = config.stash[CACHE]
    if cache.worker is not None:
        return
    reasons = Counter()
    for path in cache.shared.glob("reasons-*.json"):  # test-select: the workers' counts, not sources
        reasons.update(json.loads(path.read_text()))
    ran = sum(n for r, n in reasons.items() if r != HIT)
    why = ", ".join(f"{n} {r}" for r, n in reasons.most_common() if r != HIT)
    terminalreporter.write_line(f"result cache: {ran} ran, {reasons[HIT]} cached ({why or 'no misses'})")
    for kind in ("changed", "untrackable", "leaks global state"):
        detail = Counter()
        for path in cache.shared.glob("details-*.json"):  # test-select: the workers' counts, not sources
            detail.update(json.loads(path.read_text()).get(kind, {}))
        if detail:
            terminalreporter.write_line(f"result cache: {kind}: " + ", ".join(f"{n} {d}" for d, n in
                                                                             detail.most_common(12)))
    if cache.verify:
        found = cache.shared.glob("hidden-*.json")  # test-select: the workers' findings, not sources
        hidden = [n for path in found for n in json.loads(path.read_text())]
        terminalreporter.write_line(f"result cache verify: {len(hidden)} hidden failures", red=bool(hidden),
                                    bold=True)
        for nodeid in hidden:
            terminalreporter.write_line(f"  HIDDEN {nodeid}", red=True)
        return
    with RECORDER.quiet():
        cache.finish(terminalreporter._session)
    if getattr(cache, "stored", None):
        key, size = cache.stored
        terminalreporter.write_line(f"result cache: stored {key} ({size / 1e6:.1f} MB)")


class Recording:
    """Around each test that runs: its frame, its outcome, and its entry (dependency bits, or why it is untrackable)."""

    def __init__(self, cache):
        self.cache = cache

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        cache = self.cache
        reason = cache.reason(item.nodeid)
        cache.count(reason)
        reused = reason == HIT and cache.enabled and not cache.verify
        item.stash[REASON] = HIT if reused else "runs"     # a verify run runs its would-be hits
        if reused:
            return (yield)
        before = result_record.global_state()
        fixtures = cache.fixture_events
        record = RECORDER.push(result_record.Record())
        try:
            return (yield)
        finally:
            RECORDER.pop(record)
            for fixturedef in fixturedefs(item):
                if (linked := getattr(fixturedef, "result_record", None)) is not None:
                    record.links.add(linked)
            if (collected := cache.collected.get(str(item.path))) is not None:
                record.links.add(collected)
            record.fills.add(cache.leaks)      # what earlier tests left changed: their pieces, not their flags
            bits, flags = RECORDER.close(record)
            flags = set(flags) | result_record.random_flags(before)
            if before.settings != result_record.global_state().settings and cache.fixture_events == fixtures:
                cache.leaks.records.append(record)
                cache.details.setdefault("leaks global state", Counter())[item.nodeid] += 1
            outcome = outcome_of(cache.outcomes.pop(item.nodeid, []))
            if flags:
                cache.entries.append((item.nodeid, "untrackable", "; ".join(sorted(flags)), 0))
            elif outcome is not None:
                cache.entries.append((item.nodeid, outcome, "", bits))

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item):
        result_record.fresh_torch_generator()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self, item):
        result_record.fresh_torch_generator()

    def pytest_runtest_logreport(self, report):
        cache = self.cache
        phases = cache.outcomes.setdefault(report.nodeid, [])
        phases.append("xfail" if hasattr(report, "wasxfail") else report.outcome)
        if report.failed and cache.reason(report.nodeid) == HIT:
            cache.hidden.append(report.nodeid)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope == "function":
            return (yield)
        self.cache.fixture_events += 1
        record = RECORDER.push(result_record.Record())
        try:
            return (yield)
        finally:
            RECORDER.pop(record)
            fixturedef.result_record = record

    def pytest_fixture_post_finalizer(self, fixturedef, request):
        if fixturedef.scope != "function":
            self.cache.fixture_events += 1


def outcome_of(phases) -> str | None:
    """A test's stored outcome: failed, passed, or None (skipped or xfail: not stored)."""
    if "failed" in phases:
        return "failed"
    return "passed" if phases and all(p == "passed" for p in phases) else None


def fixturedefs(item):
    """Every fixture definition ``item`` can use (all overriding levels: a superset of the ones it used)."""
    info = getattr(item, "_fixtureinfo", None)
    names = set(getattr(item, "fixturenames", ()))
    request = getattr(item, "_request", None)
    if request is not None:
        names |= set(getattr(request, "_fixture_defs", {}))
    return [d for name in names for d in (info.name2fixturedefs.get(name, ()) if info else ())]
