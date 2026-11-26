"""The suite's train-only options, a plugin `tests/conftest.py` loads. A single-file serial run (a `tools/dep_map.py`
recording) reaches none of it past the option checks, so `EVERYTHING` lists this file.

    python -m pytest --shard 2/3 ...                         # machine 2 of 3: whole files balanced by file_times.json
    python -m pytest -n 4 --dist loadfile --write-file-times   # refresh both tables from a complete run or shard
    python -m pytest -n 4 --dist loadfile --select-from-map MAP   # the files a change since MAP's commit reaches
    ... --write-file-times --expect-failure NODEID             # same, the run failing exactly NODEID (repeatable)
`--write-file-times` records durations by test class in `file_times.json` and Linux per-file peak RSS in
`file_memory.json`. With `--dist loadfile`, files above one worker's share of `--memory-budget GiB` (Linux default:
MemTotal minus 1.5 GiB; required elsewhere) run first on one worker, largest first, and other workers start as
the budget allows.
Other scopes go out longest first by the collected classes, with background-build readers last (`tests.prebuild`).
"""
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from tests import prebuild
from tests.prebuild import READERS, file_of, published
from tools import dep_map, test_select

ROOT = Path(__file__).parent.parent
CLASSES = pytest.StashKey[dict]()     # the xdist controller's {file: classes of its collected tests}, from its workers
CHANGED_SELECTION = pytest.StashKey[list]()     # --changed-since: the test files to collect
MAP_SELECTION = pytest.StashKey[list]()     # --select-from-map: the test files whose items are not deselected
FILE_TIMES = Path(__file__).with_name("file_times.json")
FILE_MEMORY = Path(__file__).with_name("file_memory.json")
MEMORY_PLAN = pytest.StashKey[tuple[float | None, dict[str, float], set[str]]]()
RSS_RESET = pytest.StashKey[bool]()
CLEAR_REFS = Path("/proc/self/clear_refs")
PEAK_RSS = "file_peak_rss_gb"
HEAVY_SCOPE = "heavy files"


def pytest_addoption(parser):
    parser.addoption("--shard", metavar="I/N", help="run the I-th of N file shards (1-based, by file_times.json)")
    parser.addoption("--write-file-times", action="store_true",
                     help="merge per-file durations and peak RSS into file_times.json and file_memory.json")
    parser.addoption("--memory-budget", type=float, metavar="GiB",
                     help="loadfile test-worker memory budget in GiB "
                          "(Linux default: MemTotal minus 1.5 GiB; required elsewhere)")
    parser.addoption("--expect-failure", action="append", default=[], metavar="NODEID",
                     help="with --write-file-times: a test that is known to fail here; the run must fail exactly these")
    parser.addoption("--changed-since", metavar="REF",
                     help="collect only the test files a change since the git REF can affect (tools/test_select.py)")
    parser.addoption("--select-from-map", metavar="MAP",
                     help="collect every test file, run only those the dependency map MAP selects (tools/dep_map.py)")


def pytest_report_header(config):
    if config.getoption("select_from_map") is None:
        return []
    return [f"dependency-map selection: {len(config.stash[MAP_SELECTION])} of {len(suite_files())} "
            "test files (python tools/dep_map.py select MAP lists them with reasons)"]


# (flag, option destination) of what makes a run partial; the cache options exist only with the cacheprovider plugin
# (`--shard` runs whole files: its table holds them measured and keeps the others; the machines' tables merge by file)
PARTIAL_RUN_OPTIONS = (("-m", "markexpr"), ("-k", "keyword"), ("-x/--maxfail", "maxfail"),
                       ("--lf", "lf"), ("--ff", "failedfirst"), ("--nf", "newfirst"), ("--sw", "stepwise"),
                       ("--sw-skip", "stepwise_skip"), ("--deselect", "deselect"),
                       ("--changed-since", "changed_since"), ("--select-from-map", "select_from_map"))


class FileTimes:
    """Update durations and peak RSS (GiB) after a complete run with exactly the expected call failures (a `--shard`
    run: those in its files, so every machine takes the same list). A worker's peak conservatively includes memory
    retained from its earlier files."""

    def __init__(self, expected, sharded=False):
        self.expected = set(expected)
        self.sharded = sharded
        self.failed = set()     # (node id, phase)
        self.collected = set()
        self.reported = set()
        self.seconds = {}       # file -> class -> seconds
        self.ran = set()        # (file, class) with a test whose call ran
        self.peaks = {}
        self.rss_reset_failed = False

    def pytest_collection_finish(self, session):
        self.collected.update(item.nodeid for item in session.items)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collected.update(ids)      # the xdist controller collects nothing itself

    def pytest_runtest_logreport(self, report):
        file = file_of(report.nodeid)
        classes = self.seconds.setdefault(file, {})
        kind = time_class(report.keywords)
        classes[kind] = classes.get(kind, 0.0) + report.duration
        # a call ran unless skipped (an xfail ran: "skipped" with wasxfail); a skipped test's teardown still passes
        if report.when == "call" and (report.outcome != "skipped" or hasattr(report, "wasxfail")):
            self.ran.add((file, kind))
        if report.when == "teardown":
            for name, peak in report.user_properties:
                if name == PEAK_RSS:
                    if peak is None:
                        self.rss_reset_failed = True
                    else:
                        self.peaks[file] = max(self.peaks.get(file, 0.0), peak)
        self.reported.add(report.nodeid)
        if report.failed:
            self.failed.add((report.nodeid, report.when))

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.add((report.nodeid, "collect"))

    def refusal(self, exitstatus):
        """Why the tables must not be written, if anything."""
        if exitstatus in (pytest.ExitCode.INTERRUPTED, pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERNAL_ERROR):
            return f"exit status {exitstatus!s}"
        unexpected = sorted(nodeid if when == "call" else f"{nodeid} ({when})" for nodeid, when in self.failed
                            if not (when == "call" and nodeid in self.expected))
        # other shards' files, as far as this run sees (a file this shard skipped wholesale looks the same)
        others = set(suite_files()) - {file_of(nodeid) for nodeid in self.collected} if self.sharded else set()
        passed = sorted(nodeid for nodeid in self.expected - {nodeid for nodeid, when in self.failed if when == "call"}
                        if file_of(nodeid) not in others)
        unreported, uncollected = sorted(self.collected - self.reported), sorted(self.reported - self.collected)
        parts = []
        if unexpected:
            parts.append(f"unexpected failures {unexpected}")
        if passed:
            parts.append(f"expected failures that did not fail {passed}")
        if unreported:
            parts.append(f"no report for collected tests {unreported}")
        if uncollected:
            parts.append(f"reports for tests that were not collected {uncollected}")
        return "; ".join(parts)

    def pytest_sessionfinish(self, session, exitstatus):
        writer = session.config.get_terminal_writer()
        refusal = self.refusal(exitstatus)
        if refusal:
            writer.line(f"--write-file-times: {refusal}, timing and memory tables not written", yellow=True)
            return
        times = merged_times(json.loads(FILE_TIMES.read_text()), self.seconds, self.ran)
        ran_files = {file for file, _ in self.ran}
        peaks = json.loads(FILE_MEMORY.read_text())
        peaks.update({file: round(peak, 1) for file, peak in self.peaks.items() if file in ran_files})
        peaks = {file: peaks[file] for file in suite_files() if file in peaks}
        FILE_TIMES.write_text(json.dumps(times, indent=1) + "\n")
        FILE_MEMORY.write_text(json.dumps(peaks, indent=1, sort_keys=True) + "\n")
        if self.expected:
            writer.line(f"--write-file-times: written, expected failures: {sorted(self.expected)}", yellow=True)

    def pytest_terminal_summary(self, terminalreporter):
        if self.rss_reset_failed:
            terminalreporter.write_line(f"WARNING: --write-file-times could not write {CLEAR_REFS} "
                                        "(no peaks recorded for affected files)", yellow=True)


def time_class(keywords):
    """The class of a test: lean, else slow, else fast (`keywords` holds node names too: none may be named so)."""
    return "lean" if "lean" in keywords else "slow" if "slow" in keywords else "fast"


def merged_times(table, seconds, ran):
    """``table`` with each file of ``seconds`` (file -> class -> s) rebuilt: measured where the class ran (at least
    0.1 s), the old value where it was collected but all skipped, and no entry for a class the file no longer has; in
    path order."""
    merged = {file: dict(classes) for file, classes in table.items()}
    for file, classes in seconds.items():
        old = table.get(file, {})
        merged[file] = {kind: max(round(value, 1), 0.1) if (file, kind) in ran else old[kind]
                        for kind, value in classes.items() if (file, kind) in ran or kind in old}
    return dict(sorted(merged.items()))


def pytest_configure(config):
    budget = config.getoption("memory_budget")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise pytest.UsageError("--memory-budget needs a positive, finite number of GiB")
    if budget is None and sys.platform != "linux" and config.getoption("dist", None) == "loadfile":
        raise pytest.UsageError("--dist loadfile off Linux needs --memory-budget GiB (no MemTotal default)")
    shard = config.getoption("shard")
    if shard is not None:
        parse_shard(shard)
    worker = getattr(config, "workerinput", None)    # computed once, by the controller; xdist workers get it as input
    if worker:
        config.stash[prebuild.RUN_NONCE] = worker["run_nonce"]
    config.pluginmanager.register(UnsureFiles(), "unsure files")
    if config.getoption("expect_failure") and not config.getoption("write_file_times"):
        raise pytest.UsageError("--expect-failure needs --write-file-times")
    if config.getoption("write_file_times"):
        partial = [flag for flag, dest in PARTIAL_RUN_OPTIONS if getattr(config.option, dest, None)]
        partial += [arg for arg in config.args if "::" in arg]      # a node id runs part of its file
        if config.getoption("replicas") != "full":      # the full-replica tests would record near-zero times
            partial.append("--replicas " + config.getoption("replicas"))
        if partial:
            raise pytest.UsageError(f"--write-file-times needs a complete run, not {', '.join(partial)}")
        if not worker:      # under xdist only the controller sees every report and writes
            config.pluginmanager.register(FileTimes(config.getoption("expect_failure"),
                                                    config.getoption("shard") is not None))
    ref, map_path = config.getoption("changed_since"), config.getoption("select_from_map")
    if ref is not None and map_path is not None:
        raise pytest.UsageError("--changed-since and --select-from-map are two selections: give one")
    if ref is not None:
        config.stash[CHANGED_SELECTION] = worker["changed_selection"] if worker else changed_selection(ref)
    if map_path is not None:
        config.stash[MAP_SELECTION] = worker["map_selection"] if worker else map_selection(map_path, config)


def changed_selection(ref):
    """The test files a change since ``ref`` can affect (a test file named on the command line runs regardless)."""
    try:
        changed = test_select.changed_since(ref, ROOT)
    except subprocess.CalledProcessError as error:
        raise pytest.UsageError(f"--changed-since {ref}: {error.stderr.strip()}") from None
    return test_select.Graph(ROOT).select(changed)


def map_selection(path, config):
    """The test files the dependency map at ``path`` selects (the map is the full suite's, at `--replicas full`)."""
    if config.getoption("replicas") != "full":
        raise pytest.UsageError("--select-from-map: the map is recorded with --replicas full")
    try:
        return list(dep_map.map_select(dep_map.read_map(path), len(config.getoption("tx", None) or ()), ROOT))
    except (subprocess.CalledProcessError, ValueError) as error:
        raise pytest.UsageError(f"--select-from-map: {getattr(error, 'stderr', None) or error}") from None


@pytest.hookimpl(wrapper=True)     # outside conftest's (registered after it), so the reset precedes `prebuild.running`
def pytest_runtest_protocol(item, nextitem):
    """With `--write-file-times` on Linux: the peak RSS is reset before a module's first item and read after its last
    (`pytest_runtest_teardown`)."""
    config = item.config
    if config.getoption("write_file_times") and sys.platform == "linux":
        if RSS_RESET not in config.stash:
            try:
                CLEAR_REFS.write_text("5")
            except OSError:
                config.stash[RSS_RESET] = False
            else:
                config.stash[RSS_RESET] = True
        if nextitem is None or nextitem.module is not item.module:
            item.stash[RSS_RESET] = config.stash[RSS_RESET]
            del config.stash[RSS_RESET]
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    result = yield
    if RSS_RESET in item.stash:
        peak = proc_gib("/proc/self/status", "VmHWM:") if item.stash[RSS_RESET] else None
        item.user_properties.append((PEAK_RSS, peak))
    return result


def proc_gib(path, field):
    with open(path) as lines:
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith(field))


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    node.workerinput["run_nonce"] = node.config.stash[prebuild.RUN_NONCE]
    if node.config.getvalue("dist") == "loadfile":
        _, node.workerinput["heavy_peaks"], _ = memory_plan(node.config, node.workerinput["workercount"])
    if CHANGED_SELECTION in node.config.stash:
        node.workerinput["changed_selection"] = node.config.stash[CHANGED_SELECTION]
    if MAP_SELECTION in node.config.stash:
        node.workerinput["map_selection"] = node.config.stash[MAP_SELECTION]


def pytest_ignore_collect(collection_path, config):
    selected = config.stash.get(CHANGED_SELECTION, None)
    if selected is None or collection_path.parent != ROOT / "tests" or not collection_path.name.startswith("test_"):
        return None
    return True if collection_path.relative_to(ROOT).as_posix() not in selected else None


def parse_shard(text):
    """`I/N` as (I, N) with 1 <= I <= N."""
    try:
        index, count = map(int, text.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard expects I/N with integers, got {text!r}") from None
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard I/N needs 1 <= I <= N, got {text!r}")
    return index, count


def file_weights(times, files, classes=None):
    """Seconds per file: the sum over its ``classes`` (file -> class names; default every class the table has of it).
    A file with none of them in the table weighs the median of the others (1.0 if none). Table entries without a
    file are ignored."""
    kept = {file: [seconds for kind, seconds in times[file].items() if classes is None or kind in classes.get(file, ())]
            for file in files if file in times}
    known = {file: math.fsum(seconds) for file, seconds in kept.items() if seconds}     # exact: same on every Python
    default = statistics.median(known.values()) if known else 1.0
    return {file: known.get(file, default) for file in files}


def assign_shards(weights, count):
    """Unit -> 0-based shard by greedy longest-processing-time (ties: key, then lowest shard)."""
    loads = [0.0] * count
    shard_of = {}
    for file in sorted(weights, key=lambda file: (-weights[file], file)):
        shard = loads.index(min(loads))
        shard_of[file] = shard
        loads[shard] += weights[file]
    return shard_of


def reader_units(readers):
    """File -> its `--shard` unit: the files reading a shared build (``readers``, `prebuild.readers`) are one unit,
    joined with the unit of any other build one of them reads, so each build is read, and built, in one shard."""
    unit_of: dict = {}
    for build in sorted(readers):
        files = {file_of(nodeid) for nodeid in readers[build]}
        joined = {build, *(unit_of[file] for file in files if file in unit_of)}
        unit_of = {file: build if unit in joined else unit for file, unit in unit_of.items()}
        unit_of.update(dict.fromkeys(files, build))
    return {file: f"shared build {unit}" for file, unit in unit_of.items()}


def shard_units(weights, unit_of):
    """The weights summed per unit: a file's own, unless ``unit_of`` names another. Summed exactly (`math.fsum`), so the
    machines and xdist workers, whose hash seeds order the files differently, assign the same shards."""
    members: dict = {}
    for file, weight in weights.items():
        members.setdefault(unit_of.get(file, file), []).append(weight)
    return {unit: math.fsum(unit_weights) for unit, unit_weights in members.items()}


def suite_files():
    files = (ROOT / "tests").glob("test_*.py")  # test-select: names only
    return [path.relative_to(ROOT).as_posix() for path in files]


class UnsureFiles:
    """The test files whose collection was skipped or failed in this process."""

    def __init__(self):
        self.files = set()

    def pytest_collectreport(self, report):
        if report.nodeid.endswith(".py") and report.outcome != "passed":
            self.files.add(report.nodeid)


def select_shard(config, items):
    """Keep the items of this shard's files. The assignment covers every test file on disk, never only the collected
    ones, so the shards stay disjoint and complete whatever `-m` or `-k` deselects (after this hook). Condition: every
    machine collects the same files, since the readers of a shared build (one unit) are read off the collection; a
    file whose collection was skipped or failed here is a usage error."""
    index, count = parse_shard(config.getoption("shard"))
    unsure = sorted(config.pluginmanager.get_plugin("unsure files").files)
    if unsure:
        raise pytest.UsageError(f"--shard: the collection of {unsure} was skipped or failed, so its readers of a "
                                "shared build are unknown and the machines may split the suite differently")
    suite = set(suite_files())
    unit_of = reader_units(prebuild.readers(items))
    shard_of = assign_shards(shard_units(file_weights(json.loads(FILE_TIMES.read_text()), suite), unit_of), count)
    kept, dropped = [], []
    for item in items:
        file = file_of(item.nodeid)
        if file not in suite:
            raise pytest.UsageError(f"--shard only splits tests/test_*.py files, got {file}")
        (kept if shard_of[unit_of.get(file, file)] == index - 1 else dropped).append(item)
    config.hook.pytest_deselected(items=dropped)
    items[:] = kept


def memory_plan(config, workers):
    """The budget and heavy-file peaks in GiB, plus all files with recorded peaks."""
    if MEMORY_PLAN not in config.stash:
        budget = config.getvalue("memory_budget")
        if budget is None and sys.platform == "linux":
            budget = proc_gib("/proc/meminfo", "MemTotal:") - 1.5
        peaks = {}
        heavy = {}
        if budget is not None:
            peaks = json.loads(FILE_MEMORY.read_text())
            heavy = {file: peak for file, peak in peaks.items() if peak > budget / workers}
        config.stash[MEMORY_PLAN] = budget, heavy, set(peaks)
    return config.stash[MEMORY_PLAN]


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    """Every worker's time classes (they must agree), kept for `LongestScopeFirst`'s first assignment."""
    found = json.loads(published(node.config, node.workerinput["workerid"], "classes").read_text())
    assert node.config.stash.setdefault(CLASSES, found) == found, "the workers' collections differ in test classes"


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler import LoadFileScheduling

    class LongestScopeFirst(LoadFileScheduling):
        """Start the heavy scope first, then admit workers as memory allows and hand out light scopes by duration."""

        def __init__(self, config, log):
            super().__init__(config, log)
            self.budget, self.heavy, _ = memory_plan(config, self.numnodes)
            self.light_share = self.budget / self.numnodes if self.budget is not None else 0.0
            self.weights = None
            self.last = None

        def _split_scope(self, nodeid):
            file = file_of(nodeid)
            return HEAVY_SCOPE if file in self.heavy else file

        def _assign_work_unit(self, node):
            scope = HEAVY_SCOPE
            if scope not in self.workqueue or not self._heavy_fits(self.workqueue[scope], node):
                scope = self._light_scope(node)
                if scope is None:
                    return
            self.workqueue.move_to_end(scope, last=False)
            super()._assign_work_unit(node)

        def _light_scope(self, node):
            assigned = self.assigned_work[node]
            if len(self.workqueue) == 1 and HEAVY_SCOPE in self.workqueue:
                live = [other for other in self.assigned_work if other is not node and not other.shutting_down]
                if assigned and self._pending_of(assigned) <= 1 and live:
                    node.shutdown()  # xdist needs a next item or shutdown to run a worker's last queued item.
                return None     # the last live worker waits to take the heavy scope (`_admit_waiting`)
            if not assigned and self.heavy:
                heavy = next((work[HEAVY_SCOPE] for work in self.assigned_work.values() if HEAVY_SCOPE in work), {})
                if not self._heavy_fits(heavy):
                    return None
            if self.weights is None:
                files = {*suite_files(), *(file_of(nodeid) for nodeid in self.collection)}
                self.weights = file_weights(json.loads(FILE_TIMES.read_text()), sorted(files),
                                            self.config.stash[CLASSES])
                self.last = {self._split_scope(nodeid) for build, nodeids in self.config.stash[READERS].items()
                             if build not in prebuild.ON_DEMAND for nodeid in nodeids}

            def seconds(scope):
                return sum(self.weights[file] for file in {file_of(nodeid)
                                                           for nodeid, done in self.workqueue[scope].items()
                                                           if not done})
            # Light readers go last to give the background build more time.
            return min((scope for scope in self.workqueue if scope != HEAVY_SCOPE),
                       key=lambda scope: (scope in self.last, -seconds(scope), scope))

        def _heavy_fits(self, unit, recipient=None):
            """Whether this heavy unit fits on its recipient, or alongside one more light worker."""
            peak = max((self.heavy[file_of(nodeid)] for nodeid, done in unit.items() if not done), default=0.0)
            if not peak:
                return True
            light_workers = sum(node is not recipient and HEAVY_SCOPE not in work and self._pending_of(work) > 0
                                for node, work in self.assigned_work.items())
            light_workers += recipient is None
            return not light_workers or peak + light_workers * self.light_share <= self.budget

        def _reschedule(self, node):
            if node not in self.registered_collections:  # A replacement may still be collecting.
                return
            work = self.assigned_work[node]
            waiting = not work
            super()._reschedule(node)
            if waiting and self._pending_of(work) == 1:
                super()._reschedule(node)  # A worker needs a next item or shutdown to run its first item.

        def _admit_waiting(self):
            if self.heavy and self.workqueue:
                for node, work in self.assigned_work.items():
                    if not node.shutting_down and self._pending_of(work) <= 1:
                        self._reschedule(node)

        def mark_test_complete(self, node, item_index, duration=0):
            super().mark_test_complete(node, item_index, duration)
            self._admit_waiting()

        def remove_node(self, node):
            workload = self.assigned_work[node]
            crashed = next((nodeid for unit in workload.values() for nodeid, done in unit.items() if not done), None)
            if crashed:
                workload[self._split_scope(crashed)][crashed] = True    # xdist would re-queue it for the next worker
                for scope in [scope for scope, unit in workload.items() if all(unit.values())]:
                    del workload[scope]     # xdist re-queues every unit: a finished one goes out empty, and hangs
            super().remove_node(node)
            self._admit_waiting()
            return crashed
    return LongestScopeFirst(config, log)


def classes_of(items):
    """File -> the time classes of its items."""
    found: dict = {}
    for item in items:
        found.setdefault(file_of(item.nodeid), set()).add(time_class(item.keywords))
    return {file: sorted(kinds) for file, kinds in found.items()}


@pytest.hookimpl(tryfirst=True)     # a worker publishes before xdist reports its collection
def pytest_collection_finish(session):
    """An xdist worker publishes the time classes of its collection."""
    config = session.config
    if hasattr(config, "workerinput"):
        published(config, config.workerinput["workerid"], "classes").write_text(json.dumps(classes_of(session.items)))


def pytest_terminal_summary(terminalreporter):
    stash = terminalreporter.config.stash
    budget, _, measured = stash.get(MEMORY_PLAN, (None, {}, set()))
    if budget is not None:
        missing = stash.get(CLASSES, {}).keys() - measured
        terminalreporter.write_line(f"--memory-budget: collected files without a recorded peak (counted light) "
                                    f"= {len(missing)}")


@pytest.hookimpl(wrapper=True, tryfirst=True)     # outside conftest's (registered after it): selects before it marks
def pytest_collection_modifyitems(config, items):
    if config.getoption("shard") is not None:
        select_shard(config, items)
    if MAP_SELECTION in config.stash:
        deselect_unmapped(config, items)
    result = yield
    heavy = getattr(config, "workerinput", {}).get("heavy_peaks", {})
    if heavy:
        def order(item):
            file = file_of(item.nodeid)
            return (-heavy[file], file) if file in heavy else (0, "")
        items.sort(key=order)
    return result


def deselect_unmapped(config, items):
    """Keep the items of the map-selected files; the others are deselected, never left uncollected, so every process
    imports what a full run's does."""
    selected = set(config.stash[MAP_SELECTION])
    dropped = [item for item in items if file_of(item.nodeid) not in selected]
    config.hook.pytest_deselected(items=dropped)
    items[:] = [item for item in items if file_of(item.nodeid) in selected]
