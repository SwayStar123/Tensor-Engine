"""The suite's scheduling units, their recorded tables, the memory-budgeted `--dist loadfile` scheduler and its replay.

`file_times.json`: per unit ``[seconds, items]``, its seconds in the suite command's run on the reference box (`WORKERS`
workers on `REFERENCE_CORES` cores: a unit's time under that load, which no other box or worker count scales to).
`file_memory.json`: per unit ``[increase, retained]`` in GiB (the memory the worker's process tree holds of its own,
`conftest.tree_gib`, at its peak and end over its start: a unit's subprocesses are its own, one still running at its
end its leftover) and ``fresh``, a worker's at its first unit in a run collecting the whole suite. File pages (Lean's
mapped `.olean`s, disk cache entries) are page cache the tree's readers share: `MARGIN_GIB` and what the budget leaves
unused hold them.
"""
import heapq
import itertools
import json
import math
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest
from xdist.scheduler import LoadFileScheduling

from tests.child_process import cores
from tests.lean_runner import LEAN_SKIP_REASON

ROOT = Path(__file__).parent.parent
FILE_TIMES = Path(__file__).with_name("file_times.json")
FILE_MEMORY = Path(__file__).with_name("file_memory.json")
START_GIB = "unit_start_gib"     # user properties: a unit's `tree_gib` on its first report, end and peak on its last
END_GIB = "unit_end_gib"
PEAK_GIB = "unit_peak_gib"
UNPEAKED = pytest.StashKey[int]()   # collected units without a memory row (`Budgeted` counts the largest rows)
WORKERS = 14                # the suite command's `-n` on its reference box, an xlarge (16 vCPU, 32 GB)
REFERENCE_CORES = 16
REFERENCE_GIB = 32e9 / 2**30
MARGIN_GIB = 1.5            # `--memory-budget`'s Linux default: MemTotal less this
SUITE_SECONDS = 3600.0      # the full suite's budget on the reference box
ITEM = "\t"                         # the replay's item ids: unit, ITEM, index
# (flag, option destination) of the selections that run part of a file; the cache options exist only with the
# cacheprovider plugin
PARTIAL_RUN_OPTIONS = (("-m", "markexpr"), ("-k", "keyword"), ("--deselect", "deselect"), ("--lf", "lf"),
                       ("--sw", "stepwise"), ("--sw-skip", "stepwise_skip"))
# files over one worker's share whose tests share at most a few in-process caches (derivations are shared on disk,
# `tests/derive_cache.py`): scheduled, timed and capped test by test
PER_TEST = frozenset({
    "tests/test_behaviour_dump.py",
    "tests/test_claims.py",
    "tests/test_conformance.py",
    "tests/test_conformance_coverage_replica.py",
    "tests/test_damped.py",
    "tests/test_generality_audit_lean.py",
    "tests/test_lineage.py",
    "tests/test_plants.py",
    "tests/test_routing.py",
    "tests/test_rulecheck_differential_attributes_core.py",
    "tests/test_rulecheck_differential_corpus.py",
})
# files whose tests share process state by their first parameter (a conformance case's runs): a unit per first
# parameter id (up to its first "-"), and one for the tests without parameters
BY_FIRST_PARAMETER = frozenset({"tests/test_conformance_cases.py"})
# files whose units each build a run's shared entry (`tests.disk_cache`) that other units read: handed out first, so
# the entries build in parallel, each charged to its own unit
FIRST = frozenset({"tests/test_primcheck_coverage_a.py", "tests/test_primcheck_coverage_b.py",
                   "tests/test_primcheck_coverage_c.py", "tests/test_primcheck_coverage_d.py",
                   "tests/test_rulecheck_differential_corpus.py"})
# the units reading those entries (their tests request a `READ_FIXTURES` fixture): held back until every `FIRST` unit
# has started, so none builds one outside its own row
READ_FIXTURES = ("rulecheck_corpus", "primcheck_dumps")
READERS = frozenset({
    "tests/test_primcheck_coverage.py",
    "tests/test_rulecheck_differential_attributes_core.py::test_attribute_corpus_preserves_mutated_query_owners",
    "tests/test_rulecheck_differential_attributes_core.py::test_attribute_discovery_query_paths_cover_corpus_assumptions",
    "tests/test_rulecheck_differential_attributes_core.py::test_every_branch_of_a_modelled_rule_is_exercised",
    "tests/test_rulecheck_differential_attributes_core.py::test_every_rule_set_branch_is_exercised",
    "tests/test_rulecheck_differential_attributes_core.py::test_the_queries_reach_every_kind_channel_and_reading",
    "tests/test_rulecheck_differential_attributes_helpers_d.py",
    "tests/test_rulecheck_differential_attributes_mutation.py",
})


def file_of(nodeid):
    return nodeid.split("::", 1)[0]


def unit_of(nodeid):
    """The scheduling unit of a test: itself in a `PER_TEST` file, ``file::[id]`` in a `BY_FIRST_PARAMETER` file, else
    its file."""
    file = file_of(nodeid)
    if file in PER_TEST:
        return nodeid
    if file in BY_FIRST_PARAMETER and nodeid.endswith("]"):
        return f"{file}::[{nodeid.split('[', 1)[1].split('-', 1)[0].removesuffix(']')}]"
    return file


def suite_files():
    return [path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("test_*.py")]


def read(table):
    return json.loads(table.read_text())


def weights(times, units):
    """Reference seconds per unit; a unit without a row weighs the median row (1 s if none)."""
    seconds = {unit: row[0] for unit, row in times["seconds"].items()}
    default = statistics.median(seconds.values()) if seconds else 1.0
    return {unit: seconds.get(unit, default) for unit in units}


def rows(memory):
    """A unit's ``(increase, retained)``; a unit without a row gets the largest of each (the full run fails on it:
    `test_every_collected_unit_has_a_time_and_a_memory_row`)."""
    units = memory["units"]
    default = tuple(max(column) for column in zip(*units.values())) if units else (0.0, 0.0)
    return lambda unit: tuple(units.get(unit, default))


def held(start, units, row):
    """A worker's projected peak from the memory it holds at ``start`` over its unfinished ``units`` in turn (each one's
    increase on top of what the earlier ones retain), and what it holds after them."""
    peak = base = start
    for unit in units:
        increase, retained = row(unit)
        peak, base = max(peak, base + increase), base + retained
    return peak, base


class Budgeted(LoadFileScheduling):
    """Hand out the units in `_order`, each when its worker's last item is pending and only while every worker's
    projected peak fits ``budget`` (`held` from its live `tree_gib`: its latest unit start or end report; a unit beside
    no other worker always fits). A refused worker waits on its last item (xdist runs an item once the next one or a
    shutdown arrives); when every worker waits and none is shutting down, one is shut down: one whose only unit is a
    `FIRST` one not started (its shutdown starts it), else the one holding the most. A worker whose own leftover is
    all that keeps the smallest queued unit out (it fits beside a fresh worker) is shut down too, freeing the memory.
    `READERS` wait for every `FIRST` unit to start, except on the worker holding every unstarted one."""

    def __init__(self, config, log=None, *, budget, times, memory):
        super().__init__(config, log)
        self.budget, self.times, self.memory = budget, times, memory
        self.row, self.weights, self.increases = rows(memory), None, []
        self.live, self.refused, self.started = {}, set(), set()

    def pytest_runtest_logreport(self, report):
        node = getattr(report, "node", None)
        for name, value in report.user_properties:
            if name in (START_GIB, END_GIB) and node is not None:
                self.live[node] = value
            if name == START_GIB and file_of(unit := self._split_scope(report.nodeid)) in FIRST:
                self.started.add(unit)
                if self.weights is not None and not self._unstarted():
                    self._admit_waiting()       # the readers may go out now

    def _unstarted(self):
        """The `FIRST` units not started: queued, or assigned with no start report yet."""
        assigned = (unit for work in self.assigned_work.values() for unit in work)
        return {unit for unit in itertools.chain(self.workqueue, assigned)
                if file_of(unit) in FIRST and unit not in self.started}

    def _plan(self):
        if self.weights is None:
            units = {self._split_scope(nodeid) for nodeid in self.collection}
            self.weights = weights(self.times, units)
            self.config.stash[UNPEAKED] = len(units - self.memory["units"].keys())
            self._order()

    def _order(self):
        """The queue `FIRST` units first, then those whose increase is at least a worker's share of the budget (they
        fit only while the workers hold little: largest increase first, as a smaller one would hold the room it
        needs), then the rest, units leaving a leftover last, longest first."""
        def key(unit):
            increase, retained = self.row(unit)     # a unit without a row counts the largest rows, as in `rows`
            group = 0 if increase >= self.budget / self.numnodes else 2 if retained > 0 else 1
            return file_of(unit) not in FIRST, group, -increase if group == 0 else -self.weights[unit], unit
        for scope in sorted(self.workqueue, key=key):
            self.workqueue.move_to_end(scope)

    def _split_scope(self, nodeid):
        return unit_of(nodeid)

    def _held(self, node):
        return held(self.live.get(node, self.memory["fresh"]), list(self.assigned_work[node]), self.row)

    def _load(self, node):
        return self._held(node)[0]

    def _assign_work_unit(self, node):
        """Assign the first unit in `_order` that fits; refuse (False) when none does."""
        if not self.workqueue:
            return False
        self._plan()
        others = [self._load(other) for other in self.assigned_work if other is not node]
        peak, base = self._held(node)
        room = self.budget - math.fsum(others)
        limit = math.inf if not others else room - base if peak <= room else -math.inf    # the largest increase
        unstarted = self._unstarted()
        elsewhere = unstarted - self.assigned_work[node].keys()      # a reader here runs after this worker's own
        eligible = [unit for unit in self.workqueue if not (elsewhere and unit in READERS)]
        fresh = self.memory["fresh"]
        smallest = min((self.row(unit)[0] for unit in eligible), default=math.inf)
        if any(not other.shutting_down for other in self.assigned_work if other is not node) and peak <= room and \
                room - base < smallest <= room - fresh:
            node.shutdown()     # its leftover alone blocks the queue: freeing it lets the others run the unit
            return False
        scope = next((unit for unit in eligible if self.row(unit)[0] <= limit), None)
        if scope is None:
            self.refused.add(node)
            waiting = [other for other in self.assigned_work if not other.shutting_down]
            draining = any(other.shutting_down for other in self.assigned_work)    # its removal re-offers the rest
            if not draining and self.refused.issuperset(waiting):
                stranded = [other for other in waiting if len(work := self.assigned_work[other]) == 1 and
                            next(iter(work)) in unstarted]
                most = max(waiting, key=lambda other: self.live.get(other, self.memory["fresh"]))
                (stranded or [most])[0].shutdown()
            return False
        self.refused.discard(node)
        self.workqueue.move_to_end(scope, last=False)
        super()._assign_work_unit(node)
        return True

    def _reschedule(self, node):
        if node not in self.registered_collections or node.shutting_down:  # A node may still be collecting.
            return
        while self.workqueue and self._pending_of(self.assigned_work[node]) <= 1 and self._assign_work_unit(node):
            pass
        if not self.workqueue:
            node.shutdown()

    def _admit_waiting(self):
        for node, work in list(self.assigned_work.items()):
            if not node.shutting_down and self._pending_of(work) <= 1:
                self._reschedule(node)

    def mark_test_complete(self, node, item_index, duration=0):
        """As xdist, but a finished unit leaves its worker's work (what `_held` reads) before the worker is offered
        more."""
        nodeid = self.registered_collections[node][item_index]
        work = self.assigned_work[node]
        unit = work[self._split_scope(nodeid)]
        unit[nodeid] = True
        if all(unit.values()):
            del work[self._split_scope(nodeid)]
        self._reschedule(node)
        self._admit_waiting()

    def remove_node(self, node):
        workload = self.assigned_work[node]
        crashed = next((nodeid for unit in workload.values() for nodeid, done in unit.items() if not done), None)
        if crashed:
            workload[self._split_scope(crashed)][crashed] = True    # xdist would re-queue it for the next worker
            for scope in [scope for scope, unit in workload.items() if all(unit.values())]:
                del workload[scope]     # xdist re-queues every unit: a finished one goes out empty, and hangs
        super().remove_node(node)
        if crashed and self.weights is not None:
            self._order()
        self.live.pop(node, None)
        self.refused.discard(node)
        self._admit_waiting()
        return crashed


class _Worker:
    """A simulated xdist worker, as `Budgeted` sees one."""

    def __init__(self, index, clock, decisions):
        self.index, self.clock, self.decisions = index, clock, decisions
        self.gateway = SimpleNamespace(id=f"gw{index}")
        self.sent, self.shutting_down = [], False

    def send_runtest_some(self, indices):
        self.sent += indices

    def shutdown(self):
        if not self.shutting_down:
            self.decisions.append((self.clock[0], self.index, None))
        self.shutting_down = True


class _Replayed(Budgeted):
    def _split_scope(self, nodeid):
        return nodeid.split(ITEM, 1)[0]


def projected_run(times, memory, workers, budget):
    """`Budgeted` on ``workers`` simulated workers: a unit's recorded items share its reference seconds, and a worker
    runs an item once the next one or its shutdown arrives (xdist's protocol); a worker's memory starts at ``fresh`` and
    gains each unit's retained memory. Returns the makespan and the decisions ``(time, worker, unit)``, ``unit`` None
    for a shutdown."""
    units = sorted(times["seconds"])
    items = [f"{unit}{ITEM}{index}" for unit in units for index in range(times["seconds"][unit][1])]
    clock, decisions = [0.0], []
    config = SimpleNamespace(getvalue={"tx": [f"{workers}*popen"]}.get, option=SimpleNamespace(loadscopereorder=False),
                             stash=pytest.Stash())
    scheduler = _Replayed(config, budget=budget, times=times, memory=memory)
    nodes = [_Worker(index, clock, decisions) for index in range(workers)]
    for node in nodes:
        scheduler.add_node(node)
    for node in nodes:
        scheduler.add_node_collection(node, items)
    seconds, row = weights(times, units), rows(memory)
    live, ran, busy, ends = {node: memory["fresh"] for node in nodes}, {node: 0 for node in nodes}, set(), []

    def report(node, name, item):
        properties = [(name, live[node])]
        scheduler.pytest_runtest_logreport(SimpleNamespace(node=node, nodeid=items[item], user_properties=properties))

    def progress(node):
        """Start what ``node`` can run now; whether anything happened."""
        if node not in busy and ran[node] < len(node.sent) and (ran[node] + 1 < len(node.sent) or node.shutting_down):
            unit, index = items[node.sent[ran[node]]].split(ITEM)
            if index == "0":
                decisions.append((clock[0], node.index, unit))
                report(node, START_GIB, node.sent[ran[node]])
            busy.add(node)
            heapq.heappush(ends, (clock[0] + seconds[unit] / times["seconds"][unit][1], node.index))
            return True
        if node.shutting_down and node not in busy and ran[node] == len(node.sent) and node in scheduler.assigned_work:
            scheduler.remove_node(node)
            return True
        return False

    def settle():
        while sum(progress(node) for node in nodes):
            pass

    scheduler.schedule()
    settle()
    while ends:
        clock[0], index = heapq.heappop(ends)
        node = nodes[index]
        item = node.sent[ran[node]]
        unit, position = items[item].split(ITEM)
        busy.discard(node)
        ran[node] += 1
        if int(position) + 1 == times["seconds"][unit][1]:
            live[node] += row(unit)[1]
            report(node, END_GIB, item)
        scheduler.mark_test_complete(node, item)
        settle()
    if scheduler.workqueue or scheduler.assigned_work:
        raise RuntimeError(f"the replay stopped with {len(scheduler.workqueue)} units queued")
    return clock[0], decisions


class RecordTimes:
    """The controller's (or a serial run's) `--record-times`: each report streams to LOG as it ends. A unit keeps its
    old rows when a test of it failed, skipped for want of Lean, has no report (a crashed worker), or none of its
    tests ran (a skip is not its cost; an expected failure is). Time rows are written only from the suite command's
    run on the reference box."""

    def __init__(self, log, only=None):
        self.log = open(log, "a", encoding="utf-8")
        self.only = only
        self.seconds, self.memory, self.first = {}, {}, {}
        self.collected, self.reported, self.failed, self.ran = set(), set(), set(), set()
        self.peak_reset_failed = False

    def pytest_collection_finish(self, session):
        self.collected.update(item.nodeid for item in session.items)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collected.update(ids)      # the xdist controller collects nothing itself

    def pytest_runtest_logreport(self, report):
        unit = unit_of(report.nodeid)
        record = {"file": file_of(report.nodeid), "test": report.nodeid, "when": report.when,
                  "seconds": report.duration}
        sizes = self.memory.setdefault(unit, {})
        for name, value in report.user_properties:
            if name == PEAK_GIB and value is None:
                self.peak_reset_failed = True
            elif name in (START_GIB, END_GIB, PEAK_GIB):
                sizes[name] = record[name] = value
                self.first.setdefault(getattr(report, "node", None), value)
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()
        self.seconds[unit] = self.seconds.get(unit, 0.0) + report.duration
        self.reported.add(report.nodeid)
        if report.failed or (report.skipped and LEAN_SKIP_REASON in str(report.longrepr)):
            self.failed.add(unit)
        if report.when == "call" and (report.passed or hasattr(report, "wasxfail")):    # an expected failure ran
            self.ran.add(unit)

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.add(unit_of(report.nodeid))

    def pytest_sessionfinish(self, session, exitstatus):
        self.log.close()
        writer = session.config.get_terminal_writer()
        partial = [flag for flag, dest in PARTIAL_RUN_OPTIONS if getattr(session.config.option, dest, None)]
        partial += [arg for arg in session.config.args if "::" in arg]      # a node id runs part of its file
        if exitstatus in (pytest.ExitCode.INTERRUPTED, pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERNAL_ERROR):
            partial.append(f"exit status {exitstatus!s}")
        if partial:
            writer.line(f"--record-times: not a run of whole files ({', '.join(partial)}), tables not written",
                        yellow=True)
            return
        unsettled = (self.failed | {unit_of(nodeid) for nodeid in (self.collected - self.reported)}
                     | (self.seconds.keys() - self.ran))
        # a row per unit: a suite file's, or a part's of a split file (of a file this run collected, a collected one's)
        ran = {file_of(nodeid) for nodeid in self.collected}
        split = PER_TEST | BY_FIRST_PARAMETER
        current = (set(suite_files()) - split) | {unit_of(nodeid) for nodeid in self.collected}

        def kept(unit):
            # a split file that did not run keeps its parts' rows (and a `BY_FIRST_PARAMETER` file its own)
            return unit in current or (file_of(unit) in (split - ran)
                                       and (unit != file_of(unit) or unit in BY_FIRST_PARAMETER))

        def merged(old, new):
            rows = old | {unit: row for unit, row in new.items() if unit not in unsettled}
            return {unit: rows[unit] for unit in sorted(rows) if kept(unit)}
        notes = []
        option = session.config.option
        reference = (cores() == REFERENCE_CORES and getattr(option, "numprocesses", None) == WORKERS
                     and not getattr(option, "maxprocesses", None) and ran >= set(suite_files()))
        if self.only != "memory" and not reference:
            notes.append(f"time rows kept (not the whole suite on {WORKERS} workers on {REFERENCE_CORES} cores)")
        elif self.only != "memory":
            items = {}
            for nodeid in self.collected:
                items[unit_of(nodeid)] = items.get(unit_of(nodeid), 0) + 1
            seconds = {unit: [max(round(value, 1), 0.1), items[unit]] for unit, value in self.seconds.items()
                       if unit in items}
            write(FILE_TIMES, {"seconds": merged(read(FILE_TIMES)["seconds"], seconds)})
        if self.only != "times":
            memory = read(FILE_MEMORY)
            units = {unit: [round(sizes[PEAK_GIB] - sizes[START_GIB], 2), round(sizes[END_GIB] - sizes[START_GIB], 2)]
                     for unit, sizes in self.memory.items() if sizes.keys() >= {START_GIB, END_GIB, PEAK_GIB}}
            if units and ran >= set(suite_files()):   # a worker's first start holds the imports of what it collected
                memory["fresh"] = round(statistics.median(self.first.values()), 2)
            write(FILE_MEMORY, memory | {"units": merged(memory["units"], units)})
        written = [table for table, wrote in (("times", self.only != "memory" and reference),
                                              ("memory", self.only != "times")) if wrote]
        writer.line(f"--record-times: {' and '.join(written) or 'no'} table{'s' * (len(written) != 1)} written"
                    + (f", kept the old rows of {sorted(unsettled)}" if unsettled else "")
                    + "".join(f"; {note}" for note in notes), yellow=True)

    def pytest_terminal_summary(self, terminalreporter):
        if self.peak_reset_failed:
            terminalreporter.write_line("WARNING: --record-times could not reset the peak RSS "
                                        "(no memory rows recorded for affected units)", yellow=True)


def write(table, value):
    """``value`` as `table`, one unit per line."""
    lines = []
    for key, entry in value.items():
        if isinstance(entry, dict):
            body = ",\n".join(f"  {json.dumps(unit)}: {json.dumps(row)}" for unit, row in entry.items())
            lines.append(f" {json.dumps(key)}: {{\n{body}\n }}")
        else:
            lines.append(f" {json.dumps(key)}: {json.dumps(entry)}")
    temp = table.with_suffix(".tmp")
    temp.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    os.replace(temp, table)
