"""The suite's scheduling units, their recorded tables, the memory-budgeted `--dist loadfile` scheduler and its replay.

`file_times.json`: per unit ``[seconds, items]``, its seconds in the suite command's run on the reference box (`WORKERS`
workers on `REFERENCE_CORES` cores: a unit's time under that load, which no other box or worker count scales to) and
``wall``, that run's measured seconds (`tests.verdicts`: summed over a resumed run's segments).
`file_memory.json`: per unit ``[increase, retained]`` in GiB (the memory the worker's process tree holds of its own,
`conftest.tree_gib`, at its peak and end over its start: a unit's subprocesses are its own, one still running at its
end its leftover) and ``fresh``, a worker's at its first unit in a run collecting the whole suite. File pages (Lean's
mapped `.olean`s, disk cache entries) are page cache the tree's readers share: `MARGIN_GIB` and what the budget leaves
unused hold them.
"""
import collections
import contextlib
import heapq
import itertools
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from xdist.scheduler import LoadFileScheduling


ROOT = Path(__file__).parent.parent
FILE_TIMES = Path(__file__).with_name("file_times.json")
FILE_MEMORY = Path(__file__).with_name("file_memory.json")
START_GIB = "unit_start_gib"     # user properties: a unit's `tree_gib` on its first report, end and peak on its last
END_GIB = "unit_end_gib"
PEAK_GIB = "unit_peak_gib"
UNPEAKED = pytest.StashKey[int]()   # collected units without a memory row (`Budgeted` counts the largest rows)
WORKERS = 14                # the suite command's `-n` on its reference box, an xlarge (16 vCPU, 32 GB)
REFERENCE_CORES = 16
MARGIN_GIB = 1.5            # `--memory-budget`'s Linux default: MemTotal less this
SUITE_SECONDS = 3600.0      # the full suite's budget on the reference box
# what a replacement worker costs before its first test: the baseline full run of b7a039b1a at -n 14 on the reference
# box took 167 s from session start to the workers' first tests (a lone `--collect-only` there, loaded: 246 s)
RESTART_SECONDS = 167.0
EXIT_POLL_SECONDS = 1.0     # how often an ended worker's process is checked for its exit
EXIT_SECONDS = 10.0         # how long it may take to exit before it is killed (xdist's own `EXIT_TIMEOUT`)
ITEM = "\t"                         # the replay's item ids: unit, ITEM, index
# (flag, option destination) of the selections that run part of a file; the cache options exist only with the
# cacheprovider plugin
PARTIAL_RUN_OPTIONS = (("-m", "markexpr"), ("-k", "keyword"), ("--deselect", "deselect"), ("--nodes-from", "nodes_from"),
                       ("--lf", "lf"), ("--sw", "stepwise"), ("--sw-skip", "stepwise_skip"))
# files over one worker's share whose tests share at most a few in-process caches (derivations are shared on disk,
# `tests/derive_cache.py`): scheduled, timed and capped test by test
PER_TEST = frozenset({
    "tests/test_behaviour_dump.py",
    "tests/test_conformance.py",
    "tests/test_conformance_coverage_replica.py",
    "tests/test_damped.py",
    "tests/test_generality_audit_lean.py",
    "tests/test_lineage.py",
    "tests/test_plants.py",
    "tests/test_rule_findings_grid.py",
    "tests/test_rulecheck_differential_attributes_core.py",
    "tests/test_rulecheck_differential_corpus.py",
    "tests/test_train.py",
})
# files whose tests share process state by their first parameter (a conformance case's runs): a unit per first
# parameter id (up to its first "-"), and one for the tests without parameters
BY_FIRST_PARAMETER = frozenset({"tests/test_conformance_cases.py"})
# files whose units each build a run's shared entry (`tests.disk_cache`) that other units read: handed out first, so
# the entries build in parallel, each charged to its own unit
FIRST = frozenset({"tests/test_rulecheck_differential_corpus.py"})
# the units reading those entries (their tests request conftest's `rulecheck_corpus`): held back until every `FIRST`
# unit has started, so none builds one outside its own row
READERS = frozenset({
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
    """A unit's ``(increase, retained)``; a unit without a row gets the largest of each
    (`test_the_rows_are_the_units_the_suite_collects` fails on it)."""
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


def report_pid(config):
    """An xdist worker reports its pid in its `workeroutput`, so the controller can see its process exit."""
    if hasattr(config, "workeroutput"):
        config.workeroutput["pid"] = os.getpid()


def exited(process):
    """Whether ``process`` (a `psutil.Process`, None for none) has exited: gone, or a zombie no one reaped yet."""
    try:
        return process is None or process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


class Budgeted(LoadFileScheduling):
    """Hand out the units in `_order`, each when its worker's last item is pending and only while every worker's
    projected peak fits ``budget`` (`held` from its live `tree_gib`: its latest unit start or end report; a starting
    replacement counts `fresh`; a unit beside no other worker always fits). A refused worker waits. One holding an item
    (xdist runs one once the next one or a shutdown arrives) still refused ``restart`` seconds on, woken then whether
    or not a test ends, is recycled: shut down, it runs the item admitted with its peak and frees its leftover, and a
    fresh worker replaces it, as xdist replaces a crashed one (ski rental: waiting past what a restart costs costs more
    than restarting). A worker ending while units are queued is charged until its process has exited, and only then
    replaced. When every worker waits and none is starting, ending or shutting down (no event would come), the holder
    holding the most is recycled, else the fresh worker holding the most shut down. `READERS` wait for every `FIRST`
    unit to start, except on the worker holding every unstarted one. ``clock``: the time decisions read."""

    def __init__(self, config, log=None, *, budget, times, memory, restart, clock=time.monotonic):
        super().__init__(config, log)
        self.budget, self.times, self.memory, self.restart, self.clock = budget, times, memory, restart, clock
        self.row, self.weights = rows(memory), None
        self.live, self.refused, self.started, self.recycled = {}, {}, set(), set()     # refused: since when
        self.starting = set()       # replacements not yet added
        self.armed = None           # when the earliest wake armed and not yet handled is due
        self.exiting = {}           # an ended worker's process that may live on: (process, load, replace, ended at)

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
        others += [self.memory["fresh"]] * len(self.starting) + [load for _, load, _, _ in self.exiting.values()]
        peak, base = self._held(node)
        room = self.budget - math.fsum(others)
        limit = math.inf if not others else room - base if peak <= room else -math.inf    # the largest increase
        elsewhere = self._unstarted() - self.assigned_work[node].keys()    # a reader here runs after this worker's own
        scope = next((unit for unit in self.workqueue if self.row(unit)[0] <= limit
                      and not (elsewhere and unit in READERS)), None)
        if scope is None:
            holds = self._pending_of(self.assigned_work[node])
            due = self.refused.setdefault(node, self.clock()) + self.restart
            if holds and self.clock() < due:
                self._arm(due)
            if holds and self.clock() >= due:
                self._recycle(node)
            elif self.refused.keys() >= set(self.assigned_work) and not self.starting and not self.exiting and \
                    not any(other.shutting_down for other in self.assigned_work):
                holders = [other for other in self.assigned_work if self._pending_of(self.assigned_work[other])]
                most = max(holders or self.assigned_work, key=lambda other: self.live.get(other, self.memory["fresh"]))
                if holders:
                    self._recycle(most)
                else:
                    most.shutdown()
            return False
        self.refused.pop(node, None)
        self.workqueue.move_to_end(scope, last=False)
        super()._assign_work_unit(node)
        return True

    def add_node(self, node):
        super().add_node(node)
        self.starting.discard(node)

    def add_node_collection(self, node, collection, group_names=None):
        """As xdist; a replacement whose collection differs is not registered, so it is shut down (unregistered, it
        would never be offered work, nor let the run count as stuck): charged until its process exits."""
        super().add_node_collection(node, collection)
        if node not in self.registered_collections:
            node.shutdown()

    def pytest_testnodedown(self, node, error):
        """A worker that ended cleanly while units are queued has its gateway closed, so its process exits now rather
        than at the session's end, and stays charged until it has; a recycled one is replaced then. If no other worker
        is left (xdist ends the run once none is active), its exit is awaited here and the replacement started at once.
        A replacement that never joined (or one that ended before it was added) is charged no more."""
        self.starting.discard(node)
        if error is None and self.workqueue:
            load = self._load(node) if node in self.assigned_work else self.memory["fresh"]
            process = self._close(node)
            self.exiting[node] = (process, load, node in self.recycled, self.clock())
            if node in self.recycled and not self.starting and not self.assigned_work.keys() - {node}:
                self._await(process)
            self._reap()
        self.recycled.discard(node)

    def _close(self, node):
        """Close ``node``'s gateway, as xdist's teardown does; its process (None if it reported none or is gone)."""
        try:
            node.ensure_teardown()
        except OSError:     # its process died first: the channel is already gone
            pass
        try:
            return psutil.Process(node.workeroutput["pid"])
        except (KeyError, psutil.NoSuchProcess):
            return None

    def _await(self, process):
        """Wait up to `EXIT_SECONDS` for ``process`` to exit, then kill it."""
        if process is None:
            return
        try:
            process.wait(EXIT_SECONDS)
        except psutil.TimeoutExpired:
            with contextlib.suppress(psutil.Error):
                process.kill()
                process.wait(EXIT_SECONDS)
        except psutil.NoSuchProcess:
            pass

    def _reap(self):
        """Drop the charge of each ended worker whose process has exited (killed once `EXIT_SECONDS` have passed),
        starting its replacement then; poll again while one has not."""
        for node, (process, _, replace, ended) in list(self.exiting.items()):
            if not exited(process):
                if self.clock() - ended < EXIT_SECONDS:
                    continue
                self._await(process)
            del self.exiting[node]
            if replace and self.workqueue:
                replacement = self._replace(node)
                if replacement is not None:
                    self.starting.add(replacement)
        if self.exiting:
            self._arm(self.clock() + EXIT_POLL_SECONDS)

    def _recycle(self, node):
        self.recycled.add(node)
        node.shutdown()

    def _replace(self, node):
        """A fresh worker in ``node``'s place, through xdist's restart of a crashed one; None once the session ends."""
        dsession = self.config.pluginmanager.getplugin("dsession")
        if dsession.shuttingdown or dsession.shouldstop:
            return None
        return dsession._clone_node(node)

    def _arm(self, due):
        """A wake at ``due`` unless one is armed by then (a wake handled early re-arms for the rest)."""
        if self.armed is None or self.armed > due:
            self.armed = due
            self._wake(due - self.clock())

    def _woken(self):
        self.armed = None
        self._admit_waiting()

    def _wake(self, delay):
        """Re-offer the waiting workers ``delay`` seconds on even if no test ends: an event on xdist's own queue, which
        its loop dispatches to ``worker_<name>``."""
        dsession = self.config.pluginmanager.getplugin("dsession")
        dsession.worker_budget_wake = self._woken
        timer = threading.Timer(delay, dsession.queue.put, (("budget_wake", {}),))
        timer.daemon = True
        timer.start()

    def _reschedule(self, node):
        if node not in self.registered_collections or node.shutting_down:  # A node may still be collecting.
            return
        while self.workqueue and self._pending_of(self.assigned_work[node]) <= 1 and self._assign_work_unit(node):
            pass
        if not self.workqueue:
            node.shutdown()

    def _admit_waiting(self):
        self._reap()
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
        self.refused.pop(node, None)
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
    def __init__(self, config, *, replace, wake, **options):
        super().__init__(config, **options)
        self._replace, self._wake = replace, wake

    def _close(self, node):
        return None     # a simulated worker exits as it ends

    def _split_scope(self, nodeid):
        return nodeid.split(ITEM, 1)[0]


def projected_run(times, memory, workers, budget, restart=RESTART_SECONDS, join=None):
    """`Budgeted` on ``workers`` simulated workers: a unit's recorded items share its reference seconds, and a worker
    runs an item once the next one or its shutdown arrives (xdist's protocol); a worker's memory starts at ``fresh`` and
    gains each unit's retained memory; a replacement joins ``join`` (default ``restart``) seconds after its predecessor
    ends. Returns the makespan and the decisions ``(time, worker, unit)``, ``unit`` None for a shutdown."""
    units = sorted(times["seconds"])
    items = [f"{unit}{ITEM}{index}" for unit in units for index in range(times["seconds"][unit][1])]
    clock, decisions, events = [0.0], [], []    # events: (time, worker index, "end", "join" or "wake")
    config = SimpleNamespace(getvalue={"tx": [f"{workers}*popen"]}.get, option=SimpleNamespace(loadscopereorder=False),
                             stash=pytest.Stash())
    nodes = [_Worker(index, clock, decisions) for index in range(workers)]

    def replace(_):
        nodes.append(_Worker(len(nodes), clock, decisions))
        heapq.heappush(events, (clock[0] + (restart if join is None else join), nodes[-1].index, "join"))
        return nodes[-1]

    def wake(delay):
        heapq.heappush(events, (clock[0] + delay, -1, "wake"))

    scheduler = _Replayed(config, replace=replace, wake=wake, budget=budget, times=times, memory=memory,
                          restart=restart, clock=lambda: clock[0])
    for node in nodes:
        scheduler.add_node(node)
    for node in nodes:
        scheduler.add_node_collection(node, items)
    seconds, row = weights(times, units), rows(memory)
    live, ran, busy = collections.defaultdict(lambda: memory["fresh"]), collections.Counter(), set()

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
            heapq.heappush(events, (clock[0] + seconds[unit] / times["seconds"][unit][1], node.index, "end"))
            return True
        if node.shutting_down and node not in busy and ran[node] == len(node.sent) and node in scheduler.assigned_work:
            scheduler.pytest_testnodedown(node, None)
            scheduler.remove_node(node)
            return True
        return False

    def settle():
        while sum(progress(node) for node in list(nodes)):
            pass

    scheduler.schedule()
    settle()
    while events:
        at, index, kind = heapq.heappop(events)
        if kind == "wake" and not scheduler.workqueue:
            continue
        clock[0], node = at, nodes[index]
        if kind == "join":
            scheduler.add_node(node)
            scheduler.add_node_collection(node, items)
            scheduler.schedule()
        if kind != "end":
            if kind == "wake":
                scheduler._woken()
            settle()
            continue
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


CGROUP_LIMITS = {"memory": ("/sys/fs/cgroup/memory", "memory.limit_in_bytes"), "": ("/sys/fs/cgroup", "memory.max")}


def memory_gib() -> float:
    """MemTotal, or less when this process's memory cgroup or one above it is capped (v1 or v2)."""
    with open("/proc/meminfo") as lines:
        limits = [next(int(line.split()[1]) / 2**20 for line in lines if line.startswith("MemTotal:"))]
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        root, name = CGROUP_LIMITS.get(controllers, (None, None))
        for group in (Path(path), *Path(path).parents) if root else ():
            found = Path(root, group.relative_to("/"), name)
            value = found.read_text().strip() if found.exists() else "max"
            if value != "max":
                limits.append(int(value) / 2**30)
    return min(limits)


def update_tables(units, collected, reference, whole, only=None, fresh=None, wall=None):
    """Rewrite the tables from a run's ``units`` ({unit: {"seconds", "items", "memory": [increase, retained] or None}},
    settled units only: a unit that failed, was skipped for want of Lean, did not finish or
    ran no test keeps its old rows) and the units it ``collected``. A row per unit: a suite file's, or a part's of a
    split file (of a file this run collected, a collected one's). Time rows (and the measured ``wall`` seconds) from a
    ``reference`` run; another run adds only the rows of units without one (a pre-merge selection's new units, until
    the post-merge run measures them); ``fresh`` only from a ``whole`` run. ``only``: "times" or "memory" alone."""
    ran = {file_of(unit) for unit in collected}
    split = PER_TEST | BY_FIRST_PARAMETER
    current = (set(suite_files()) - split) | set(collected)

    def kept(unit):
        # a split file that did not run keeps its parts' rows (and a `BY_FIRST_PARAMETER` file its own)
        return unit in current or (file_of(unit) in (split - ran)
                                   and (unit != file_of(unit) or unit in BY_FIRST_PARAMETER))

    def merged(old, new):
        rows = old | new
        return {unit: rows[unit] for unit in sorted(rows) if kept(unit)}
    written = []
    if only != "memory":
        times = read(FILE_TIMES)
        seconds = {unit: [max(round(row["seconds"], 1), 0.1), row["items"]] for unit, row in units.items()
                   if reference or unit not in times["seconds"]}
        if reference or seconds:
            write(FILE_TIMES, {"seconds": merged(times["seconds"], seconds),
                               "wall": round(wall, 1) if reference else times["wall"]})
            written.append("times")
    if only != "times":
        memory = read(FILE_MEMORY)
        rows = {unit: row["memory"] for unit, row in units.items() if row["memory"] is not None}
        if whole and fresh is not None:
            memory["fresh"] = fresh
        write(FILE_MEMORY, memory | {"units": merged(memory["units"], rows)})
        written.append("memory")
    return written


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
