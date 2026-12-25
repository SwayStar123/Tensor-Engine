"""Prototype: where a suite run's wall time goes, against what `tests/schedule.py`'s replay projects.

    SUITE_TRACE=trace.jsonl python -m pytest -p tools.suite_trace -n 14 --dist loadfile --basetemp=<dir> [files]
    python tools/suite_trace.py trace.jsonl

The plugin (controller side) appends one line per event with the controller's clock: the run's start, each worker's
collection end and shutdown, and each report with its worker, its own start and stop and the memory readings
`tests/conftest.py` attaches. The analysis splits every worker's time from the run's start to its end into

    collection   until its collection ended
    tests        inside reports (setup, call, teardown): what `file_times.json` rows hold
    inside unit  between two reports of one scheduling unit (pytest's and xdist's per-item work)
    waiting      between two units, and from its last report to its shutdown: the scheduler held it, or its next
                 unit's module-level fixtures were not in a report
    gone         after its shutdown, until the run ended (`Budgeted` shut it down and nothing replaced it)

and replays the run twice with `schedule.projected_run`: with the table's rows for these units, and with the seconds
this run measured. The first ratio is the rows' error, the second the replay's own (it models `tests` only). Each
worker also times its waits on the run's shared builds (`Locks`): seconds inside `tests` that are another process's
build, and builds charged to whichever unit asked first.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


class Trace:
    def __init__(self, path: str):
        self.out = open(path, "a", encoding="utf-8")
        self.write(event="start")

    def write(self, **event):
        self.out.write(json.dumps({"at": time.time(), **event}) + "\n")
        self.out.flush()

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.write(event="collected", worker=node.gateway.id, items=len(ids))

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        self.write(event="down", worker=node.gateway.id)

    def pytest_runtest_logreport(self, report):
        node = getattr(report, "node", None)
        self.write(event="report", worker=node.gateway.id if node else "main", test=report.nodeid, when=report.when,
                   start=report.start, stop=report.stop, outcome=report.outcome,
                   **{name: value for name, value in report.user_properties if name.startswith("unit_")})

    def pytest_sessionfinish(self, session):
        self.write(event="end")
        self.out.close()


class Locks:
    """A worker's waits on the run's shared builds (`tests/disk_cache.py`, `tests/derive_cache.py`: one `filelock` per
    entry): per lock taken, how long it waited for another process and how long it then held it (a build, or a
    read). One line each in ``<trace>.<worker>.locks``."""

    def __init__(self, path: str):
        import filelock
        out = open(f"{path}.{os.environ.get('PYTEST_XDIST_WORKER', 'main')}.locks", "a", encoding="utf-8")
        acquire, release = filelock.BaseFileLock.acquire, filelock.BaseFileLock.release
        taken = {}

        def timed_acquire(lock, *args, **kwargs):
            asked = time.time()
            proxy = acquire(lock, *args, **kwargs)
            taken.setdefault(id(lock), (asked, time.time()))
            return proxy

        def timed_release(lock, *args, **kwargs):
            release(lock, *args, **kwargs)
            if not lock.is_locked and id(lock) in taken:
                asked, got = taken.pop(id(lock))
                out.write(json.dumps({"lock": Path(lock.lock_file).parent.name, "waited": got - asked,
                                      "held": time.time() - got}) + "\n")
                out.flush()

        filelock.BaseFileLock.acquire, filelock.BaseFileLock.release = timed_acquire, timed_release


def pytest_configure(config):
    if not os.environ.get("SUITE_TRACE"):
        return
    if hasattr(config, "workerinput"):
        Locks(os.environ["SUITE_TRACE"])
    else:
        config.pluginmanager.register(Trace(os.environ["SUITE_TRACE"]), "suite trace")


def analyse(path: Path, budget: float | None) -> str:
    from tests import schedule

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    start = next(e["at"] for e in events if e["event"] == "start")
    end = next(e["at"] for e in events if e["event"] == "end")
    collected = {e["worker"]: e["at"] for e in events if e["event"] == "collected"}
    down = {e["worker"]: e["at"] for e in events if e["event"] == "down"}
    reports = defaultdict(list)
    for e in events:
        if e["event"] == "report":
            reports[e["worker"]].append(e)
    spent = defaultdict(float)
    seconds, items, peak_live = defaultdict(float), defaultdict(set), 0.0
    for worker, mine in reports.items():
        mine.sort(key=lambda e: e["start"])
        spent["collection"] += collected.get(worker, start) - start
        cursor, unit = collected.get(worker, start), None
        for e in mine:
            this = schedule.unit_of(e["test"])
            spent["inside unit" if this == unit else "waiting"] += max(e["start"] - cursor, 0.0)
            spent["tests"] += e["stop"] - e["start"]
            seconds[this] += e["stop"] - e["start"]
            items[this].add(e["test"])
            cursor, unit = max(cursor, e["stop"]), this
            peak_live = max(peak_live, e.get(schedule.END_GIB) or 0.0, e.get(schedule.START_GIB) or 0.0)
        gone = down.get(worker, end)
        spent["waiting"] += max(gone - cursor, 0.0)
        spent["gone"] += end - gone
    workers, wall = len(reports), end - start
    out = [f"wall {wall:,.0f} s on {workers} workers = {wall * workers:,.0f} worker-seconds; {len(seconds)} units, "
           f"{sum(map(len, items.values())):,} items"]
    out += [f"  {part:12} {spent[part]:>10,.0f} s  {spent[part] / (wall * workers):6.1%}"
            for part in ("collection", "tests", "inside unit", "waiting", "gone")]
    table, memory = schedule.read(schedule.FILE_TIMES), schedule.read(schedule.FILE_MEMORY)
    rows = table["seconds"]
    known = [unit for unit in seconds if unit in rows]
    recorded = sum(rows[unit][0] for unit in known)
    out.append(f"rows: {len(known)} of {len(seconds)} units have a row; measured / row seconds = "
               f"{sum(seconds[unit] for unit in known):,.0f} / {recorded:,.0f} = "
               f"{sum(seconds[unit] for unit in known) / recorded:.2f}")
    ratios = sorted((seconds[unit] / rows[unit][0], rows[unit][0], unit) for unit in known if rows[unit][0] >= 5)
    if ratios:
        out.append("  per unit (rows >= 5 s): " + ", ".join(
            f"p{q} {ratios[min(len(ratios) - 1, len(ratios) * q // 100)][0]:.2f}" for q in (10, 50, 90)))
    budget = budget if budget is not None else 1e9
    for label, times in (("table rows", {unit: [rows[unit][0], len(items[unit])] for unit in known}),
                         ("this run's seconds", {unit: [max(value, 0.1), len(items[unit])]
                                                 for unit, value in seconds.items()})):
        projected, decisions = schedule.projected_run({"seconds": times}, memory, workers, budget)
        shutdowns = sum(unit is None for _, _, unit in decisions)
        out.append(f"replay with {label}: {projected:,.0f} s ({shutdowns} shutdowns); wall / replay = "
                   f"{wall / projected:.2f}")
    out.append(f"largest live worker memory reported: {peak_live:.2f} GiB")
    locks = [json.loads(line) for file in path.parent.glob(f"{path.name}.*.locks")
             for line in file.read_text(encoding="utf-8").splitlines()]
    for kind in sorted({lock["lock"] for lock in locks}):
        mine = [lock for lock in locks if lock["lock"] == kind]
        waited, held = sum(lock["waited"] for lock in mine), [lock["held"] for lock in mine]
        builds = [seconds for seconds in held if seconds >= 1]
        out.append(f"shared {kind}: {len(mine):,} locks taken; waited for another process {waited:,.0f} s; "
                   f"held {sum(held):,.0f} s, of it {sum(builds):,.0f} s in {len(builds)} holds of 1 s or more "
                   f"(builds, charged to the unit that asked first)")
    return "\n".join(out)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--memory-budget", type=float, metavar="GiB", help="the run's budget, for the replays")
    args = ap.parse_args()
    print(analyse(args.trace, args.memory_budget))
    return 0


if __name__ == "__main__":
    sys.exit(main())
