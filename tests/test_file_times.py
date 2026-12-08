"""`tests/file_times.json`: the full suite fits 1 hour on one xlarge box at `-n 14 --dist loadfile`, and no scheduling
unit (`conftest.unit_of`) is long enough to dominate that run."""
import heapq
import json
import statistics
from pathlib import Path

WORKERS = 14
BUDGET = 28.0       # GiB: an xlarge's 32 GB (29.8 GiB) less `--memory-budget`'s default 1.5 GiB margin
RUN = 3600.0        # seconds: the full suite's budget
LONGEST = RUN / 3   # seconds: started first, a unit this long leaves two thirds of the run to balance the rest


def projected_run(times: dict, peaks: dict) -> float:
    """The makespan of `conftest`'s Budgeted scheduler: a free worker takes the longest unit whose peak fits the
    budget beside the running units' peaks (alone, any unit runs)."""
    default = statistics.median(peaks.values())
    queue = sorted(times, key=lambda unit: (-times[unit], unit))
    running = []    # (end, peak)
    now = 0.0
    while queue:
        held = sum(peak for _, peak in running)
        unit = next((unit for unit in queue if not running or held + peaks.get(unit, default) <= BUDGET), None)
        if unit is None or len(running) == WORKERS:
            now, _ = heapq.heappop(running)
            continue
        queue.remove(unit)
        heapq.heappush(running, (now + times[unit], peaks.get(unit, default)))
    return max((end for end, _ in running), default=now)


def tables():
    here = Path(__file__).parent
    return json.loads((here / "file_times.json").read_text()), json.loads((here / "file_memory.json").read_text())


def test_no_unit_takes_longer_than_its_share_of_the_run():
    times, _ = tables()
    assert not {unit: seconds for unit, seconds in times.items() if seconds > LONGEST}


def test_the_full_suite_fits_one_box_in_an_hour():
    assert projected_run(*tables()) <= RUN

