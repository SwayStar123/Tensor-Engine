"""`tests/file_times.json` and `file_memory.json`: the full suite fits its budget on the reference box under
`conftest`'s Budgeted scheduler, no scheduling unit (`conftest.unit_of`) is long enough to dominate that run, and
every collected unit has both rows."""
import heapq
import math
import json
import statistics

from tests.conftest import (FILE_MEMORY, FILE_TIMES, MARGIN_GIB, REFERENCE_GIB, SUITE_SECONDS, WORKERS, file_weights,
                            next_unit, unit_of)

LONGEST = SUITE_SECONDS / 3     # started first, a unit this long leaves two thirds of the run to balance the rest


def projected_run(units) -> float:
    """The makespan of `WORKERS` workers that each take `next_unit` when free, under the default budget."""
    weights = file_weights(units)
    peaks = json.loads(FILE_MEMORY.read_text())
    default = statistics.median(peaks.values())

    def peak(unit):
        return peaks.get(unit, default)

    queue, running, now = set(units), [], 0.0     # running: (end, peak)
    while queue:
        held = math.fsum(peak for _, peak in running)
        unit = next_unit(queue, weights, peak, held, 0.0, REFERENCE_GIB - MARGIN_GIB) if len(running) < WORKERS else None
        if unit is None:
            now, _ = heapq.heappop(running)
            continue
        queue.remove(unit)
        heapq.heappush(running, (now + weights[unit], peak(unit)))
    return max((end for end, _ in running), default=now)


def test_no_unit_takes_longer_than_its_share_of_the_run():
    times = json.loads(FILE_TIMES.read_text())
    assert not {unit: seconds for unit, seconds in times.items() if seconds > LONGEST}


def test_the_full_suite_fits_one_box_in_an_hour():
    assert projected_run(json.loads(FILE_TIMES.read_text())) <= SUITE_SECONDS


def test_every_collected_unit_has_a_time_and_a_memory_row(request):
    units = {unit_of(item.nodeid) for item in request.session.items}
    times, peaks = (json.loads(table.read_text()) for table in (FILE_TIMES, FILE_MEMORY))
    assert not {unit: (unit in times, unit in peaks) for unit in units if unit not in times or unit not in peaks}
