"""`tests/file_times.json` and `file_memory.json` (`tests/schedule.py`): the full suite fits its budget on the reference
box under the replayed `Budgeted` scheduler, no scheduling unit is long enough to dominate that run, every collected
unit has both rows, and the replay makes the decisions of a real xdist run."""
import json
import os
import subprocess
import sys

from tests.schedule import (FILE_MEMORY, FILE_TIMES, MARGIN_GIB, REFERENCE_GIB, ROOT, SUITE_SECONDS, WORKERS,
                            projected_run, read, unit_of, weights)

LONGEST = SUITE_SECONDS / 3     # started first, a unit this long leaves two thirds of the run to balance the rest
# a synthetic suite on two workers and a 20 GiB budget: (seconds, tests, increase in GiB) per unit. The two 12 GiB units
# never fit together, whatever the workers' live RSS; a one-test unit is offered its successor at once. Both change the
# decisions (replayed with every unit as two tests, or without a budget, the workers' sequences differ); events are
# >= 0.6 s apart.
SYNTHETIC = {"test_a.py": (1.5, 1, 12.0), "test_b.py": (5.4, 3, 1.0), "test_c.py": (3.6, 3, 12.0),
             "test_d.py": (6.0, 2, 1.0)}
SYNTHETIC_CONFTEST = """
import os
from pathlib import Path

from tests import conftest as suite, schedule
from tests.conftest import (pytest_addoption, pytest_runtest_protocol, pytest_runtest_teardown,
                            pytest_xdist_make_scheduler)

schedule.FILE_TIMES = Path(os.environ["SCHEDULE_TIMES"])
schedule.FILE_MEMORY = Path(os.environ["SCHEDULE_MEMORY"])


def pytest_configure(config):
    config.stash[suite.FREEZING] = False
"""
SYNTHETIC_TEST = """
import os
import time

import pytest


@pytest.mark.parametrize("index", range({tests}))
def test_part(index):
    if index == 0:
        with open(os.environ["SCHEDULE_LOG"], "a") as log:
            log.write(os.environ["PYTEST_XDIST_WORKER"] + " " + os.path.basename(__file__) + "\\n")
    time.sleep({seconds})
"""


def test_no_unit_takes_longer_than_its_share_of_the_run():
    times = read(FILE_TIMES)
    assert not {unit: seconds for unit, seconds in weights(times, times["seconds"]).items() if seconds > LONGEST}


def test_the_full_suite_fits_one_box_in_an_hour():
    seconds, _ = projected_run(read(FILE_TIMES), read(FILE_MEMORY), WORKERS, REFERENCE_GIB - MARGIN_GIB)
    assert seconds <= SUITE_SECONDS


def test_every_collected_unit_has_a_time_and_a_memory_row(request):
    units = {unit_of(item.nodeid) for item in request.session.items}
    times, memory = read(FILE_TIMES)["seconds"], read(FILE_MEMORY)["units"]
    assert not {unit: (unit in times, unit in memory) for unit in units if unit not in times or unit not in memory}


def by_worker(decisions):
    sequences = {}
    for _, worker, unit in decisions:
        if unit is not None:
            sequences.setdefault(worker, []).append(unit)
    return sorted(sequences.values())


def test_the_replay_makes_the_decisions_of_a_real_run(tmp_path):
    times = {"calibration": {}, "factor": 1.0,
             "seconds": {unit: [seconds, tests] for unit, (seconds, tests, _) in SYNTHETIC.items()}}
    memory = {"fresh": 0.6, "units": {unit: [increase, 0.0] for unit, (_, _, increase) in SYNTHETIC.items()}}
    for name, table in (("times.json", times), ("memory.json", memory)):
        (tmp_path / name).write_text(json.dumps(table))
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "pytest.ini").write_text("[pytest]\n")
    (suite / "conftest.py").write_text(SYNTHETIC_CONFTEST)
    for unit, (seconds, tests, _) in SYNTHETIC.items():
        body = SYNTHETIC_TEST.replace("{tests}", str(tests)).replace("{seconds}", str(seconds / tests))
        (suite / unit).write_text(body)
    log = tmp_path / "decisions.log"
    env = os.environ | {"PYTHONPATH": str(ROOT), "SCHEDULE_TIMES": str(tmp_path / "times.json"),
                        "SCHEDULE_MEMORY": str(tmp_path / "memory.json"), "SCHEDULE_LOG": str(log)}
    run = subprocess.run([sys.executable, "-m", "pytest", "-n", "2", "--dist", "loadfile", "--memory-budget", "20",
                          "-p", "no:cacheprovider", "-q", str(suite)], cwd=suite, env=env, capture_output=True,
                         text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    real = {}
    for line in log.read_text().splitlines():
        worker, unit = line.split()
        real.setdefault(worker, []).append(unit)
    _, replayed = projected_run(times, memory, 2, 20.0)
    assert sorted(real.values()) == by_worker(replayed)
    _, ungated = projected_run(times, memory, 2, float("inf"))
    assert by_worker(ungated) != by_worker(replayed)     # the budget decided something
