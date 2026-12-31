"""`tests/file_times.json` and `file_memory.json` (`tests/schedule.py`): the last measured run of the full suite on the
reference box fits its budget, no scheduling unit is long enough to dominate that run, the tables' rows are the units
the suite collects, and the replayed `Budgeted` scheduler makes the decisions of a real xdist run."""
import functools
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest.reports import TestReport

from tests import schedule, suite_budget, verdicts
from tests.child_process import cores
from tests.schedule import (FILE_MEMORY, FILE_TIMES, FIRST, READERS, ROOT, SUITE_SECONDS, WORKERS, projected_run, read,
                            unit_of, weights)

LONGEST = SUITE_SECONDS / 3     # started first, a unit this long leaves two thirds of the run to balance the rest
# a synthetic suite on two workers and a 12.25 GiB budget: (seconds, tests, increase, retained in GiB) per unit.
# test_e.py starts a subprocess holding `HELD` GiB that lives as long as its worker: its retained memory. Counted in
# the worker's live `tree_gib`, it changes the decisions (so does replaying it at 0 retained, the run ignoring
# children); so do the budget (replayed without one) and the item counts (replayed with every unit as two tests). The
# decisions hold for workers starting at 0.35 to 0.75 GiB and a child of 1.8 to 2.2; events are >= 0.6 s apart. Its
# `RESTART_SECONDS` is `NEVER`: no worker is recycled.
HELD = 2.0
SYNTHETIC = {"test_e.py": (4.2, 1, 2.3, HELD), "test_w.py": (2.4, 3, 4.0, 0.1), "test_x.py": (1.8, 2, 6.0, 0.1),
             "test_y.py": (1.8, 1, 4.0, 0.1)}
NEVER = 60.0        # a `RESTART_SECONDS` longer than any synthetic run
RESTART = 1.0       # the synthetic suite's `RESTART_SECONDS` where a worker is to be recycled
SYNTHETIC_CONFTEST = """
import os
from pathlib import Path

import psutil

from tests import conftest as suite, schedule, verdicts
from tests.conftest import (pytest_addoption, pytest_runtest_protocol, pytest_runtest_teardown,
                            pytest_xdist_make_scheduler)

schedule.FILE_TIMES = Path(os.environ["SCHEDULE_TIMES"])
schedule.FILE_MEMORY = Path(os.environ["SCHEDULE_MEMORY"])
schedule.RESTART_SECONDS = float(os.environ["SCHEDULE_RESTART"])
if os.environ.get("PLANT_CHILDLESS"):      # the planted fault: a worker's own RSS, its children ignored
    suite.tree_gib = lambda: psutil.Process().memory_info().rss / 2**30


def pytest_configure(config):
    schedule.report_pid(config)
    config.stash[suite.FREEZING] = False
    verdicts.configure(config)
"""
SYNTHETIC_TEST = """
import os
import subprocess
import sys
import time

import psutil
import pytest

HELD = []   # the child lives while this worker does: it reads its stdin until the worker's end closes it


def live(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("index", range({tests}))
def test_part(index):
    start = time.monotonic()
    if index == 0:
        with open(os.environ["SCHEDULE_LOG"], "a+") as log:   # a unit's worker, and how many logged workers live
            log.seek(0)
            pids = {int(line.split()[2]) for line in log.read().splitlines()} | {os.getpid()}
            alive = sum(map(live, pids))
            log.write(f"{os.environ['PYTEST_XDIST_WORKER']} {os.path.basename(__file__)} {os.getpid()} {alive}\\n")
        if {held}:
            child = subprocess.Popen([sys.executable, "-c", "import sys; held = b'x' * int({held} * 2**30); "
                                      "print(flush=True); sys.stdin.read()"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE)
            child.stdout.readline()
            HELD.append(child)
    time.sleep(max({seconds} - (time.monotonic() - start), 0))
"""


def test_no_unit_takes_longer_than_its_share_of_the_run():
    times = read(FILE_TIMES)
    assert not {unit: seconds for unit, seconds in weights(times, times["seconds"]).items() if seconds > LONGEST}


def test_the_full_suite_fits_one_box_in_an_hour():
    """The wall time the last reference run measured (`tests.verdicts`: a train's full run records it), not a replay."""
    wall = read(FILE_TIMES)["wall"]
    assert wall is not None, "no measured reference run: a train's full run on the reference box records one"
    assert wall <= SUITE_SECONDS


def test_the_tables_stay_within_the_suite_budget():
    """No change increases suite time: the recorded tables' worker-seconds and projected wall exceed the ratcheted
    budget (`tests/suite_budget.json`) by no more than the measured run-to-run noise."""
    budget = read(suite_budget.BUDGET)
    assert not suite_budget.over(budget, suite_budget.measured(read(FILE_TIMES), read(FILE_MEMORY)))


COLLECT = """
import json, sys, pytest
class Suite:
    items, failed = [], []
    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.append(report.nodeid)
    def pytest_collection_finish(self, session):
        self.items = [(item.nodeid, "rulecheck_corpus" in item.fixturenames) for item in session.items]
suite = Suite()
status = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "tests"], plugins=[suite])
with open(sys.argv[1], "w") as out:
    json.dump({"status": int(status), "items": suite.items, "failed": suite.failed}, out)
"""


@functools.cache
def suite_items() -> list[tuple[str, bool]]:
    """The whole suite's items as its run collects them (a fresh pytest collecting `tests`, whatever this session
    selected): node id, and whether the item requests conftest's `rulecheck_corpus`."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "items.json"
        env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
        env["TE_REQUIRE_LEAN"] = "0"        # collecting needs no `lake`
        run = subprocess.run([sys.executable, "-c", COLLECT, str(out)], cwd=ROOT, env=env, capture_output=True,
                             text=True, timeout=1200)
        collected = json.loads(out.read_text()) if out.exists() else None
    assert collected and collected["status"] == 0 and not collected["failed"], run.stdout[-4000:] + run.stderr[-4000:]
    return [tuple(item) for item in collected["items"]]


def test_the_rows_are_the_units_the_suite_collects():
    """Each table has a row per unit the suite collects and none for a unit it no longer collects."""
    units = {unit_of(nodeid) for nodeid, _ in suite_items()}
    for table in (read(FILE_TIMES)["seconds"], read(FILE_MEMORY)["units"]):
        assert (sorted(units - table.keys()), sorted(table.keys() - units)) == ([], [])


def test_the_readers_are_the_units_requesting_the_corpus():
    """`READERS`, held back by the scheduler, are exactly the units with an item requesting the corpus."""
    assert {unit_of(nodeid) for nodeid, reads in suite_items() if reads} == READERS


SHORT_LIVED = """
import subprocess
import sys

from tests.conftest import TreePeak, tree_gib

TreePeak.INTERVAL = 3600     # no sample falls in the child's life
peak = TreePeak()
assert peak.reset, "VmHWM did not reset (/proc/self/clear_refs)"
subprocess.run([sys.executable, "-c", "held = b'x' * 2**30"], check=True)
print(peak.stop() - tree_gib())
"""


@pytest.mark.skipif(sys.platform != "linux", reason="TreePeak reads Linux's VmHWM")
def test_a_units_peak_counts_a_child_that_lived_between_two_samples():
    run = subprocess.run([sys.executable, "-c", SHORT_LIVED], cwd=ROOT, capture_output=True, text=True, check=True,
                         timeout=120)
    assert 1.0 <= float(run.stdout) < 1.1, run.stdout


EARLIER = """
import subprocess
import sys

from tests.conftest import TreePeak, tree_gib

TreePeak.INTERVAL = 3600
if sys.argv[1] == "reaped":
    subprocess.run([sys.executable, "-c", "held = b'x' * 2**30"], check=True)
    peak = TreePeak()
else:
    held = bytearray(2**30)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    del held
    peak = TreePeak()
    child.wait()
assert peak.reset, "VmHWM did not reset (/proc/self/clear_refs)"
print(peak.stop() - tree_gib())
"""


@pytest.mark.skipif(sys.platform != "linux", reason="TreePeak reads Linux's VmHWM")
@pytest.mark.parametrize("earlier", ["reaped", "alive"])
def test_a_units_peak_leaves_out_an_earlier_units_children(earlier):
    """A 1 GiB child reaped before the unit, or a child started before it that copied a 1 GiB peak of this process
    (now freed) and ends in it, adds nothing to the unit's peak (`RUSAGE_CHILDREN` keeps both peaks)."""
    run = subprocess.run([sys.executable, "-c", EARLIER, earlier], cwd=ROOT, capture_output=True, text=True,
                         check=True, timeout=120)
    assert float(run.stdout) < 0.1, run.stdout


FORKS = """
import mmap
import os
import sys

from tests.conftest import TreePeak, reset_peak, status_gib, tree_gib

assert reset_peak(), "VmHWM did not reset (/proc/self/clear_refs)"
TreePeak.INTERVAL = 3600     # one sample, taken below while the forks wait
held = bytearray(2**29)     # this process's pages, which the forks share until one writes its own
written = int(sys.argv[1]) * 2**20
before = written // 2 if sys.argv[2] == "half" else written     # what each fork writes before the sample
# "half": fork 0 also writes this process's resident file pages and 64 MiB after the sample, so its peak RSS (its copy
# of this process's own pages, and its writes) passes this process's VmHWM (own and file pages), above which alone a
# reaped peak counts (a spawned child's RSS at its exec is this VmHWM); printed less this
above = int(status_gib("self")["RssFile"] * 2**30) + 2**26 if sys.argv[2] == "half" else 0
(go, start), (ready, wrote), (resume, restart) = os.pipe(), os.pipe(), os.pipe()
pids = []
for fork in range(3):       # before `TreePeak` starts its thread
    pid = os.fork()
    if pid == 0:            # each pipe end held by its reader or its writer alone: a dead peer reads as EOF
        for end in (start, ready, restart):
            os.close(end)
        os.read(go, 1)
        end = written + (above if fork == 0 else 0)
        own = mmap.mmap(-1, max(end, mmap.PAGESIZE))     # untouched pages: a bytearray zeroes them all
        for page in range(0, before, 4096):
            own[page] = 1
        os.write(wrote, b"x")
        os.read(resume, 1)
        for page in range(before, end, 4096):
            own[page] = 1
        os._exit(0)
    pids.append(pid)
for end in (go, wrote, resume):
    os.close(end)
peak = TreePeak()
os.write(start, b"xxx")
assert len(b"".join(os.read(ready, 1) for fork in pids)) == len(pids), "a fork ended early"
peak._sample()
os.write(restart, b"xxx")
for pid in pids:
    os.waitpid(pid, 0)
print(peak.stop() - tree_gib() - above / 2**30)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="TreePeak reads Linux's VmHWM")
@pytest.mark.parametrize("written", [0, 256])
def test_a_units_peak_counts_each_fork_by_the_pages_it_holds_alone(written):
    """Three forks of a process holding 512 MiB share its pages: they add what each writes of its own (MiB), not 512 MiB
    each (their VmHWM, which counts the shared pages)."""
    run = subprocess.run([sys.executable, "-c", FORKS, str(written), "whole"], cwd=ROOT, capture_output=True,
                         text=True, check=True, timeout=120)
    assert 3 * written / 1024 <= float(run.stdout) < 3 * written / 1024 + 0.25, run.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="TreePeak reads Linux's VmHWM")
@pytest.mark.parametrize("written", [0, 256])
def test_a_units_peak_counts_a_fork_peaking_after_its_last_sample_above_that_sample(written):
    """The same forks writing their second half after the last sample: each adds its sampled half, the largest also
    its peak above that sample, not its copy of this process (512 MiB). The largest peaks past this process's VmHWM,
    file pages included (`FORKS`): one peaking below it is `TreePeak`'s stated under-count."""
    run = subprocess.run([sys.executable, "-c", FORKS, str(written), "half"], cwd=ROOT, capture_output=True,
                         text=True, check=True, timeout=120)
    assert 2 * written / 1024 <= float(run.stdout) < 2 * written / 1024 + 0.25, run.stdout


MAPPED = """
import mmap
import subprocess
import sys
import tempfile

from tests.conftest import TreePeak, tree_gib

READ = ("import mmap, sys, time; file = open(sys.argv[1], 'rb'); "
        "sum(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)[::4096]); time.sleep(1)")
with tempfile.NamedTemporaryFile() as file:
    file.write(b"x" * 2**30)
    file.flush()
    peak = TreePeak()
    assert peak.reset, "VmHWM did not reset (/proc/self/clear_refs)"
    data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    sum(data[::4096])
    subprocess.run([sys.executable, "-c", READ, file.name], check=True)
    print(peak.stop() - tree_gib())
"""


@pytest.mark.skipif(sys.platform != "linux", reason="TreePeak reads Linux's VmHWM")
def test_a_units_peak_leaves_out_the_file_pages_its_tree_reads():
    """This process and a child (living across samples) each map and read a 1 GiB file: page cache that readers share
    and the kernel reclaims (the `.olean` files a Lean process maps, a disk cache entry), not memory the unit adds."""
    run = subprocess.run([sys.executable, "-c", MAPPED], cwd=ROOT, capture_output=True, text=True, check=True,
                         timeout=120)
    assert float(run.stdout) < 0.25, run.stdout


def _tables(units, fresh=1.0):
    """The tables of ``units`` ({unit: (seconds, items, increase, retained)})."""
    return ({"seconds": {unit: [seconds, items] for unit, (seconds, items, _, _) in units.items()}},
            {"fresh": fresh, "units": {unit: [increase, held] for unit, (_, _, increase, held) in units.items()}})


def test_no_unit_fitting_beside_two_fresh_workers_shuts_one_down():
    """At 6 GiB no unit fits beside two fresh workers: one is shut down, and the other runs every unit."""
    units = {"test_a.py": (2.0, 2, 5.0, 0.5), "test_b.py": (8.0, 1, 5.0, 0.0), "test_c.py": (1.0, 1, 5.0, 0.0)}
    _, decisions = projected_run(*_tables(units), 2, 6.0)
    assert by_worker(decisions) == [["test_a.py", "test_b.py", "test_c.py"]]


def test_a_worker_refused_beside_a_draining_one_waits_for_its_removal():
    """Both workers are refused, holding test_a.py and test_b.py's last item: test_a.py's is recycled. test_b.py's,
    refused again while the other drains (counting against the budget until removed), waits for the removal, which
    frees the memory, and takes test_c.py, instead of being recycled too."""
    units = {"test_a.py": (2.0, 1, 3.0, 2.0), "test_b.py": (2.0, 2, 2.0, 2.0), "test_c.py": (2.0, 2, 3.0, 0.5)}
    _, decisions = projected_run(*_tables(units), 2, 8.0, restart=3.0)
    assert by_worker(decisions) == [["test_a.py"], ["test_b.py", "test_c.py"]]


def test_a_starting_replacement_counts_against_the_budget():
    """test_a.py's worker, refused while it holds test_a.py, is recycled 1 s on; its replacement starts 1 s after it
    ends. test_c.py's worker, asking meanwhile, would fit test_d.py beside no other worker but not beside the starting
    one: it is refused, and the replacement takes test_d.py."""
    units = {"test_a.py": (2.0, 1, 2.0, 2.0), "test_b.py": (1.0, 1, 0.0, 0.5), "test_c.py": (4.0, 1, 0.0, 2.0),
             "test_d.py": (2.0, 1, 2.0, 2.0)}
    _, decisions = projected_run(*_tables(units), 2, 6.0, restart=1.0)
    assert by_worker(decisions) == [["test_a.py"], ["test_c.py", "test_b.py"], ["test_d.py"]]


def test_workers_refused_beside_a_starting_replacement_wait_their_own_restart():
    """At 4.5 s the workers holding test_a.py and test_c.py are both refused while test_d.py's replacement starts. Its
    joining is an event to come, so neither is recycled before its own 3 s (test_c.py's at 5 s), and test_e.py's worker
    takes test_b.py once test_c.py's leaves."""
    units = {"test_a.py": (1.0, 2, 2.0, 0.5), "test_b.py": (1.0, 1, 3.0, 2.0), "test_c.py": (4.0, 2, 3.0, 2.0),
             "test_d.py": (1.0, 2, 0.0, 0.5), "test_e.py": (4.0, 1, 4.0, 2.0)}
    _, decisions = projected_run(*_tables(units), 3, 10.0, restart=3.0)
    assert by_worker(decisions) == [["test_c.py"], ["test_d.py"], ["test_e.py", "test_a.py", "test_b.py"]]


def test_the_last_worker_is_never_shut_down_for_its_leftover():
    """test_e.py leaves 3 GiB on a lone worker, beside which test_c.py (8.5 GiB) does not fit at the 10 GiB budget; it
    fits beside no other worker, so it runs there rather than after a restart."""
    times = {"seconds": {"test_e.py": [4.0, 1], "test_c.py": [2.0, 1]}}
    memory = {"fresh": 1.0, "units": {"test_e.py": [2.3, 3.0], "test_c.py": [8.5, 0.1]}}
    assert by_worker(projected_run(times, memory, 1, 10.0)[1]) == [["test_e.py", "test_c.py"]]


def by_worker(decisions):
    sequences = {}
    for _, worker, unit in decisions:
        if unit is not None:
            sequences.setdefault(worker, []).append(unit)
    return sorted(sequences.values())


def _real_run(tmp_path, times, memory, *options, units=SYNTHETIC, restart=NEVER, **env):
    """A synthetic suite under xdist on two workers at the 12.25 GiB budget: each worker's units in order. No more
    worker processes live than workers at any unit's start: a replacement starts once its predecessor's process has
    exited."""
    for name, table in (("times.json", times), ("memory.json", memory)):
        (tmp_path / name).write_text(json.dumps(table))
    suite = tmp_path / "suite"
    suite.mkdir(exist_ok=True)
    (suite / "pytest.ini").write_text("[pytest]\n")
    (suite / "conftest.py").write_text(SYNTHETIC_CONFTEST)
    for unit, (seconds, tests, _, held) in units.items():
        body = SYNTHETIC_TEST.replace("{tests}", str(tests)).replace("{seconds}", str(seconds / tests))
        (suite / unit).write_text(body.replace("{held}", str(held)))
    log = tmp_path / "decisions.log"
    log.unlink(missing_ok=True)
    (tmp_path / "verdicts.jsonl").unlink(missing_ok=True)
    env = os.environ | env | {"PYTHONPATH": str(ROOT), "SCHEDULE_TIMES": str(tmp_path / "times.json"),
                              "SCHEDULE_MEMORY": str(tmp_path / "memory.json"), "SCHEDULE_LOG": str(log),
                              "SCHEDULE_RESTART": str(restart)}
    run = subprocess.run([sys.executable, "-m", "pytest", "-n", "2", "--dist", "loadfile", "--memory-budget", "12.25",
                          "-p", "no:cacheprovider", "-q", *options, str(suite)], cwd=suite, env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    real, alive = {}, []
    for line in log.read_text().splitlines():
        worker, unit, _, live = line.split()
        real.setdefault(worker, []).append(unit)
        alive.append(int(live))
    assert max(alive) <= 2, alive
    return sorted(real.values())


def test_the_replay_makes_the_decisions_of_a_real_run(tmp_path):
    """The real run, its children counted, decides as the replay; it records the child as its unit's increase and
    leftover. Ignoring children (the planted fault) it decides otherwise."""
    times = {"seconds": {unit: [seconds, tests] for unit, (seconds, tests, _, _) in SYNTHETIC.items()}}
    memory = {"fresh": 0.5, "units": {unit: [increase, held] for unit, (_, _, increase, held) in SYNTHETIC.items()}}
    _, replayed = projected_run(times, memory, 2, 12.25, restart=NEVER)
    assert _real_run(tmp_path, times, memory, f"--verdicts={tmp_path / 'verdicts.jsonl'}", "--record-times",
                      "--record-only", "memory") == by_worker(replayed)
    recorded = read(tmp_path / "memory.json")["units"]
    assert recorded["test_e.py"][0] >= HELD - 0.1 and recorded["test_e.py"][1] >= HELD - 0.1
    assert all(increase < 0.5 and retained < 0.5 for unit, (increase, retained) in recorded.items()
               if unit != "test_e.py")
    assert _real_run(tmp_path, times, memory, PLANT_CHILDLESS="1") != by_worker(replayed)
    childless = {**memory, "units": {**memory["units"], "test_e.py": [2.3, 0.0]}}
    two_items = {**times, "seconds": {unit: [seconds, 2] for unit, (seconds, _) in times["seconds"].items()}}
    for other in (projected_run(times, memory, 2, float("inf"), restart=NEVER),
                  projected_run(times, childless, 2, 12.25, restart=NEVER),
                  projected_run(two_items, memory, 2, 12.25, restart=NEVER)):
        assert by_worker(other[1]) != by_worker(replayed)


def test_a_refused_worker_holding_an_item_is_replaced_in_a_real_run(tmp_path):
    """test_h.py is one item, which xdist runs once another arrives; test_x.py and test_y.py fit beside test_l.py on
    neither worker. Woken `RESTART` s on (no test ends then), the worker holding test_h.py is recycled: shut down, it
    runs test_h.py then (not once test_l.py ends, as when it waited), and its replacement, joining 1 to 10 s later
    alike, takes test_y.py once test_l.py ends. The real run decides as the replay."""
    units = {"test_l.py": (15.0, 5, 6.5, 0.1), "test_h.py": (1.2, 1, 4.0, 0.1), "test_x.py": (2.4, 2, 5.2, 0.1),
             "test_y.py": (1.2, 1, 5.3, 0.1)}
    times, memory = _tables(units, fresh=0.5)
    runs = [projected_run(times, memory, 2, 12.25, restart=RESTART, join=join)[1] for join in range(1, 11)]
    assert all({unit: time for time, _, unit in decisions if unit}["test_h.py"] == RESTART for decisions in runs)
    assert {repr(by_worker(decisions)) for decisions in runs} == {repr([["test_h.py"], ["test_l.py", "test_x.py"],
                                                                         ["test_y.py"]])}
    assert _real_run(tmp_path, times, memory, units=units, restart=RESTART) == by_worker(runs[0])


def test_both_workers_recycled_at_once_leave_the_run_a_replacement(tmp_path):
    """Both workers are refused holding one item each (test_c.py fits beside neither): test_a.py's is recycled at once
    (nothing else would come), test_b.py's `RESTART` s on. test_b.py's ends while test_a.py's process may still be
    exiting, with no other worker active: its exit is awaited and a replacement started before xdist would end the
    run for want of an active worker; a replacement takes test_c.py, in the real run as in the replay."""
    units = {"test_a.py": (1.5, 1, 5.0, 0.5), "test_b.py": (0.6, 1, 5.0, 0.5), "test_c.py": (0.3, 1, 6.1, 0.1)}
    times, memory = _tables(units, fresh=0.5)
    replayed = by_worker(projected_run(times, memory, 2, 12.25, restart=RESTART)[1])
    assert replayed == [["test_a.py"], ["test_b.py"], ["test_c.py"]]
    assert _real_run(tmp_path, times, memory, units=units, restart=RESTART) == replayed


def test_the_xdist_session_has_what_a_recycle_uses():
    """`Budgeted` uses xdist's private `DSession`: `_clone_node` for a replacement, its event `queue` and the dispatch
    of an event ``name`` to ``worker_<name>`` for a wakeup, `shuttingdown` and `shouldstop` to stop replacing; a
    worker's `ensure_teardown` to let its process exit; a worker's `workeroutput` set before its `pytest_configure`
    (`schedule.report_pid`)."""
    from xdist import remote
    from xdist.dsession import DSession
    from xdist.workermanage import WorkerController
    assert callable(DSession._clone_node) and callable(WorkerController.ensure_teardown)
    assert "self.queue" in inspect.getsource(DSession.__init__)
    assert '"worker_" + callname' in inspect.getsource(DSession.loop_once)
    assert "self.shuttingdown" in inspect.getsource(DSession.__init__)
    assert "self.shouldstop" in inspect.getsource(DSession.pytest_runtestloop)
    source = inspect.getsource(remote)
    assert -1 < source.index("config.workeroutput = {}") < source.index("config.hook.pytest_cmdline_main(")


@pytest.mark.parametrize("workers, suite", [(WORKERS, []), (WORKERS - 1, []), (WORKERS, ["tests/test_unrun.py"])],
                         ids=["reference", "other_workers", "part_of_the_suite"])
def test_a_unit_whose_test_fails_as_expected_gets_rows_and_one_only_skipped_none(tmp_path, monkeypatch, workers,
                                                                                 suite):
    """`--record-times` from a verdicts file: an expected failure ran, so it is its unit's cost; a skip is not. The
    measured wall time comes only from the whole suite on the reference box's workers; another run adds the rows of
    units without one (here every unit)."""
    monkeypatch.setattr(schedule, "REFERENCE_CORES", cores())
    monkeypatch.setattr(schedule, "suite_files", lambda: ["tests/test_xfailing.py", "tests/test_skipping.py", *suite])
    for name, table in (("FILE_TIMES", {"seconds": {}, "wall": None}), ("FILE_MEMORY", {"fresh": 0.5, "units": {}})):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(table))
        monkeypatch.setattr(schedule, name, path)
    options = {"record_times": True, "record_only": None}
    writer = SimpleNamespace(line=lambda *args, **kwargs: None)
    config = SimpleNamespace(option=SimpleNamespace(numprocesses=workers), args=["tests"], rootpath=tmp_path,
                             getoption=options.get, get_terminal_writer=lambda: writer)
    recorder = verdicts.Verdicts(config, tmp_path / "verdicts.jsonl")
    nodes = ("tests/test_xfailing.py::test_a", "tests/test_skipping.py::test_a")
    recorder.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=nodeid) for nodeid in nodes]))
    readings = [(schedule.START_GIB, 1.0), (schedule.END_GIB, 1.25), (schedule.PEAK_GIB, 1.5)]
    for nodeid, setup in zip(nodes, ("passed", "skipped")):
        reports = [TestReport(nodeid, ("f", 0, "t"), {}, setup, None, "setup", duration=0.5)]
        if setup == "passed":
            reports.append(TestReport(nodeid, ("f", 0, "t"), {}, "skipped", ("f", 0, "xfail"), "call", duration=0.5,
                                      wasxfail=""))
        reports.append(TestReport(nodeid, ("f", 0, "t"), {}, "passed", None, "teardown", duration=0.5,
                                  user_properties=readings))
        for report in reports:
            recorder.pytest_runtest_logreport(report)
    recorder.pytest_sessionfinish(SimpleNamespace(config=config))
    reference = workers == WORKERS and not suite
    times = read(schedule.FILE_TIMES)
    assert times["seconds"] == {"tests/test_xfailing.py": [1.5, 1]}
    assert (times["wall"] is not None) == reference
    assert read(schedule.FILE_MEMORY)["units"] == {"tests/test_xfailing.py": [0.5, 0.25]}


def test_a_unit_building_an_entry_others_read_is_handed_out_before_longer_units():
    """`FIRST`: a corpus shard's unit starts before a longer unit, which would otherwise start first."""
    shard = f"{next(iter(FIRST))}::test_shard"
    times = {"seconds": {shard: [1.0, 1], "tests/test_long.py": [5.0, 1], "tests/test_longer.py": [6.0, 1]}}
    memory = {"fresh": 0.5, "units": {unit: [0.1, 0.0] for unit in times["seconds"]}}
    _, decisions = projected_run(times, memory, 1, 10.0)
    assert [unit for _, _, unit in decisions if unit] == [shard, "tests/test_longer.py", "tests/test_long.py"]


def _replay(units, workers, budget, monkeypatch, readers=()):
    """Each unit's start in the replay of ``units`` (key: (seconds, increase, retained); an int key a `FIRST` shard)."""
    name = {key: f"{next(iter(FIRST))}::test_shard[{key}]" if isinstance(key, int) else f"tests/test_{key}.py"
            for key in units}
    monkeypatch.setattr(schedule, "READERS", frozenset(name[key] for key in readers))
    times = {"seconds": {name[key]: [seconds, 1] for key, (seconds, *_) in units.items()}}
    memory = {"fresh": 0.5, "units": {name[key]: list(row) for key, (_, *row) in units.items()}}
    _, decisions = projected_run(times, memory, workers, budget)
    starts = {unit: time for time, _, unit in decisions if unit}
    return {key: starts[name[key]] for key in units}


def test_a_reader_waits_until_every_unit_building_an_entry_it_reads_has_started(monkeypatch):
    """`READERS`: a reader starts only once every shard has (here one waits alone on its worker, whose last item
    waits for another), so it never builds one outside its own row."""
    units = {0: (1.0, 0.5, 0.0), 1: (4.0, 0.5, 0.0), "u0": (2.0, 1.0, 0.0), "u1": (8.0, 1.0, 0.0),
             "u2": (3.0, 2.0, 0.0), "u3": (1.0, 2.0, 0.0)}
    starts = _replay(units, 4, 4.0, monkeypatch, readers=["u1"])
    assert starts["u1"] >= max(starts[0], starts[1])


def test_a_reader_goes_to_the_worker_holding_every_unstarted_shard(monkeypatch):
    """There it runs after them, so the last worker takes it rather than being shut down with the reader queued (its
    increase is held while it waits there: the price of never stranding a reader)."""
    starts = _replay({0: (1.0, 0.5, 0.0), "reader": (1.0, 0.1, 0.0)}, 1, 4.0, monkeypatch, readers=["reader"])
    assert starts["reader"] >= starts[0]


def test_a_reader_held_back_by_a_shard_queued_on_another_worker_runs_after_it(monkeypatch):
    """The reader may not go to test_big.py's worker while shard 1 waits, unstarted, behind shard 0 on the other; once
    shard 0 ends, shard 1's worker takes the reader and runs it after shard 1."""
    units = {0: (4.0, 2.0, -0.2), 1: (3.0, 2.0, 0.0), "reader": (1.0, 0.1, 0.0), "big": (0.5, 0.2, 0.0)}
    starts = _replay(units, 2, 3.5, monkeypatch, readers=["reader"])
    assert starts[1] == 4.0 and starts["reader"] >= starts[1]
