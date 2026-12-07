"""`validate._own_rows` and `_own_at`: the own rows read ahead in forked workers come back with their logs, which replay
at each row's place as a serial reading's would; a worker killed by SIGKILL (cause not attributed) loses only the row it
held (read at its place, with a warning), even one sent and unread; any other end, a message that does not unpickle or a
worker past the row budget included, fails its row; the first failing row in order raises its own error, with its row,
and stops the workers holding later rows; the fork lock and the engine's locks are waited for within the budget only;
workers forked after threaded torch work, while another thread holds the empty-cone lock, run."""
import faulthandler
import multiprocessing
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tensor_engine import exponents, fork_locks, validate
from tensor_engine.claims.core import claims_used, log_claim_reads

FORKS = "fork" in multiprocessing.get_all_start_methods()
forking = pytest.mark.skipif(not FORKS, reason="without fork every row is read in this process")


class Unrebuilt(Exception):
    """Pickles, but does not unpickle (its constructor takes two arguments)."""

    def __init__(self, a, b):
        super().__init__(a)


def _until(ready, what: str) -> None:
    """Wait (a minute at most) until ``ready()``."""
    for _ in range(6000):
        if ready():
            return
        time.sleep(0.01)
    raise TimeoutError(what)


def _await(mark: Path) -> None:
    _until(mark.exists, f"no {mark.name}")


@contextmanager
def watchdog(seconds: float) -> Iterator[None]:
    """The block outlasting ``seconds`` ends this process with its tracebacks dumped: a hang fails, never waits."""
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@contextmanager
def held(lock) -> Iterator[None]:
    """Another thread holds ``lock`` throughout."""
    taken, done = threading.Event(), threading.Event()

    def hold():
        with lock:
            taken.set()
            done.wait()
    thread = threading.Thread(target=hold)
    thread.start()
    if not taken.wait(60):
        raise TimeoutError("the lock was not taken")
    try:
        yield
    finally:
        done.set()
        thread.join()


@contextmanager
def reading(serial: list, workers: int = 2) -> Iterator[Path]:
    """``workers`` forked workers and an ``_own_row`` logging one claim per row; read in a worker, a row named for it is
    killed by SIGKILL (at once, or once this process has received a result: `_marking_reads`), killed just after its
    result, or beside a bystander process (killed at once with it), segfaults, exits, raises (after ``late`` seconds, or
    once a message failed to unpickle here), sleeps, waits for good on a lock ("stuck"), or returns what does not pickle
    or not unpickle; read here, it joins ``serial``. Yields the directory of the marks."""
    parent = os.getpid()

    def row(name, *args):
        if os.getpid() != parent:
            if name == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "killed beside a bystander":
                os.kill(int((marks / "bystander").read_text()), signal.SIGKILL)
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "killed after a result":
                _await(marks / "received")
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "stuck":       # for ten minutes: an orphan (its parent gone) ends by itself
                lock = threading.Lock()
                lock.acquire()
                lock.acquire(timeout=600)
            if name == "dies after":        # once its result is sent
                threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGKILL)).start()
            if name == "segfaults":
                os.kill(os.getpid(), signal.SIGSEGV)
            if name == "exits":
                os._exit(3)
            if name == "raises once undecoded":
                _await(marks / "undecoded")
                raise ValueError(name)
            if name.startswith("raises"):
                time.sleep(float(name.partition("late")[2] or 0))
                raise ValueError(name)
            if name.startswith("sleeps"):
                time.sleep(60)
            if name == "unpicklable":
                return lambda: None
            if name == "unrebuilt":
                return Unrebuilt(1, 2)
        else:
            serial.append(name)
        log_claim_reads([SimpleNamespace(name=f"claim of {name}")], None)
        return name.upper()
    with (tempfile.TemporaryDirectory() as directory, mock.patch.object(validate, "_own_row", row),
          mock.patch.object(validate, "_forks_fitting", lambda: workers),
          mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(workers)), create=True)):
        marks = Path(directory)
        yield marks


def _marking_reads(monkeypatch, marks: Path) -> None:
    """This process marks each worker message it unpickles ("received") or fails to ("undecoded")."""
    loads, dumps = validate.ForkingPickler.loads, validate.ForkingPickler.dumps

    def marking(message):
        try:
            value = loads(message)
        except Exception:
            (marks / "undecoded").touch()
            raise
        (marks / "received").touch()
        return value
    monkeypatch.setattr(validate, "ForkingPickler", SimpleNamespace(loads=marking, dumps=dumps))


@contextmanager
def failing_fork(at: int) -> Iterator[list]:
    """The ``at``-th worker's fork fails (out of memory); yields the processes started or tried."""
    start, started = multiprocessing.context.ForkProcess.start, []

    def failing(process):
        started.append(process)
        if len(started) == at:
            raise OSError(12, "planted: cannot allocate memory")
        return start(process)
    with mock.patch.object(multiprocessing.context.ForkProcess, "start", failing):
        yield started


def test_a_worker_killed_by_sigkill_loses_only_its_row_and_logs_replay_in_row_order(monkeypatch):
    """Two workers: once this process has received "a"'s result, the one holding "killed after a result" is killed by
    SIGKILL; the other reads every other row; only that row is read here, with a warning not attributing the kill, and
    the rows' claim logs, replayed or read, come in row order."""
    serial, names = [], ["a", "killed after a result", "b", "c"]
    with reading(serial) as marks:
        _marking_reads(monkeypatch, marks)
        with (pytest.warns(RuntimeWarning, match=r"\['killed after a result'\] read here: worker killed by SIGKILL; "
                                                 r"cause not attributed \(memory pressure or an external kill\)")
              if FORKS else nullcontext()):
            ahead = validate._own_rows(names)
        with claims_used() as log:
            read = [validate._own_at(name, ahead) for name in names]
    assert sorted(ahead) == (["a", "b", "c"] if FORKS else [])
    assert all(logs.claims for _, logs in ahead.values())
    assert read == ["A", "KILLED AFTER A RESULT", "B", "C"]
    assert serial == (["killed after a result"] if FORKS else names)
    assert [claim.name for claim in log] == [f"claim of {name}" for name in names]


@forking
def test_a_row_its_worker_was_killed_on_comes_back_none_without_reread():
    """With ``reread`` off (`class_meetings`), the row whose worker SIGKILL ended is returned None, not read here; the
    others are read in their workers."""
    serial = []
    with reading(serial), pytest.warns(RuntimeWarning, match=r"\['killed'\] returned None: worker killed by SIGKILL"):
        ahead = validate._own_rows(["a", "killed", "b"], reread=False)
    assert ahead["killed"] is None and serial == []
    assert sorted(name for name, found in ahead.items() if found is not None) == ["a", "b"]


@forking
def test_a_worker_killed_before_reading_the_row_it_was_sent_loses_only_that_row(monkeypatch):
    """The first worker to start is killed by SIGKILL before its first read: the row sent to it (unread, or refused by
    its closed pipe) is left to be read here; every other row comes from the other worker."""
    worker = validate._own_worker

    def first_dies(rows, results, row, args):
        try:
            os.close(os.open(marks / "first", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return worker(rows, results, row, args)
        os.kill(os.getpid(), signal.SIGKILL)
    monkeypatch.setattr(validate, "_own_worker", first_dies)
    with reading([]) as marks, pytest.warns(RuntimeWarning, match="killed") as warned:
        ahead = validate._own_rows(["a", "b", "c", "d"])
    missing = sorted({"a", "b", "c", "d"} - set(ahead))
    killed = [str(w.message) for w in warned if w.category is RuntimeWarning]
    assert len(missing) == 1 and len(killed) == 1 and repr(missing) in killed[0]


@forking
@pytest.mark.parametrize("names, raised, match", [
    (["a", "raises", "b"], ValueError, "raises"),
    (["raises late 0.5", "raises"], ValueError, "raises late 0.5"),       # the first in row order, not in time
    (["a", "exits"], RuntimeError, "own row exits: its worker ended with exit code 3"),
    (["a", "segfaults"], RuntimeError, f"own row segfaults: its worker ended with exit code {-signal.SIGSEGV}"),
    (["a", "unpicklable"], pickle.PicklingError, "unpicklable"),
    (["a", "unrebuilt"], RuntimeError, "own row unrebuilt: its worker's message does not unpickle here")])
def test_a_row_failing_in_its_worker_raises_with_its_row(names, raised, match):
    with reading([]), pytest.raises((raised, AttributeError) if raised is pickle.PicklingError else raised) as error:
        validate._own_rows(names)
    assert match in str(error.value) + "".join(getattr(error.value, "__notes__", ()))


@forking
def test_a_sigkill_beside_an_unrelated_kill_is_read_unattributed():
    """The worker holding "killed beside a bystander" kills an unrelated process and then itself, both by SIGKILL: only
    the worker's row is read here, its warning naming no cause (the reread reads nothing host-wide, so a kill elsewhere
    at the same moment neither adds a row nor a cause)."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with reading([]) as marks, pytest.warns(RuntimeWarning, match=r"\['killed beside a bystander'\] read here: worker "
                                                                  "killed by SIGKILL; cause not attributed") as warned:
        (marks / "bystander").write_text(str(bystander.pid))
        ahead = validate._own_rows(["a", "killed beside a bystander", "b"])
    assert bystander.wait(60) == -signal.SIGKILL
    assert sorted(ahead) == ["a", "b"] and len([w for w in warned if w.category is RuntimeWarning]) == 1


@forking
def test_a_worker_past_the_row_budget_is_stopped_and_its_row_fails():
    """"stuck" waits for good on a lock: within its 2 s budget plus a little the run raises that row's timeout and no
    worker outlives it."""
    start = time.monotonic()
    with (watchdog(120), reading([]),
          pytest.raises(TimeoutError, match=r"own row stuck: unread after the row budget \(2 s\)")):
        validate._own_rows(["a", "stuck", "b"], budget=2)
    assert time.monotonic() - start < 30
    assert not multiprocessing.active_children()


@forking
@pytest.mark.parametrize("stall, match", [
    ("half writes", r"own row a: unread after the row budget \(2 s\)"),
    ("lingers", r"own row a: its worker closed its pipe but did not end within the row budget \(2 s\)")])
def test_a_worker_stalled_mid_message_or_after_closing_its_pipe_is_stopped_and_its_row_fails(monkeypatch, stall, match):
    """Each worker takes its row, then sends half a message and stalls, or closes its results and stays: within the 2 s
    budget plus a little the first row's error raises, by name, and no worker outlives it."""
    def stalled(rows, results, row, args):
        rows.recv()
        if stall == "half writes":
            os.write(results, validate._FRAME.pack(1000) + b"half")
        else:
            os.close(results)
        time.sleep(600)
    monkeypatch.setattr(validate, "_own_worker", stalled)
    start = time.monotonic()
    with watchdog(120), reading([]), pytest.raises(TimeoutError, match=match):
        validate._own_rows(["a", "b"], budget=2)
    assert time.monotonic() - start < 30
    assert not multiprocessing.active_children()


@forking
@pytest.mark.parametrize("lock, match", [
    (validate._FORKING, "another thread's forks held the fork lock past the row budget"),
    (exponents._EMPTY_CONES_LOCK, "the engine's locks were not free within the row budget")])
def test_a_lock_held_past_the_budget_at_the_forks_raises(lock, match):
    start = time.monotonic()
    with watchdog(120), reading([]), held(lock), pytest.raises(TimeoutError, match=match):
        validate._own_rows(["a", "b"], budget=0.5)
    assert time.monotonic() - start < 30
    assert not multiprocessing.active_children()


def test_another_threads_fork_takes_and_releases_none_of_the_holders_locks():
    """While this thread holds the locks for its forks, another thread's fork hooks (its own fork) take none, release
    none of this thread's taken ones and mark nothing missed; this thread's take them all, by its deadline."""
    with fork_locks.holding(time.monotonic() + 60) as holder:
        fork_locks._take()      # this thread's fork
        try:
            other = threading.Thread(target=lambda: (fork_locks._take(), fork_locks._release()))
            other.start()
            other.join()
            assert holder.taken == fork_locks._LOCKS and not holder.missed
            assert all(lock.locked() for lock in fork_locks._LOCKS)
        finally:
            fork_locks._release()
    assert not any(lock.locked() for lock in fork_locks._LOCKS)


@forking
def test_a_later_message_failing_to_unpickle_first_leaves_the_earlier_rows_error_to_raise(monkeypatch):
    """"unrebuilt"'s message fails to unpickle here before the earlier row raises (it waits for that): the earlier
    row's error raises, as a serial reading's would."""
    with reading([]) as marks:
        _marking_reads(monkeypatch, marks)
        with pytest.raises(ValueError, match="raises once undecoded"):
            validate._own_rows(["raises once undecoded", "unrebuilt"])
        assert (marks / "undecoded").exists()


@forking
def test_a_failure_stops_the_workers_holding_later_rows_at_once():
    """Four workers, the first row raising, the three later ones sleeping a minute: it raises within seconds and no
    worker outlives it."""
    start = time.monotonic()
    with reading([], workers=4), pytest.raises(ValueError, match="raises"):
        validate._own_rows(["raises late 0.5", "sleeps 1", "sleeps 2", "sleeps 3"])
    assert time.monotonic() - start < 15
    assert not multiprocessing.active_children()


def _slow_reads(monkeypatch) -> None:
    """This process takes a second to unpickle each worker message: the others' messages queue meanwhile."""
    loads = validate.ForkingPickler.loads
    monkeypatch.setattr(validate, "ForkingPickler", SimpleNamespace(
        loads=lambda message: time.sleep(1) or loads(message), dumps=validate.ForkingPickler.dumps))


@forking
def test_a_worker_stopped_by_a_failure_read_in_the_same_batch_is_not_read(monkeypatch):
    """While "a"'s result is unpickled, both later rows fail: the first in order raises; the other worker, stopped by
    it, has its queued error left unread."""
    _slow_reads(monkeypatch)
    with reading([], workers=3), pytest.raises(ValueError, match="raises late 0.3") as error:
        validate._own_rows(["a", "raises late 0.3", "raises too late 0.3"])
    assert error.value.__notes__ == ["own row raises late 0.3, read in a forked worker"]


@forking
def test_a_worker_killed_after_its_last_result_loses_nothing(monkeypatch):
    _slow_reads(monkeypatch)
    with reading([]), warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        ahead = validate._own_rows(["a", "dies after"])
    assert sorted(ahead) == ["a", "dies after"]
    assert not [w for w in warned if w.category is RuntimeWarning]


@forking
def test_a_fork_failing_partway_raises_its_error_and_leaves_no_worker():
    with reading([], workers=3), failing_fork(2) as started, pytest.raises(OSError, match="planted"):
        validate._own_rows(["a", "b", "c"])
    assert not multiprocessing.active_children() and started[0].exitcode is not None


@forking
def test_workers_forked_after_threaded_torch_while_a_thread_holds_the_empty_cone_lock_run():
    """A process whose torch pool ran 4 threads forks the workers while another thread holds the empty-cone lock (until
    the first fork has begun); each worker runs an op large enough to go parallel and takes that lock
    (`exponents._positive_ray`): they finish within the timeout and the process's threads are restored. (A worker would
    hang on the inherited torch pool without one thread set on either side of the fork, or on a lock its parent's other
    thread held at the fork: `fork_locks.holding` takes it before.)"""
    script = textwrap.dedent("""
        import os
        import threading
        import time
        import torch
        from tensor_engine import exponents, fork_locks, validate
        from tensor_engine.exponents import Mono
        torch.set_num_threads(4)
        x = torch.randn(4_000_000)
        x.exp().sum()       # the intra-op pool runs its threads
        held, forking = threading.Event(), threading.Event()
        os.register_at_fork(before=forking.set)     # runs before the lock's own hook (the later registered first)

        def hold():
            with exponents._EMPTY_CONES_LOCK:
                held.set()
                forking.wait()
                time.sleep(0.2)
        threading.Thread(target=hold).start()
        held.wait()
        os.sched_getaffinity = lambda pid: {0, 1}
        validate._forks_fitting = lambda: 2
        validate._own_row = lambda name, *args: (round(float(x.exp().sum()) / float(x.exp().sum())),
                                                 exponents._positive_ray((Mono.of(width=1),)))
        print(sorted((name, row) for name, (row, _) in validate._own_rows(["a", "b", "c"]).items()),
              torch.get_num_threads())
    """)
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as run:
        try:
            out, err = run.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(run.pid, signal.SIGKILL)      # the workers too
            raise
    assert run.returncode == 0, err
    ray = "{'width': Fraction(1, 1)}"
    assert out.strip() == f"[('a', (1, {ray})), ('b', (1, {ray})), ('c', (1, {ray}))] 4"
