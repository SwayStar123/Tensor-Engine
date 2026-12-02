"""`validate._own_rows` and `_own_at`: the own rows read ahead in forked workers come back with their logs, which replay
at each row's place as a serial reading's would; a worker the kernel kills for memory (SIGKILL, an out-of-memory kill
counted) loses only the row it held (read at its place, with a warning), even one sent and unread; any other end, an
unattributed SIGKILL or a message that does not unpickle included, fails its row; the first failing row in order raises
its own error, with its row, and stops the workers holding later rows; workers forked after threaded torch work, while
another thread holds the empty-cone lock, run."""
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

from tensor_engine import validate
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
def reading(serial: list, workers: int = 2) -> Iterator[Path]:
    """``workers`` forked workers and an ``_own_row`` logging one claim per row; read in a worker, a row named for it
    is killed (SIGKILL; "for memory": an out-of-memory kill counted first, once this process has received a result:
    `_marking_reads`), killed just after its result, segfaults, exits, raises (after ``late`` seconds, or once a message
    failed to unpickle here), sleeps, or returns what does not pickle or not unpickle; read here, it joins ``serial``.
    Yields the directory of the marks: `validate._oom_kills` counts its "oom" ones."""
    parent = os.getpid()

    def row(name, *args):
        if os.getpid() != parent:
            if name == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "killed after the memory kill":     # once that worker is reaped: its kill read first
                _until(lambda: any(marks.glob("oom *")), "no out-of-memory kill")
                reaped = f"/proc/{next(marks.glob('oom *')).name.split()[1]}"
                _until(lambda: not os.path.exists(reaped), "the worker killed for memory is not reaped")
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "killed for memory":
                _await(marks / "received")
                (marks / f"oom {os.getpid()}").touch()      # the kernel counts its kill before the SIGKILL
                os.kill(os.getpid(), signal.SIGKILL)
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
          mock.patch.object(validate, "_oom_kills", lambda: len(list(marks.glob("oom *")))),
          mock.patch.object(os, "sched_getaffinity", lambda pid: set(range(workers)), create=True)):
        marks = Path(directory)
        yield marks


def _marking_reads(monkeypatch, marks: Path) -> None:
    """This process marks each worker message it unpickles ("received") or fails to ("undecoded")."""
    loads = validate.ForkingPickler.loads

    def marking(message):
        try:
            value = loads(message)
        except Exception:
            (marks / "undecoded").touch()
            raise
        (marks / "received").touch()
        return value
    monkeypatch.setattr(validate, "ForkingPickler", SimpleNamespace(loads=marking))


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


def test_a_worker_killed_for_memory_loses_only_its_row_and_logs_replay_in_row_order(monkeypatch):
    """Two workers: once this process has received "a"'s result, the one holding "killed for memory" is killed with an
    out-of-memory kill counted; the other reads every other row; only that row is read here, and the rows' claim logs,
    replayed or read, come in row order."""
    serial, names = [], ["a", "killed for memory", "b", "c"]
    with reading(serial) as marks:
        _marking_reads(monkeypatch, marks)
        with pytest.warns(RuntimeWarning, match=r"\['killed for memory'\]") if FORKS else nullcontext():
            ahead = validate._own_rows(names)
        with claims_used() as log:
            read = [validate._own_at(name, ahead) for name in names]
    assert sorted(ahead) == (["a", "b", "c"] if FORKS else [])
    assert all(logs.claims for _, logs in ahead.values())
    assert read == ["A", "KILLED FOR MEMORY", "B", "C"]
    assert serial == (["killed for memory"] if FORKS else names)
    assert [claim.name for claim in log] == [f"claim of {name}" for name in names]


@forking
def test_a_worker_killed_for_memory_before_reading_the_row_it_was_sent_loses_only_that_row(monkeypatch):
    """The first worker to start is killed for memory before its first read: the row sent to it (unread, or refused by
    its closed pipe) is left to be read here; every other row comes from the other worker."""
    worker = validate._own_worker

    def first_dies(rows, args):
        try:
            os.close(os.open(marks / "first", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return worker(rows, args)
        (marks / "oom first").touch()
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
    (["a", "killed"], RuntimeError, "own row killed: its worker was killed (SIGKILL) with no out-of-memory kill"),
    (["a", "segfaults"], RuntimeError, f"own row segfaults: its worker ended with exit code {-signal.SIGSEGV}"),
    (["a", "unpicklable"], pickle.PicklingError, "unpicklable"),
    (["a", "unrebuilt"], RuntimeError, "own row unrebuilt: its worker's message does not unpickle here")])
def test_a_row_failing_in_its_worker_raises_with_its_row(names, raised, match):
    with reading([]), pytest.raises((raised, AttributeError) if raised is pickle.PicklingError else raised) as error:
        validate._own_rows(names)
    assert match in str(error.value) + "".join(getattr(error.value, "__notes__", ()))


@forking
def test_one_counted_out_of_memory_kill_excuses_only_one_killed_worker(monkeypatch):
    """One worker is killed for memory (one kill counted), then, once it is reaped, another is killed otherwise: the
    count is read for the first only, so the second fails its row."""
    with reading([], workers=3) as marks:
        _marking_reads(monkeypatch, marks)
        with pytest.raises(RuntimeError, match="own row killed after the memory kill: its worker was killed "
                                               r"\(SIGKILL\) with no out-of-memory kill counted"):
            validate._own_rows(["a", "killed for memory", "killed after the memory kill"])


@forking
def test_a_kill_where_the_kernel_counts_none_fails_its_row():
    with reading([]), mock.patch.object(validate, "_oom_kills", lambda: None), pytest.raises(
            RuntimeError, match=r"own row killed: its worker was killed \(SIGKILL\), and no out-of-memory kill count"):
        validate._own_rows(["a", "killed"])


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
        loads=lambda message: time.sleep(1) or loads(message)))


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


@pytest.mark.skipif(not os.path.exists("/proc/vmstat"), reason="no /proc/vmstat")
def test_the_out_of_memory_kills_are_read_from_the_kernels_count():
    with open("/proc/vmstat") as vmstat:
        counted = any(line.startswith("oom_kill ") for line in vmstat)
    assert isinstance(validate._oom_kills(), int) if counted else validate._oom_kills() is None


def test_workers_forked_after_threaded_torch_while_a_thread_holds_the_empty_cone_lock_run():
    """A process whose torch pool ran 4 threads forks the workers while another thread holds the empty-cone lock (until
    the first fork has begun); each worker runs an op large enough to go parallel and takes that lock
    (`exponents._positive_ray`): they finish within the timeout and the process's threads are restored. (A worker would
    hang on the inherited torch pool without one thread set on either side of the fork, or on a lock its parent's other
    thread held at the fork: `fork_locks.fork_held` takes it before.)"""
    script = textwrap.dedent("""
        import os
        import threading
        import time
        import torch
        from tensor_engine import exponents, validate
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
    assert out.strip() == (f"[('a', (1, {ray})), ('b', (1, {ray})), ('c', (1, {ray}))] 4" if FORKS else "[] 4")
