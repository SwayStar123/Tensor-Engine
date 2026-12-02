"""`validate._own_rows` and `_own_at`: the own rows read ahead in forked workers come back with their logs, which replay
at each row's place as a serial reading's would; a worker the kernel kills loses only the row it held (read at its
place, with a warning); a row raising in its worker, or a result not pickling, raises here with the row's name; workers
forked after threaded torch work run torch without hanging."""
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tensor_engine import validate
from tensor_engine.claims.core import claims_used, log_claim_reads

FORKS = "fork" in multiprocessing.get_all_start_methods()


def _rows(monkeypatch, serial: list) -> None:
    """``_own_row`` logging one claim per row; read in a worker, the row "killed" is killed (as the kernel's
    out-of-memory victim), "raises" raises and "unpicklable" returns what does not pickle; read here, it joins
    ``serial``."""
    parent = os.getpid()

    def row(name, *args):
        if os.getpid() != parent:
            if name == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            if name == "raises":
                raise ValueError("planted")
            if name == "unpicklable":
                return lambda: None
        else:
            serial.append(name)
        log_claim_reads([SimpleNamespace(name=f"claim of {name}")], None)
        return name.upper()
    monkeypatch.setattr(validate, "_own_row", row)
    monkeypatch.setattr(validate, "_forks_fitting", lambda: 2)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)


def test_a_killed_worker_loses_only_its_row_and_logs_replay_in_row_order(monkeypatch):
    """Two workers: one is killed holding "killed", the other reads every other row; only "killed" is read here, and
    the rows' claim logs, replayed or read, come in row order."""
    serial, names = [], ["a", "killed", "b", "c"]
    _rows(monkeypatch, serial)
    with pytest.warns(RuntimeWarning, match=r"\{'killed': 9\}") if FORKS else nullcontext():
        ahead = validate._own_rows(names)
    assert sorted(ahead) == (["a", "b", "c"] if FORKS else [])
    assert all(logs.claims for _, logs in ahead.values())
    with claims_used() as log:
        read = [validate._own_at(name, ahead) for name in names]
    assert read == ["A", "KILLED", "B", "C"]
    assert serial == (["killed"] if FORKS else names)
    assert [claim.name for claim in log] == [f"claim of {name}" for name in names]


@pytest.mark.skipif(not FORKS, reason="without fork every row is read in this process")
@pytest.mark.parametrize("name, cause", [("raises", ValueError), ("unpicklable", AttributeError)])
def test_a_row_failing_in_its_worker_raises_with_its_name(monkeypatch, name, cause):
    _rows(monkeypatch, [])
    with pytest.raises(RuntimeError, match=f"own row {name}: its worker raised") as raised:
        validate._own_rows(["a", name, "b"])
    assert isinstance(raised.value.__cause__, cause)


def test_workers_forked_after_threaded_torch_run_torch(tmp_path):
    """A process whose torch pool ran 4 threads forks the workers, each running an op large enough to go parallel: they
    finish (within the timeout: an inherited pool would hang), and the process's threads are restored."""
    script = textwrap.dedent("""
        import os
        import torch
        from tensor_engine import validate
        torch.set_num_threads(4)
        x = torch.randn(4_000_000)
        x.exp().sum()       # the intra-op pool runs its threads
        os.sched_getaffinity = lambda pid: {0, 1}
        validate._forks_fitting = lambda: 2
        validate._own_row = lambda name, *args: round(float(x.exp().sum()) / float(x.exp().sum()))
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
    assert out.strip() == ("[('a', 1), ('b', 1), ('c', 1)] 4" if FORKS else "[] 4")
