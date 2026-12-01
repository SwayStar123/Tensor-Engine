"""`validate._own_rows`: the own rows read ahead in forked workers come back with their logs, and a worker that dies
(as the kernel's out-of-memory victim would) loses only the rows it had not finished: they are read at their place.
Without fork none is read ahead (every row is read at its place)."""
import multiprocessing
import os
import time

from tensor_engine import validate


def test_a_dead_worker_loses_only_its_rows(monkeypatch, tmp_path):
    def row(name, *args):
        if name == "dies":
            while len(list(tmp_path.iterdir())) < 3:      # the other rows are done
                time.sleep(0.05)
            time.sleep(1)       # their results sent back
            os._exit(1)
        (tmp_path / name).touch()
        return name.upper()
    monkeypatch.setattr(validate, "_own_row", row)
    monkeypatch.setattr(validate, "_forks_fitting", lambda: 4)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    found = validate._own_rows(["a", "dies", "b", "c"])
    forks = "fork" in multiprocessing.get_all_start_methods()
    assert {name: value for name, (value, _) in found.items()} == ({"a": "A", "b": "B", "c": "C"} if forks else {})
    assert all(logs.replayable() for _, logs in found.values())
