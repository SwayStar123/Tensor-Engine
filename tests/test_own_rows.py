"""`validate._own_rows`: the own rows read ahead in forked workers come back with their logs, and a worker that dies
(as the kernel's out-of-memory victim would) loses only the rows it had not finished: they are read at their place."""
import os
import time

from tensor_engine import validate


def test_a_dead_worker_loses_only_its_rows(monkeypatch):
    def row(name, *args):
        if name == "dies":
            time.sleep(2)       # after the other rows are done
            os._exit(1)
        return name.upper()
    monkeypatch.setattr(validate, "_own_row", row)
    monkeypatch.setattr(validate, "_forks_fitting", lambda: 4)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    found = validate._own_rows(["a", "dies", "b", "c"])
    assert {name: value for name, (value, _) in found.items()} == {"a": "A", "b": "B", "c": "C"}
    assert all(logs.replayable() for _, logs in found.values())
