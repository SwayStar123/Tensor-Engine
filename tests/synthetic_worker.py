"""Tasks for `timed_call`'s tests, in a module that avoids torch and tensor_engine so a spawned worker starts quickly."""
import ctypes
import os
from pathlib import Path


class _Unpicklable(Exception):
    def __reduce__(self):
        raise TypeError("cannot cross the pipe")


def _synthetic_worker(mode, marker=None):
    if marker is not None:
        Path(marker).write_text(str(os.getpid()))
    if mode == "hang":
        ctypes.CDLL(None).sleep(120)  # one native call no signal handler interrupts: the parent must terminate it
    if mode == "refuse":
        raise ValueError("synthetic failure")
    if mode == "crash":
        raise RuntimeError("synthetic crash")
    if mode == "unpicklable":
        raise _Unpicklable("synthetic")
    if mode == "exit":
        os._exit(7)
    return {"status": "ran", "value": mode}
