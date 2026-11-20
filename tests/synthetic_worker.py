"""Lightweight process targets for timed calls and reference sweeps."""
import ctypes
import os
from pathlib import Path

from experiments.timed import Overtime, timed_call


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
    if mode == "memory":
        raise MemoryError("synthetic")
    if mode == "interrupt":
        raise KeyboardInterrupt
    if mode == "sysexit":
        raise SystemExit(0)
    if mode == "unpicklable_result":
        return lambda: None
    return {"status": "ran", "value": mode}


def _nested_timed_worker(args):
    mode, seconds, marker = args
    try:
        return timed_call(_synthetic_worker, (mode, marker), seconds)
    except Overtime:
        return {"status": "timed_out"}


def _row(quantity, name, kind, verdict, op_kind="act"):
    return {"quantity": quantity, "name": name, "step": 0, "op_kind": op_kind, "engine": "0", "tp": "-1/2",
            "kind": kind, "verdict": verdict}


def _synthetic_task(task):
    source, name, optimizer, settings, seconds, identity, limit_regime = task
    marker = Path(settings["attempt_dir"]) / "attempted"
    mode = "retry" if marker.exists() else "hang"
    result = _nested_timed_worker((mode, settings["hang_seconds"], Path(settings["attempt_dir"]) / "started"))
    marker.touch()
    return {"source": source, "graph": name, "optimizer": optimizer.name, "settings": settings,
            "run_id": identity, **result,
            "rows": [_row("forward", "h", "real", "TP smaller")] if result["status"] == "ran" else []}
