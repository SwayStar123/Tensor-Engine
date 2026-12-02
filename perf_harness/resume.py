"""Resumable release parts: each call of a wrapped function (own_bounded: one per own row) is keyed by its row name (or
its ordinal) and its result (or the error it raised) pickled to results/perf/resume/<run>/ and to R2
perf-ae65z5/<tag>/resume/<run>/, so a rerun after a VM restart replays the finished calls. A replayed call's row name
must match the stored one, else the run stops. (Measurement's output does not pickle: it is rerun.)"""
import os
import pickle
import sys
import threading
from pathlib import Path

sys.path.insert(0, ".")
from tools.lean_cache import Store      # noqa: E402

_LOCK = threading.Lock()


class Resume:
    def __init__(self, tag: str, run: str):
        self.local = Path("results/perf/resume") / run
        self.local.mkdir(parents=True, exist_ok=True)
        self.prefix = f"perf-ae65z5/{tag}/resume/{run}/"
        self.store = Store()
        for key, *_ in self.store.list(self.prefix):
            path = self.local / key[len(self.prefix):]
            if not path.exists():
                path.write_bytes(self.store.get(key).data)
        self.counts: dict[str, int] = {}
        print(f"RESUME {run}: {len(list(self.local.iterdir()))} stored calls", flush=True)

    def wrap(self, module, name: str, row, by_row: bool = False) -> None:
        """Replace ``module.name`` by its resumable version; ``row`` names a call (checked on replay), ``by_row``: calls
        keyed by it (each row read once), else by their order."""
        if not hasattr(module, name):
            return
        f = getattr(module, name)

        def resumable(*args, **kwargs):
            with _LOCK:
                ordinal = self.counts.get(name, 0)
                self.counts[name] = ordinal + 1
            label = row(args, kwargs)
            path = self.local / f"{name}-{label if by_row else ordinal}.pkl"
            if path.exists():
                stored_label, ok, value = pickle.loads(path.read_bytes())
                if stored_label != label:
                    raise RuntimeError(f"resume: call {path.name} was {stored_label!r}, now {label!r}")
                print(f"RESUME replay {path.name}", flush=True)     # from a worker too (the log counts them)
                if ok:
                    return value
                raise value
            try:
                value, ok = f(*args, **kwargs), True
            except Exception as error:       # stored and re-raised: the run's own handling decides
                value, ok = error, False
            try:
                blob = pickle.dumps((label, ok, value))
            except Exception as error:
                print(f"RESUME cannot store {path.name}: {error!r}", flush=True)
            else:
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(blob)
                tmp.rename(path)
                self.store.put(self.prefix + path.name, blob)
            if ok:
                return value
            raise value
        setattr(module, name, resumable)

