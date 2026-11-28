"""pytest plugin (-p kappa_recorder, PYTHONPATH=/home/user/grader/t2): records, per test, every return value of the
public tp.kappa / tp.compare / tp.reference / cross_arch functions (floats as hex, tensors and arrays as dtype, shape and
a sha256 of their bytes, dataclasses and objects walked) and the test's outcome, to $KAPPA_RECORD/<worker>.jsonl.
Bitwise identity of two checkouts = identical records."""
import dataclasses, enum, functools, hashlib, inspect, json, math, os
from fractions import Fraction

MODULES = ("tensor_engine.tp.kappa", "tensor_engine.tp.compare", "tensor_engine.tp.reference", "tensor_engine.cross_arch")
_calls: list = []
_current = None


def enc(x, depth=0, seen=None):
    import numpy as np, torch
    seen = set() if seen is None else seen
    if depth > 8:
        return "<deep>"
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, enum.Enum):
        return f"{type(x).__name__}.{x.name}"
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return float.hex(x)
    if isinstance(x, Fraction):
        return f"F{x}"
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu().contiguous()
        return {"T": str(t.dtype), "s": list(t.shape), "h": hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:24] if t.numel() else ""}
    if isinstance(x, np.ndarray):
        return {"A": str(x.dtype), "s": list(x.shape), "h": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:24] if x.dtype != object else [enc(v, depth + 1, seen) for v in x.ravel()]}
    if isinstance(x, (np.floating,)):
        return float.hex(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if callable(x) and not dataclasses.is_dataclass(x):
        return f"<callable {getattr(x, '__qualname__', type(x).__name__)}>"
    if id(x) in seen:
        return "<cycle>"
    seen = seen | {id(x)}
    if isinstance(x, dict):
        return {"D": [[enc(k, depth + 1, seen), enc(v, depth + 1, seen)] for k, v in x.items()]}
    if isinstance(x, (list, tuple, set, frozenset)):
        items = sorted(x, key=repr) if isinstance(x, (set, frozenset)) else x
        return [type(x).__name__] + [enc(v, depth + 1, seen) for v in items]
    if dataclasses.is_dataclass(x):
        return {"C": type(x).__name__, **{f.name: enc(getattr(x, f.name), depth + 1, seen) for f in dataclasses.fields(x)}}
    d = getattr(x, "__dict__", None)
    if d is not None and type(x).__module__.startswith("tensor_engine"):
        return {"O": type(x).__name__, **{k: enc(v, depth + 1, seen) for k, v in d.items()}}
    return f"<{type(x).__name__}>"


def wrap(name, f):
    @functools.wraps(f)
    def wrapped(*a, **k):
        out = f(*a, **k)
        try:
            _calls.append([name, enc(out)])
        except Exception as e:     # never change behaviour
            _calls.append([name, f"<unencodable {type(e).__name__}>"])
        return out
    wrapped.__grader_wrapped__ = True
    return wrapped


def pytest_configure(config):
    import importlib, sys
    import tensor_engine
    for m in MODULES:
        mod = importlib.import_module(m)
        for n, f in list(vars(mod).items()):
            if n.startswith("_") or not inspect.isfunction(f) or f.__module__ != m or getattr(f, "__grader_wrapped__", False):
                continue
            w = wrap(f"{m.rsplit('.', 1)[1]}.{n}", f)
            setattr(mod, n, w)
            if getattr(tensor_engine, n, None) is f:
                setattr(tensor_engine, n, w)


def pytest_runtest_setup(item):
    _calls.clear()


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        path = os.path.join(os.environ["KAPPA_RECORD"], os.environ.get("PYTEST_XDIST_WORKER", "main") + ".jsonl")
        with open(path, "a") as fh:
            fh.write(json.dumps({"test": report.nodeid, "when": report.when, "outcome": report.outcome,
                                 "calls": list(_calls) if report.when == "call" else []}) + "\n")
