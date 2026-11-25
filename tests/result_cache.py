"""Results of pure computations shared by a run's processes (and later runs on a kept ``DISK_CACHE_ROOT``) through
`disk_cache.shared` entries. An entry is keyed on the function, the canonical pickle of its arguments (`canonical`),
every repository source (`sources`) and the settings that change floats (`settings`); every call returns a freshly
unpickled copy. A call runs uncached (nothing read or written) while it could compute something else than its key says
(`intact`): code of a repository module or class rebound since its `snapshot`, a `pytest.MonkeyPatch` holding a patch, a
repository context variable set, or a test that patches (`patching`). Global RNGs are seeded inside every call and
restored after it (`_isolated`); warnings are replayed."""
import contextlib
import functools
import hashlib
import inspect
import io
import itertools
import operator
import os
import pickle
import random
import re
import sys
import types
import warnings
import weakref
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import derive_for, exponents
from tests import disk_cache
from tests.child_process import REPO

PACKAGES = ("tensor_engine", "experiments", "tests", "tools")
patching = False    # whether the running test patches: set per test (`testing`)
_UNSET = object()
_snapshots: dict[str, tuple] = {}   # module name -> (module, its `_namespace`, its classes', its context vars)


def sources() -> list[Path]:
    """Every file of the engine package and every Python file of the other repository packages."""
    package = [p for p in (REPO / "tensor_engine").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return package + [p for name in PACKAGES[1:] for p in (REPO / name).rglob("*.py") if "__pycache__" not in p.parts]


@functools.cache
def source_key() -> str:
    """`sources`' key, or ``RESULT_CACHE_SOURCE_KEY``: conftest fixes it once per run, as for `disk_cache.source_key`."""
    return os.environ.get("RESULT_CACHE_SOURCE_KEY") or disk_cache.build_key(sources())


@functools.cache
def _keyed() -> frozenset[Path]:
    return frozenset(p.resolve() for p in sources())


def settings() -> tuple:
    """The process settings a result may read besides its arguments: torch's threads (reduction order), default dtype
    and determinism, mpmath's precisions."""
    return (torch.get_num_threads(), str(torch.get_default_dtype()), torch.are_deterministic_algorithms_enabled(),
            mpmath.mp.prec, mpmath.iv.prec)


@functools.cache
def _repository(file) -> bool:
    return bool(file) and Path(file).resolve().is_relative_to(REPO)


class _Canonical(pickle._Pickler):
    """A pickle whose bytes depend only on the value: a set's elements in the order of their own canonical pickles; a
    global only by reference into a keyed or installed module."""
    dispatch = dict(pickle._Pickler.dispatch)

    def save_set(self, obj):
        self.save_reduce(type(obj), (sorted(obj, key=canonical),), obj=obj)

    def save_global(self, obj, name=None):
        module = sys.modules.get(pickle.whichmodule(obj, name or obj.__qualname__))
        file = getattr(module, "__file__", None)
        if module is None or module.__name__ == "__main__" or (_repository(file)
                                                               and Path(file).resolve() not in _keyed()):
            raise pickle.PicklingError(f"{obj!r} is not defined in a keyed module")
        super().save_global(obj, name)

    dispatch[set] = dispatch[frozenset] = save_set
    dispatch[types.FunctionType] = save_global


def canonical(obj) -> bytes:
    """``obj``'s canonical pickle (TypeError if it has none: a local function, a lambda, an object pickle refuses)."""
    buffer = io.BytesIO()
    try:
        _Canonical(buffer, protocol=5).dump(obj)
    except (pickle.PicklingError, AttributeError) as error:
        raise TypeError(f"no canonical pickle: {error}") from error
    return buffer.getvalue()


def _modules() -> list:
    return [m for m in list(sys.modules.values()) if _repository(getattr(m, "__file__", None))]


def _namespace(holder) -> tuple:
    """(``holder``'s namespace, its size, the names of its code, that code): functions, classes, methods, properties."""
    space = vars(holder)
    names = tuple(k for k, v in space.items() if callable(v) or isinstance(v, (classmethod, property)))
    return space, _size(space), names, tuple(space[name] for name in names)


def _size(space) -> int:
    return len(space) - ("__slotnames__" in space)     # (`copyreg` caches a class's slot names on its first copy)


def snapshot() -> None:
    """Record the loaded repository modules not recorded yet: their code, their classes' code and their context
    variables, what `intact` compares. Called where nothing is patched: at each test's start and after a computation."""
    for module in _modules():
        if module.__name__ not in _snapshots:
            classes = [v for v in vars(module).values() if isinstance(v, type) and v.__module__ == module.__name__]
            _snapshots[module.__name__] = (module, _namespace(module), list(map(_namespace, classes)),
                                           [v for v in vars(module).values() if isinstance(v, ContextVar)
                                            and v is not exponents._STEPS])


def intact() -> bool:
    """Whether nothing patches what a computation here runs: the running test does not patch, no `pytest.MonkeyPatch`
    `_holds` a patch, every loaded repository module is snapshotted with its code and its classes' still the same objects
    (a class gaining or losing an attribute too), no repository context variable is set but the search-step counter
    (set once, process-wide), and no `exponents.search_budget` is active."""
    if patching or any(map(_holds, _monkeypatches)):
        return False
    for module in _modules():
        held = _snapshots.get(module.__name__)
        if held is None or held[0] is not module:
            return False
        _, (space, _, names, values), classes, variables = held
        if not _same(space, names, values) or any(_size(space) != size or not _same(space, names, values)
                                                  for space, size, names, values in classes):
            return False
        if any(var.get(_UNSET) is not _UNSET for var in variables):
            return False
    return exponents.search_steps_remaining() is None


def _same(space, names, values) -> bool:
    found = tuple(map(space.get, names, itertools.repeat(_UNSET)))
    return all(map(operator.is_, found, values)) or all(map(_kept, found, values))


def _kept(found, held) -> bool:
    """``found`` is ``held``, or torch's profiling wrapper of it (`torch.optim.Optimizer` wraps a subclass's ``step`` on
    its first instance)."""
    return found is held or getattr(found, "hooked", False) and getattr(found, "__wrapped__", None) is held


def _holds(patch) -> bool:
    """Whether a `pytest.MonkeyPatch` holds a patch, pytest's own session state (its temp-path factory) aside."""
    return bool(patch._setitem) or any(type(target).__module__.split(".")[0] != "_pytest"
                                       for target, *_ in patch._setattr)


_monkeypatches = weakref.WeakSet()      # every `pytest.MonkeyPatch` made (the fixture's, `MonkeyPatch.context()`'s, pytest's own)
_made = pytest.MonkeyPatch.__init__


@functools.wraps(_made)
def _registered(self, *args, **kwargs):
    _made(self, *args, **kwargs)
    _monkeypatches.add(self)


pytest.MonkeyPatch.__init__ = _registered


@functools.cache
def patches(file: str) -> bool:
    """Whether the test module at ``file`` uses `unittest.mock` (by name)."""
    return bool(re.search(r"\bmock\b", Path(file).read_text(encoding="utf-8")))


@contextlib.contextmanager
def _isolated():
    """torch's, numpy's and `random`'s global generators seeded with 0 inside, restored after."""
    states = torch.random.get_rng_state(), np.random.get_state(), random.getstate()
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    try:
        yield
    finally:
        torch.random.set_rng_state(states[0])
        np.random.set_state(states[1])
        random.setstate(states[2])


def _replayed(caught) -> None:
    for message, category, filename, lineno in caught:
        warnings.warn_explicit(message, category, filename, lineno)


def cached(fn):
    """``fn`` (a pure function of its arguments, the keyed sources and `settings`) shared through an entry when the
    cache is on (`disk_cache.ROOT`) and `intact`; its warnings are replayed on every call."""
    signature = inspect.signature(fn)
    name = f"{fn.__module__}:{fn.__qualname__}"

    def compute(args, kwargs) -> bytes:
        with _isolated(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn(*args, **kwargs)
        return pickle.dumps(([(w.message, w.category, w.filename, w.lineno) for w in caught], result))

    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if disk_cache.ROOT is None or not intact():
            with _isolated():
                return fn(*bound.args, **bound.kwargs)
        body = canonical((bound.args, dict(sorted(bound.kwargs.items()))))
        key = hashlib.sha256(canonical((name, source_key(), settings(), body))).hexdigest()

        def build(temp: Path) -> None:
            data = compute(*pickle.loads(body))     # on the arguments as keyed: a copy the call cannot change
            disk_cache.check_keyed([getattr(m, "__file__", None) for m in _modules()], _keyed())
            snapshot()
            disk_cache.write(temp, data)
        caught, result = pickle.loads(disk_cache.shared(disk_cache.ROOT / "result_cache" / f"{fn.__name__}-{key}.pkl",
                                                        build))
        _replayed(caught)
        return result
    return call


def portable(derivation):
    """``derivation`` as it pickles: its desiderata built (their builder is a closure over the solve), no `orders_memo`
    (keyed on object ids)."""
    return replace(derivation, desiderata_built=derivation.desiderata, desiderata_builder=None, orders_memo={})


@cached
def derived(graph, optimizer, **options) -> tuple:
    """(``graph``, `derive_for` on it): the graph returned with the derivation that refers to it."""
    return graph, portable(derive_for(graph, optimizer, **options))


@contextlib.contextmanager
def testing(item):
    """Around a test's setup, call and teardown: `snapshot` first, `patching` if it requests ``monkeypatch`` or its
    module `patches`."""
    global patching
    snapshot()
    patching = "monkeypatch" in getattr(item, "fixturenames", ()) or patches(str(item.path))
    try:
        yield
    finally:
        patching = False
