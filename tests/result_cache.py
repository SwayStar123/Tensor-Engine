"""Results of pure computations shared by a run's processes (and later runs on a kept ``DISK_CACHE_ROOT``) through
`disk_cache.shared` entries, keyed on the function, the canonical pickle of its arguments (`canonical`), the repository
`sources` and the process `settings`. Cached or not, a call computes on a copy of its arguments, as the caller's global
generators stand, and returns a copy of its result (`_fresh`). A call runs uncached while anything could make it compute
something else than its key says (`intact`); a computation is stored only when a read can stand for it (`_entry`: no
warning, no draw from or reseeding of a global generator, no repository state changed but by memos), and one that reads
a repository file its key does not cover is an error. Not seen: an attribute of an object neither a module, a class, a
container nor a repository-class instance set in place without `pytest.MonkeyPatch` or `unittest.mock`; a raw edit that
only binds new names or keys and outlives its test (`snapshot` takes it for a lazy import or a memo); a computation that
draws from a global generator and restores it (`torch.random.fork_rng` without a seed)."""
import dataclasses
import decimal
import functools
import hashlib
import inspect
import io
import itertools
import operator
import os
import pickle
import random
import sys
import types
import warnings
import weakref
from contextvars import ContextVar
from pathlib import Path
from unittest import mock

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import derive_for, exponents
from tests import disk_cache
from tests.child_process import REPO

_UNSET = object()
_session: tuple | None = None       # (cwd, sys.path) at the first `snapshot`
_baselines: dict[str, tuple] = {}   # module name -> its `_baseline`
_opened: list[set] = []     # per running build (innermost last): the repository files it opened to read
_monkeypatches = weakref.WeakSet()  # every `pytest.MonkeyPatch` made (the fixture's, `context()`'s, pytest's)
_mocks: list = []   # the `unittest.mock` patchers entered and not exited


def sources() -> list[Path]:  # test-select: read as the cache key, not run
    """`disk_cache.default_sources`, every file of the tests and every Python file of the experiments and tools."""
    files = [*(REPO / "tests").rglob("*"), *(REPO / "experiments").rglob("*.py"), *(REPO / "tools").rglob("*.py")]
    return sorted({*disk_cache.default_sources(), *(p for p in files if p.is_file() and "__pycache__" not in p.parts)})


@functools.cache
def _keyed() -> frozenset[Path]:
    return frozenset(p.resolve() for p in sources())


def settings() -> tuple:
    """The process state a result may read besides its arguments and sources: torch's threads (reduction order),
    defaults, grad / inference / anomaly / autocast modes, matmul precision, determinism, oneDNN and CPU kernels;
    numpy's floating-point error handling; mpmath's precisions; decimal's precision and rounding."""
    return (torch.get_num_threads(), str(torch.get_default_dtype()), str(torch.get_default_device()),
            torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_anomaly_enabled(),
            torch.is_autocast_enabled("cpu"), str(torch.get_autocast_dtype("cpu")),
            torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled,
            torch.backends.mkldnn.deterministic, torch.backends.cpu.get_cpu_capability(),
            tuple(sorted(np.geterr().items())), mpmath.mp.prec, mpmath.iv.prec, decimal.getcontext().prec,
            decimal.getcontext().rounding)


@functools.cache
def _repository(file) -> bool:
    return bool(file) and os.path.isabs(file) and Path(file).resolve().is_relative_to(REPO)  # (torch.ops: relative)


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
    """The loaded repository modules but the caches' (their state steers caching, not results)."""
    return [m for m in list(sys.modules.values())
            if _repository(getattr(m, "__file__", None)) and m.__name__ not in (__name__, disk_cache.__name__)]


def _bindings(space) -> dict:
    """``space`` but its caches of other machinery: `copyreg`'s slot names, the warnings' registry."""
    return {name: value for name, value in space.items() if name not in ("__slotnames__", "__warningregistry__")}


def _mutable(values, found: list, seen: set) -> list:
    """The dicts, lists and sets (subclasses too) and the attribute dicts of repository dataclass instances (but frozen
    ones') ``values`` reach through those, tuples and frozensets (``found`` extended). Instances of other repository
    classes compare by identity: their attributes are machinery (a `bitmask.Registry` interns keys as it goes)."""
    for value in values:
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, (dict, list, set)):
            found.append(value)
            _mutable([*value.keys(), *value.values()] if isinstance(value, dict) else value, found, seen)
        elif isinstance(value, (tuple, frozenset)):
            _mutable(value, found, seen)
        elif _instance(value):
            if not value.__dataclass_params__.frozen:
                found.append(vars(value))
            _mutable(list(vars(value).values()), found, seen)
    return found


def _instance(value) -> bool:
    """Whether ``value`` is an instance with attributes of a dataclass defined in a repository module."""
    return (dataclasses.is_dataclass(value) and not isinstance(value, type) and hasattr(value, "__dict__")
            and _repository(getattr(sys.modules.get(type(value).__module__), "__file__", None)))


def _copy(holder):
    """What `_holding` compares ``holder`` by: a list's items, a set's by id, a mapping's `_bindings`."""
    if isinstance(holder, list):
        return list(holder)
    if isinstance(holder, set):
        return {id(item): item for item in holder}
    return _bindings(holder)


def _baseline(module) -> tuple:
    """(``module``, (holder, `_copy`) for its namespace, its classes' and what they reach (`_mutable`); its context
    variables but the search-step counter)."""
    spaces = [vars(module), *(vars(v) for v in vars(module).values()
                              if isinstance(v, type) and v.__module__ == module.__name__)]
    holders = [*spaces, *_mutable([v for space in spaces for v in _bindings(space).values()], [], set())]
    variables = [v for v in vars(module).values() if isinstance(v, ContextVar) and v is not exponents._STEPS]
    return module, [(holder, _copy(holder)) for holder in holders], variables


def _holding(now, then, grown: bool) -> bool:
    """Whether ``now`` holds the very objects its `_copy` ``then`` holds (``grown``: a mapping maybe binding more)."""
    if isinstance(now, list):
        return len(now) == len(then) and all(map(operator.is_, now, then))
    if isinstance(now, set):
        return len(now) == len(then) and all(id(item) in then for item in now)
    if len(now) == len(then) and now.keys() == then.keys() and all(map(operator.is_, now.values(), then.values())):
        return True     # (the fast path: the same bindings in the same order)
    if not all(map(_same, map(now.get, then, itertools.repeat(_UNSET)), then.values())):
        return False
    return grown or len(now) - ("__slotnames__" in now) - ("__warningregistry__" in now) == len(then)


def _same(found, held) -> bool:
    """``found`` is ``held``, or torch's profiling wrapper of it (`torch.optim.Optimizer` wraps a subclass's ``step`` on
    its first instance)."""
    return found is held or getattr(found, "hooked", False) and getattr(found, "__wrapped__", None) is held


def _kept(baseline, grown: bool = False) -> bool:
    """Whether every holder of a module's `_baseline` holds the same objects (``grown``: mappings maybe more: memos,
    lazy imports)."""
    return all(_holding(now, then, grown) for now, then in baseline[1])


def _patched() -> bool:
    """Whether a patch is held: a `pytest.MonkeyPatch`'s (pytest's own temp-path factory aside), an entered
    `unittest.mock` patcher's, a working directory or ``sys.path`` other than the session's."""
    return (any(map(_holds, _monkeypatches)) or bool(_mocks)
            or (_session is not None and _session != (os.getcwd(), sys.path)))


def _holds(patch) -> bool:
    return (bool(patch._setitem) or patch._cwd is not None or patch._savesyspath is not None
            or any((target if isinstance(target, type) else type(target)).__module__.split(".")[0] != "_pytest"
                   for target, *_ in patch._setattr))


def snapshot(rebase: bool = False) -> None:
    """Unless a patch is held, baseline each loaded repository module that has none, was reloaded, or only grew since
    (a lazy import or export, a memo; ``rebase``: every one). Called at each test's start and right after an `intact`
    build that was stored (``rebase``: the state was its baseline, so what changed is the computation's own memos)."""
    global _session
    if _patched():
        return
    if _session is None:
        _session = os.getcwd(), list(sys.path)
    for module in _modules():
        held = _baselines.get(module.__name__)
        if rebase or held is None or held[0] is not module or not _kept(held) and _kept(held, grown=True):
            _baselines[module.__name__] = _baseline(module)


def intact() -> bool:
    """Whether nothing patches what a computation here runs: no patch is held (`_patched`), every loaded repository
    module holds what its baseline holds (`_kept`) and has none of its context variables set (the search-step counter,
    set once process-wide, aside), and no `exponents.search_budget` is active."""
    if _patched():
        return False
    for module in _modules():
        held = _baselines.get(module.__name__)
        if (held is None or held[0] is not module or not _kept(held)
                or any(v.get(_UNSET) is not _UNSET for v in held[2])):
            return False
    return exponents.search_steps_remaining() is None


_made = pytest.MonkeyPatch.__init__


@functools.wraps(_made)
def _registered(self, *args, **kwargs):
    _made(self, *args, **kwargs)
    _monkeypatches.add(self)


pytest.MonkeyPatch.__init__ = _registered


def _track(patcher) -> None:
    """Keep a `unittest.mock` ``patcher`` class's entered instances in `_mocks` until they exit."""
    enter, leave = patcher.__enter__, patcher.__exit__

    @functools.wraps(enter)
    def entered(self):
        found = enter(self)
        _mocks.append(self)
        return found

    @functools.wraps(leave)
    def left(self, *info):
        if any(entry is self for entry in _mocks):
            _mocks.remove(self)
        return leave(self, *info)
    patcher.__enter__, patcher.__exit__ = entered, left


_track(mock._patch)
_track(mock._patch_dict)


def _audit(event, args) -> None:
    """Add a repository file opened to read (not bytecode, not under the cache root) to each running build's set."""
    if _opened and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) and (
            args[2] & os.O_ACCMODE != os.O_WRONLY):
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(REPO) and "__pycache__" not in path.parts and not (
                disk_cache.ROOT is not None and path.is_relative_to(disk_cache.ROOT)):
            for opened in _opened:
                opened.add(path)


sys.addaudithook(_audit)




def _fresh(fn, arguments: bytes):
    """``fn`` on a copy of its pickled ``arguments``, its result as a copy."""
    args, kwargs = pickle.loads(arguments)
    return pickle.loads(pickle.dumps(fn(*args, **kwargs)))


def _generators() -> tuple:
    return torch.random.get_rng_state(), np.random.get_state(), random.getstate()


def _drawn(before, after) -> bool:
    """Whether a global generator's state differs between the `_generators` readings ``before`` and ``after``."""
    (torch_before, numpy_before, python_before), (torch_after, numpy_after, python_after) = before, after
    return (not torch.equal(torch_before, torch_after) or python_before != python_after
            or numpy_before[0] != numpy_after[0] or not np.array_equal(numpy_before[1], numpy_after[1])
            or numpy_before[2:] != numpy_after[2:])


def _entry(fn, arguments: bytes) -> tuple:
    """(the entry of ``fn`` on ``arguments``, (its search steps, its result), the warnings it emitted). The entry holds
    those steps (charged on each read instead of here) and result, or is None where a read could not stand for the
    computation: it warned (whatever the filters), drew from or reseeded a global generator, or changed repository state
    but by mappings binding more (a log, not a memo)."""
    args, kwargs = pickle.loads(arguments)
    opened = set()
    _opened.append(opened)
    before = _generators()
    try:
        with exponents.unmetered(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = exponents._steps()
            result = fn(*args, **kwargs)
            steps = exponents._steps() - start
    finally:
        _opened.remove(opened)
    unkeyed = sorted(map(str, opened - _keyed()))
    if unkeyed:
        raise RuntimeError(f"the computation read repository files its key does not cover: {unkeyed}")
    disk_cache.check_keyed([getattr(m, "__file__", None) for m in _modules()], _keyed())
    stands = not caught and not _drawn(before, _generators()) and all(
        _kept(held, grown=True) for held in _baselines.values())
    return pickle.dumps((steps, result) if stands else None), (steps, result), caught


def _warn(caught) -> None:
    """Emit recorded warnings again under the caller's filters, each from its module's globals as `warnings.warn`."""
    for found in caught:
        module = next((m for m in list(sys.modules.values()) if getattr(m, "__file__", None) == found.filename), None)
        space = vars(module) if module is not None else None
        warnings.warn_explicit(found.message, found.category, found.filename, found.lineno,
                               module=space and space["__name__"],
                               registry=space and space.setdefault("__warningregistry__", {}), module_globals=space)


def cached(fn):
    """``fn`` (a pure function of its arguments, the keyed sources and `settings`) shared through an entry when the
    cache is on (`disk_cache.ROOT`) and `intact`."""
    signature = inspect.signature(fn)
    name = f"{fn.__module__}:{fn.__qualname__}"

    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.args, dict(sorted(bound.kwargs.items()))
        body = canonical(arguments)     # for the key only: the computation reads a plain pickle's copy, as uncached
        copy = pickle.dumps(arguments)
        if disk_cache.ROOT is None or not intact():
            return _fresh(fn, copy)
        sources_key = disk_cache.source_key("RESULT_CACHE_SOURCE_KEY", sources)
        key = hashlib.sha256(canonical((name, sources_key, settings(), body))).hexdigest()
        own = []

        def build(temp: Path) -> None:
            entry, computed, caught = _entry(fn, copy)
            disk_cache.write(temp, entry)
            if pickle.loads(entry) is not None:
                snapshot(rebase=True)   # (else what it changed stays a change: later calls here run uncached)
            own.append((computed, caught))
        found = pickle.loads(disk_cache.shared(disk_cache.ROOT / "result_cache" / f"{fn.__name__}-{key}.pkl", build))
        if found is None and own:       # this call's computation was the build: its result and warnings
            _warn(own[0][1])
            found = pickle.loads(pickle.dumps(own[0][0]))
        elif found is None:
            return _fresh(fn, copy)
        exponents._spend(found[0])
        return found[1]
    return call


def portable(derivation):
    """``derivation`` as it pickles: its desiderata built (their builder is a closure over the solve), no `orders_memo`
    (keyed on object ids)."""
    return dataclasses.replace(derivation, desiderata_built=derivation.desiderata, desiderata_builder=None, orders_memo={})


@cached
def derived(graph, optimizer, **options) -> tuple:
    """(``graph``, `derive_for` on it): the graph returned with the derivation that refers to it."""
    return graph, portable(derive_for(graph, optimizer, **options))
