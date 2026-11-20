"""Cache for test fixtures built once."""
import copy
import copyreg
import functools
import inspect
from fractions import Fraction

_caches = []


def cache(fn):
    """`functools.cache` keyed on the bound arguments with defaults applied, so default and explicit arguments (and
    positional and keyword ones) share an entry."""
    signature = inspect.signature(fn)
    variadic = [p.name for p in signature.parameters.values() if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if variadic:
        raise TypeError(f"{fn.__qualname__} takes {variadic}: a cached function needs named parameters to key on")
    by_key = functools.cache(lambda key: fn(**dict(key)))
    _caches.append(by_key)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return by_key(tuple(bound.arguments.items()))
    return call


def copied(fn):
    """`cache` whose every call returns its own deepcopy, so no test can change what another test sees."""
    cached = cache(fn)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return deepcopy(cached(*args, **kwargs))
    return call


class _Single:
    """One held entry, and the keys computed since `cache_clear`."""

    def __init__(self):
        self.held, self.computed = {}, set()

    def cache_clear(self):
        self.held.clear()
        self.computed.clear()


def single(fn):
    """`cache` holding one entry, for values too large to keep several of: a call with another key drops the held
    value before computing its own. Its readers must run consecutively (the ``shares`` marker orders them): a key
    computed a second time before `clear` is an error, not a silent recomputation."""
    signature = inspect.signature(fn)
    memo = _Single()
    _caches.append(memo)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple(bound.arguments.items())
        if key not in memo.held:
            assert key not in memo.computed, (f"{fn.__qualname__}{key} recomputed: its readers must share a `shares` "
                                              "mark and run in collection order (not --ff / --nf)")
            memo.held.clear()
            memo.held[key] = fn(**dict(key))
            memo.computed.add(key)
        return memo.held[key]
    return call


_ATOMIC = frozenset({int, float, bool, str, type(None), Fraction})     # `copy.deepcopy` returns these themselves


@functools.cache
def _plain(cls) -> bool:
    """Whether `copy.deepcopy` copies a ``cls`` instance as ``cls.__new__(cls)`` with its ``__dict__`` deep-copied."""
    return (cls.__reduce_ex__ is object.__reduce_ex__ and cls.__reduce__ is object.__reduce__
            and cls.__getstate__ is object.__getstate__ and cls.__new__ is object.__new__
            and not any(hasattr(cls, name) for name in ("__setstate__", "__deepcopy__", "__getnewargs__",
                                                        "__getnewargs_ex__"))
            and cls not in copyreg.dispatch_table and not issubclass(cls, type)
            and not any("__slots__" in vars(k) for k in cls.__mro__))


def deepcopy(x, memo=None):
    """`copy.deepcopy`, with its sharing, built in fewer interpreter steps for dicts, lists, tuples and plain objects
    (a derivation's solve certificates hold millions of entries); everything else goes to `copy.deepcopy`."""
    memo = {} if memo is None else memo
    cls = type(x)
    if cls in _ATOMIC:
        return x
    found = memo.get(id(x), memo)
    if found is not memo:
        return found
    if cls is dict:
        if _ATOMIC.issuperset(map(type, x)) and _ATOMIC.issuperset(map(type, x.values())):
            y = memo[id(x)] = x.copy()
        else:
            y = memo[id(x)] = {}
            for k, v in x.items():
                y[deepcopy(k, memo)] = deepcopy(v, memo)
    elif cls is list:
        y = memo[id(x)] = []
        y.extend(x if _ATOMIC.issuperset(map(type, x)) else (deepcopy(v, memo) for v in x))
    elif cls is tuple:
        if _ATOMIC.issuperset(map(type, x)):
            return x
        items = [deepcopy(v, memo) for v in x]
        found = memo.get(id(x), memo)          # (a cycle through the tuple copied it already)
        if found is not memo:
            return found
        y = memo[id(x)] = x if all(a is b for a, b in zip(items, x)) else tuple(items)
    elif _plain(cls) and "__deepcopy__" not in vars(x):      # `copy.deepcopy` also honours an instance hook
        y = memo[id(x)] = object.__new__(cls)
        y.__dict__.update(deepcopy(x.__dict__, memo))
    else:
        return copy.deepcopy(x, memo)
    return y


def clear():
    """Empty every cache `cache` made (a module's entries must not stay alive in the worker for later files)."""
    for by_key in _caches:
        by_key.cache_clear()
