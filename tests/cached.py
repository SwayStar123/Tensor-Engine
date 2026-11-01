"""Cache for test fixtures built once."""
import copy
import functools
import inspect
from collections.abc import Mapping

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
        return copy.deepcopy(cached(*args, **kwargs))
    return call


def clear():
    """Empty every cache `cache` made (a module's entries must not stay alive in the worker for later files)."""
    for by_key in _caches:
        by_key.cache_clear()


class Lazy(Mapping):
    """``{name: compute(name)}`` computed on first access, so importing (collecting) a test module does no work."""

    def __init__(self, names, compute):
        self._names, self._compute, self._values = tuple(names), compute, {}

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        if name not in self._values:
            self._values[name] = self._compute(name)
        return self._values[name]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)
