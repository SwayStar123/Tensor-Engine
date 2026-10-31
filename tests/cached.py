"""Cache for test fixtures built once."""
import copy
import functools
import inspect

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
