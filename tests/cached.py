"""Cache for test fixtures built once."""
import copy
import functools
import inspect


def cache(fn):
    """`functools.cache` keyed on the bound arguments with defaults applied, so default and explicit arguments (and
    positional and keyword ones) share an entry."""
    signature = inspect.signature(fn)
    by_key = functools.cache(lambda key: fn(**dict(key)))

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
