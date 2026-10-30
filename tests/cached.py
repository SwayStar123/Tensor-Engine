"""Cache for test fixtures built once."""
import copy
import functools


def copied(fn):
    """`functools.cache` whose every call returns its own deepcopy, so no test can change what another test sees."""
    cached = functools.cache(fn)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return copy.deepcopy(cached(*args, **kwargs))
    return call
