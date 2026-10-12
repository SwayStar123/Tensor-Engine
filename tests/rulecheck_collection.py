"""Immutable process cache for the rule-check differential collection."""
import functools
import pickle


@functools.cache
def _serialized_collection() -> bytes:
    from tests import test_rulecheck_differential as differential
    return pickle.dumps(differential._attribute_corpus()[:3], protocol=pickle.HIGHEST_PROTOCOL)


def collected():
    """Return a fresh copy of the cached queries, failures, and branch arms."""
    return pickle.loads(_serialized_collection())
