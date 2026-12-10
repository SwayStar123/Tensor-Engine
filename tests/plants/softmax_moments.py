"""Planted faults of the exact softmax moments' refusals (`tensor_engine.softmax_moments`)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import softmax_moments
from tensor_engine.errors import DerivationError
from tensor_engine.softmax_moments import KEY, expect, row_moments
from tests.plants import Plant, guards


def _fresh(*args):
    """`row_moments` computed afresh, not read from its cache."""
    row_moments.cache_clear()
    return row_moments(*args)


def _unreachable_tolerance():
    """Moments of 3 + 1 keys asked to a zero tolerance: no refinement reaches it."""
    row_moments.cache_clear()
    try:
        with mock.patch.object(softmax_moments, "TOLERANCE", 0.0):
            return row_moments(3, 1, 1.0, 2)
    finally:
        row_moments.cache_clear()


PLANTS = {
    "tensor_engine.softmax_moments:row_moments": (
        *guards(_fresh, (3, 1, 1.0, 2), [(3, 1, 49.0, 2), (3, 1, 1.0, 2, 31.0)], raises=DerivationError),
        Plant(_unreachable_tolerance, lambda: _fresh(3, 1, 1.0, 2), raises=DerivationError)),
    "tensor_engine.softmax_moments:expect": guards(expect, ((KEY ** 2).sum(), 3, 1, 1.0), [(KEY ** 2, 3, 1, 1.0)]),
}
