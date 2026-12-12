"""Planted faults of the exact softmax moments' refusals (`tensor_engine.softmax_moments`)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import softmax_moments
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.feature_softmax import pair_correlation, pair_moments
from tensor_engine.softmax_moments import KEY, expect, row_moments
from tests.plants import Plant, guards


def _fresh(*args):
    """`row_moments` computed afresh, its own cache cleared."""
    row_moments.cache_clear()
    return row_moments(*args)


def _unreachable_tolerance():
    """Moments of 3 + 1 keys asked to a zero tolerance: no refinement reaches it."""
    with mock.patch.object(softmax_moments, "TOLERANCE", 0.0):
        return _fresh(3, 1, 1.0, 2)


def _pair(*args):
    pair_moments.cache_clear()
    return pair_moments(*args)


def _disjoint():
    with mock.patch("tensor_engine.primitives.feature_softmax._taylor", return_value=(0.5, 0.6)):
        return _correlation(2, 1.0, 1 - 1e-10, True)


def _correlation(*args):
    pair_correlation.cache_clear()
    return pair_correlation(*args)


PLANTS = {
    "tensor_engine.primitives.feature_softmax:pair_correlation": (
        *guards(_correlation, (2, 1.0, 0.7, True), [(1, 1.0, 0.7, True)], raises=DerivationError),
        Plant(_disjoint, lambda: _correlation(2, 1.0, 1 - 1e-10, True), raises=DerivationError)),
    "tensor_engine.primitives.feature_softmax:pair_moments": guards(
        _pair, (3, 1.0, 0.7), [(3, 49.0, 0.7), (3, 1.0, 1.1), (0, 1.0, 0.7)], raises=DerivationError),
    "tensor_engine.softmax_moments:row_moments": (
        *guards(_fresh, (3, 1, 1.0, 2), [(3, 1, 49.0, 2), (3, 1, 1.0, 2, 31.0)], raises=DerivationError),
        Plant(_unreachable_tolerance, lambda: _fresh(3, 1, 1.0, 2), raises=DerivationError, slow=True)),
    "tensor_engine.softmax_moments:expect": guards(expect, ((KEY ** 2).sum(), 3, 1, 1.0), [(KEY ** 2, 3, 1, 1.0)]),
}
