"""Exact fixed-table layout tests for the scale primitive."""
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_engine.primitives.scale import _table


class Context:
    def __init__(self, **sizes):
        self.sizes = sizes

    def size(self, dim):
        return self.sizes[dim]


def op(value, *, divide=False, dims=("width",)):
    return SimpleNamespace(
        attrs={"table_value": value, "table_divide": divide},
        output=SimpleNamespace(name="scaled", dims=dims),
    )


def test_table_keeps_feature_values_and_broadcasts_position_values():
    ctx = Context(width=2)
    assert _table(op([[[2.0, 3.0]]]), ctx).tolist() == [[2.0, 3.0]]
    assert _table(op([[[2.0], [3.0]]]), ctx).tolist() == [[2.0, 2.0], [3.0, 3.0]]


def test_table_flattens_multiple_position_axes_in_row_major_order():
    value = np.arange(1.0, 7.0).reshape(1, 2, 3, 1)
    actual = _table(op(value.tolist()), Context(width=2))
    expected = np.repeat(np.arange(1.0, 7.0)[:, None], 2, axis=1)
    np.testing.assert_array_equal(actual, expected)


def test_table_division_uses_the_exact_reciprocal():
    actual = _table(op([[[2.0], [4.0]]], divide=True), Context(width=2))
    np.testing.assert_array_equal(actual, [[0.5, 0.5], [0.25, 0.25]])


def test_table_rejects_an_incompatible_recorded_shape():
    with pytest.raises(ValueError, match=r"scale scaled: fixed table shape \(1, 2, 1\) does not broadcast to \(3, 2\)"):
        _table(op([[[1.0], [2.0]]]), Context(width=2), positions=3)
