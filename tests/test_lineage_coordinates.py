"""Coordinate algebra for sources copied over leading feature axes."""
from fractions import Fraction

import pytest

from tensor_engine import lineage


def _piece(read):
    (piece,) = read["b"]
    return piece


def test_broadcast_lineage_repeats_only_on_new_axes():
    source = lineage.source("b", ("n", "m"))
    assert lineage.broadcasted(source, ("n", "m"), ("n", "m")) is source
    read = lineage.broadcasted(source, ("n", "m"), ("k", "n", "m"))
    assert _piece(read).frame == lineage.Frame(("n", "m"))
    assert _piece(read).axes == (1, 2)
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == []
    assert lineage.repeated_along(read, 2, None) == []
    lifted = lineage.broadcasted(read, ("k", "n", "m"), ("j", "k", "n", "m"))
    assert _piece(lifted).axes == (2, 3)
    assert lineage.repeated_along(lifted, 1, 4) == ["b"]
    assert lineage.repeated_along(lifted, 2, None) == []


def test_broadcast_lineage_slices_source_axes_without_slicing_shared_entries():
    read = lineage.broadcasted(lineage.source("b", ("n",)), ("n",), ("k", "n"))
    half = (Fraction(0), Fraction(1, 2))
    copied = lineage.sliced(read, {0: half})
    first = lineage.sliced(read, {1: half})
    last = lineage.sliced(read, {1: (Fraction(1, 2), Fraction(1))})
    assert _piece(copied).image == (lineage.WHOLE,)
    assert _piece(first).image == (half,)
    assert lineage.meet(_piece(copied), _piece(first))
    assert not lineage.meet(_piece(first), _piece(last))
    contracted = lineage.spread(first, ("k", "n"))
    assert lineage.meet(_piece(first), _piece(contracted))
    assert not lineage.meet(_piece(last), _piece(contracted))
    assert lineage.repeated_along(first, 0, 4) == ["b"]
    assert lineage.repeated_along(first, 1, None) == []


def test_broadcast_lineage_keeps_scalar_and_spread_sharing():
    scalar = lineage.broadcasted(lineage.source("b", ()), (), ("k", "n"))
    assert _piece(scalar).axes == ()
    assert lineage.repeated_along(scalar, 0, 4) == ["b"]
    assert lineage.repeated_along(scalar, 1, None) == ["b"]
    spread = lineage.spread(lineage.source("b", ("n",)), ("n",))
    read = lineage.broadcasted(spread, ("n",), ("k", "n"))
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == ["b"]


def test_broadcast_lineage_refuses_a_non_suffix_map():
    with pytest.raises(ValueError, match="lineage broadcast requires a suffix"):
        lineage.broadcasted(lineage.source("b", ("n",)), ("n",), ("n", "k"))
