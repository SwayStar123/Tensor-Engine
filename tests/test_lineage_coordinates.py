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


def test_permutation_moves_broadcast_axes_regions_and_source_intersections():
    half = (Fraction(0), Fraction(1, 2))
    read = lineage.sliced(lineage.broadcasted(lineage.source("b", ("n",)), ("n",), ("n", "n")), {1: half})
    moved = lineage.permuted(read, (1, 0))
    assert _piece(moved).axes == (0,)
    assert _piece(moved).image == (half,)
    assert lineage.repeated_along(moved, 0, None) == []
    assert lineage.repeated_along(moved, 1, None) == ["b"]
    assert lineage.permuted(moved, (1, 0)) == read
    other = lineage.sliced(lineage.source("b", ("n",)), {0: (Fraction(1, 2), Fraction(1))})
    other = lineage.permuted(lineage.broadcasted(other, ("n",), ("n", "n")), (1, 0))
    assert not lineage.meet(_piece(moved), _piece(other))
    regrouped = lineage.regrouped(moved, ("n", "n"), ("flat",))
    assert not _piece(regrouped).own
    assert lineage.repeated_along(regrouped, 0, None) == ["b"]


def test_permutation_moves_spread_regions_without_creating_own_coordinates():
    read = lineage.sliced(lineage.spread(lineage.source("b", ("n",)), ("k", "n")),
                          {0: (Fraction(0), Fraction(1, 2))})
    # Place a proper subregion, since slicing rescales its region to the whole output.
    read = lineage.placed(read, 0, (Fraction(0), Fraction(1, 2)))
    moved = lineage.permuted(read, (1, 0))
    assert _piece(moved).region == (lineage.WHOLE, (Fraction(0), Fraction(1, 2)))
    assert not _piece(moved).own and _piece(moved).axes is None


@pytest.mark.parametrize("order", [(0, 0), (1,), (0, 2)])
def test_permutation_refuses_a_non_bijection(order):
    with pytest.raises(ValueError, match="lineage permutation requires a bijection"):
        lineage.permuted({}, order)
