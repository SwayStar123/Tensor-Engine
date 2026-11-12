"""Coordinate algebra for sources moved, copied over new feature axes or gathered along an axis."""
from fractions import Fraction

import pytest

from tensor_engine import lineage


def _piece(read):
    (piece,) = read["b"]
    return piece


def _broadcast(read, rank: int, out_rank: int):
    """``read`` (``rank`` axes) copied over ``out_rank - rank`` new leading axes."""
    return lineage.moved(read, tuple(range(out_rank - rank, out_rank)), out_rank)


def test_broadcast_lineage_repeats_only_on_new_axes():
    source = lineage.source("b", ("n", "m"))
    assert _broadcast(source, 2, 2) == source
    read = _broadcast(source, 2, 3)
    assert _piece(read).frame == lineage.Frame(("n", "m"))
    assert _piece(read).axes == (1, 2)
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == []
    assert lineage.repeated_along(read, 2, None) == []
    lifted = _broadcast(read, 3, 4)
    assert _piece(lifted).axes == (2, 3)
    assert lineage.repeated_along(lifted, 1, 4) == ["b"]
    assert lineage.repeated_along(lifted, 2, None) == []


def test_broadcast_lineage_slices_source_axes_without_slicing_shared_entries():
    read = _broadcast(lineage.source("b", ("n",)), 1, 2)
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
    scalar = _broadcast(lineage.source("b", ()), 0, 2)
    assert _piece(scalar).axes == ()
    assert lineage.repeated_along(scalar, 0, 4) == ["b"]
    assert lineage.repeated_along(scalar, 1, None) == ["b"]
    spread = lineage.spread(lineage.source("b", ("n",)), ("n",))
    read = _broadcast(spread, 1, 2)
    assert lineage.repeated_along(read, 0, 4) == ["b"]
    assert lineage.repeated_along(read, 1, None) == ["b"]


@pytest.mark.parametrize("to", [(0, 0), (2,), (-1,)])
def test_a_move_refuses_shared_or_missing_axes(to):
    with pytest.raises(ValueError, match="lineage move requires distinct axes"):
        lineage.moved(lineage.source("b", ("n",) * len(to)), to, 2)


def test_a_gathered_axis_reads_its_whole_image_and_keeps_the_other_coordinates():
    """A (rows, heads) table read at fixed rows into (heads,): distinct heads read disjoint columns (no repeat along
    heads), every entry may read any row, so two pieces meet only where their head columns do."""
    table = lineage.source("b", ("rows", "heads"))
    read = lineage.moved(table, (None, 0), 1)
    assert _piece(read).axes == (None, 0) and _piece(read).region == (lineage.WHOLE,)
    assert lineage.repeated_along(read, 0, None) == []
    half, rest = (Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))
    first, last = (lineage.sliced(lineage.moved(lineage.sliced(table, {1: cut}), (None, 0), 1), {0: lineage.WHOLE})
                   for cut in (half, rest))
    assert not lineage.meet(_piece(first), _piece(last))
    top, bottom = (lineage.moved(lineage.sliced(table, {0: cut}), (None, 0), 1) for cut in (half, rest))
    assert not lineage.meet(_piece(top), _piece(bottom))        # disjoint rows
    assert lineage.meet(_piece(read), _piece(top))
    assert lineage.meet(_piece(read), _piece(lineage.spread(table, ("heads",))))
    copied = lineage.moved(read, (1,), 2)                       # then copied over a new leading axis
    assert lineage.repeated_along(copied, 0, 4) == ["b"] and lineage.repeated_along(copied, 1, None) == []
    regrouped = lineage.regrouped(read, ("heads",), ("flat",))
    assert not _piece(regrouped).own


def test_permutation_moves_broadcast_axes_regions_and_source_intersections():
    half = (Fraction(0), Fraction(1, 2))
    read = lineage.sliced(_broadcast(lineage.source("b", ("n",)), 1, 2), {1: half})
    moved = lineage.permuted(read, (1, 0))
    assert _piece(moved).axes == (0,)
    assert _piece(moved).image == (half,)
    assert lineage.repeated_along(moved, 0, None) == []
    assert lineage.repeated_along(moved, 1, None) == ["b"]
    assert lineage.permuted(moved, (1, 0)) == read
    other = lineage.sliced(lineage.source("b", ("n",)), {0: (Fraction(1, 2), Fraction(1))})
    other = lineage.permuted(_broadcast(other, 1, 2), (1, 0))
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
