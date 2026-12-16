"""Storage axes as term labels."""
from __future__ import annotations

from dataclasses import replace

from ..exponents import ONE, is_mono
from ..graph import Dim
from ..physical_layout import expanded
from . import term


def axes(before, pairwise=False, tag=""):
    """A distinct label for each storage axis, with packed feature axes naming their factors."""
    dims = tuple(d for d in expanded(before) if isinstance(d, Dim))
    features = tuple(replace(f, name=f.name + tag) for f in term.features(dims))
    return term.bind_axes(before, dims, features, pairwise=pairwise, tag=tag)


def at(axis):
    """The addressed axis and its known neighbours, with an unplaced run on the other side."""
    count = axis + 1 if axis >= 0 else -axis
    slots = tuple(term.Label(f"axis{i}", term.STORAGE) for i in range(count))
    return (*slots, term.UNPLACED) if axis >= 0 else (term.UNPLACED, *slots)


def physical_labels(x):
    """``x``'s storage axes, each position labelled with its stored size."""
    first = next((s for s in x.physical_layout if s != "batch" and not isinstance(s, Dim)), None)
    count = first if is_mono(first) else ONE
    return term.bind_axes(x.physical_layout, x.dims, term.features(x.dims), p=replace(term.P, count=count))
