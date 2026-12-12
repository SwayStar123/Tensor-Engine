"""Storage axes as term labels."""
from __future__ import annotations

from dataclasses import replace

from ..graph import Dim
from ..exponents import ONE, is_mono
from ..physical_layout import expanded, factors
from . import term


def axes(before, pairwise=False, tag=""):
    """A distinct label for each storage axis, with packed feature axes naming their factors."""
    dims = tuple(d for d in expanded(before) if isinstance(d, Dim))
    features = iter(replace(f, name=f.name + tag) for f in term.features(dims))
    labels = []
    for i, a in enumerate(before):
        if a == "batch":
            label = term.B
        elif isinstance(a, Dim):
            label = next(features)
        elif len(factors(a)) > 1:
            label = term.Label(f"packed{i}{tag}", term.FEATURE, extent=a, packed=tuple(next(features) for _ in factors(a)))
        else:
            label = term.Label(f"p{i}{tag}", term.KEY if pairwise and i == 2 else term.POSITION,
                               extent=a if isinstance(a, int) else "infer")
        labels.append(label)
    return tuple(labels)


def physical_labels(x):
    labels = term.laid_out(x, term.features(x.dims), split=True)
    return tuple(replace(lab, count=size if is_mono(size) else ONE) if lab.sort == term.POSITION else lab
                 for lab, size in zip(labels, x.physical_layout, strict=True))
