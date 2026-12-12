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



def window(out):
    """An exposed tap axis, possibly packed with the channels or followed by a spatial flatten."""
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out = out.args[0]
    if isinstance(out, term.Move) and isinstance(out.ix, term.Aff) and out.ix.tap is not None:
        return out.ix
    return None


def physical(op, out):
    """The maps that convert from and to physical storage: an exposed window or a recorded spatial input."""
    return window(out) is not None or "input_sizes" in op.attrs and "input_shape" in op.attrs


def copies(out):
    """Each broadcast feature is new, or folded into an existing feature as its low digits."""
    axes = {}
    for t in term.walk(out):
        match t:
            case term.Input():
                axes.update((l, l.dim) for l in t.labels if l.sort == term.FEATURE)
            case term.Move(ix=term.Bc(axis=l)) if l.sort == term.FEATURE:
                axes[l] = None
            case term.Move(ix=term.Radix(axes=(src, extra), outs=(dst,))) if src in axes and axes.get(extra, 0) is None:
                axes[dst] = axes[src]
            case _:
                return None
    return [(l.dim, axes[l]) for l in out.labels if l.sort == term.FEATURE]



def view(op, out):
    """Regroup or select coordinates without duplicating them. A physical identity may have no index steps."""
    if isinstance(out, term.Input):
        return bool(op.attrs.get("physical_identity"))
    while isinstance(out, term.Move) and isinstance(out.ix, (term.Gat, term.Radix, term.Aff)):
        if isinstance(out.ix, term.Aff) and (out.ix.tap is not None or out.ix.fill):
            return False
        out = out.args[0]
    return isinstance(out, term.Input)
