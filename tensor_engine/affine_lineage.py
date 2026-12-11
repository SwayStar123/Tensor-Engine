"""Exact scalar affine lineage, stopping at opaque tensors and at stream boundaries."""
from __future__ import annotations

from collections import defaultdict
from functools import cache
from fractions import Fraction

from .exponents import Mono, ONE
from .graph import Tensor
from .jets import Jet


def terms(t: Tensor, *, stop: Tensor | None = None) -> dict[Tensor | None, Fraction]:
    """Same-coordinate terms of t, with None the scalar constant. No expansion through unknown maps or factors."""
    from .primitives import of
    @cache
    def read(t):
        op = t.producer
        leaf = {t: Fraction(1)}
        if t is stop or op is None or op.param is not None:
            return leaf
        p = of(op)
        if p.stream_role is not None or not p.affine or p.scalar_function(op) != () or (op.has_factor and op.attrs.get("factor") != ONE):
            return leaf
        zeros = [Jet.constant(0) for _ in op.inputs]
        try:
            origin = p.jet(op, zeros)
            slots = [p.jet(op, zeros[:i] + [Jet.source()] + zeros[i + 1:]) for i in range(len(zeros))]
        except (OverflowError, ValueError):  # nonfinite recorded scalar
            return leaf
        if origin is None or any(slot is None for slot in slots):
            return leaf
        out = defaultdict(Fraction, {None: origin.value[0]})
        for x, slot in zip(op.inputs, slots):
            if slot.value[1]:
                for source, coeff in read(x).items():
                    out[source] += slot.value[1] * coeff
        return {source: coeff for source, coeff in out.items() if coeff}

    return read(t)


def smaller_ray(parts, forward: dict, scale: Mono) -> str:
    """A single-axis limit where every remaining term is smaller, under the init scales being read; '' if none."""
    sizes = [ONE if t is None else forward[t.name] for t in parts]
    if not isinstance(scale, Mono) or any(not isinstance(size, Mono) for size in sizes):
        return ""
    axes = scale.axes.union(*(size.axes for size in sizes))
    return next((axis for axis in sorted(axes) if all(size.get(axis) < scale.get(axis) for size in sizes)), "")
