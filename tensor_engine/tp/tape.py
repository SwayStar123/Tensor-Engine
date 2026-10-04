"""Reverse-mode differentiation of width series, and the layout of the limit's arrays.

Every value is a `Node` holding a `Series` and the axes of its arrays: "B" (batch), "P" (positions;
also the query positions of attention scores), "K" (key positions), or a graph `Dim`. A width-growing
dim (exponent 1 in width) has a *virtual* size (its particles); fixed dims keep their size.

Backward passes use each op's derivative at its leading-order inputs (the Master Theorem limit of
the gradient), applied to every order of the incoming gradient. Exponent bookkeeping:
* a sum over a width-growing dim of true size base * r is ``base * mean`` over its particles, one
  more power of r (moments, see `bilinear(..., moment=...)`);
* the derivative of such a sum with respect to one coordinate has no such factor;
* a broadcast over a width-growing dim in the forward pass is such a sum in the backward pass.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import torch

from .series import (Saturated, Scalar, Series, Term, WINDOW, base_points, bilinear as series_bilinear, odd_product,
                     par_even, par_generic, par_mul, smooth as series_smooth)
from ..graph import Dim, Graph


# Orders kept below a gradient's leading one: the updates read only the leading order of a gradient (the module docstring),
# and each kept order is one more vector every Gaussian matrix on the way back is conditioned on
BACKWARD_WINDOW = Fraction(1, 2)


class Layout:
    """Base and virtual sizes of a graph's dims. ``virtual``: particles per unit of base size of a
    width-growing dim (a virtual width ratio)."""

    def __init__(self, graph: Graph, base: dict, virtual: int):
        self.graph, self.base, self.virtual = graph, dict(base), virtual
        for d in graph.dims.values():
            w = d.size.get("width")
            if w not in (0, 1):
                raise NotImplementedError(f"dim {d.name} grows like width^{w}; only fixed or linear dims are supported")

    @staticmethod
    def grows(d: Dim) -> bool:
        return d.size.get("width") == 1

    def vsize(self, d: Dim) -> int:
        return self.base[d.name] * self.virtual if self.grows(d) else self.base[d.name]

    def shape(self, axes, batch: int, positions: int) -> tuple:
        sizes = {"B": batch, "P": positions, "K": positions}
        return tuple(sizes[a] if isinstance(a, str) else self.vsize(a) for a in axes)

    def sum_factor(self, dims) -> tuple[float, int]:
        """(coefficient, power of r) turning a sum over the particles of these dims into the true sum."""
        coef, power = 1.0, 0
        for d in dims:
            if isinstance(d, Dim) and self.grows(d):
                coef *= self.base[d.name] / self.vsize(d)
                power += 1
        return coef, power

    def space(self, dims) -> tuple[int, float, int]:
        """(virtual size, base size, number of growing dims) of the flattened dims."""
        c = math.prod(self.vsize(d) for d in dims)
        b = math.prod(self.base[d.name] for d in dims)
        return c, b, sum(1 for d in dims if self.grows(d))


class Node:
    """A value on the tape: its series, the axes of its arrays, and (for scores a key mask restricted) ``mask``, the
    boolean array of entries that are exactly -inf, whose series entries are 0 (a -inf is not a number a series can
    carry across orders; ops that read a masked tensor take the mask, `Primitive.limit_masked`)."""
    __slots__ = ("value", "axes", "shape", "grad", "name", "mask")

    def __init__(self, value: Series, axes: tuple, shape: tuple, name: str = "", mask: torch.Tensor | None = None):
        self.value, self.axes, self.shape, self.name, self.mask = value, tuple(axes), tuple(shape), name, mask
        self.grad: Series | None = None

    def zeros(self, dtype) -> torch.Tensor:
        return torch.zeros(self.shape, dtype=dtype)

    def __repr__(self) -> str:
        return f"Node({self.name}: {self.value})"


@dataclass
class _Entry:
    out: Node
    inputs: list
    vjp: object


def _broadcast_dims(out_axes, in_axes) -> list:
    """Dims of the output that an input was broadcast along (summed in its gradient)."""
    present = {a for a in in_axes if isinstance(a, Dim)}
    return [a for a in out_axes if isinstance(a, Dim) and a not in present]


class Tape:
    def __init__(self, layout: Layout, dtype=torch.float64, fluctuations: bool = True):
        self.layout, self.dtype, self.fluctuations = layout, dtype, fluctuations
        self.entries: list[_Entry] = []
        self.recording = True

    def record(self, out: Node, inputs: list, vjp) -> Node:
        if self.recording:
            self.entries.append(_Entry(out, inputs, vjp))
        return out

    def clear(self) -> None:
        self.entries = []

    def backward(self, seeds: list[tuple[Node, Series]]) -> None:
        for node, g in seeds:
            node.grad = g if node.grad is None else node.grad + g
        for entry in reversed(self.entries):
            g = entry.out.grad
            if g is None or g.is_zero:
                continue
            reference = float(g.terms[g.lead].coef.abs().max())      # the scale of the leading order (lower ones may be huge)
            for node, gi in zip(entry.inputs, entry.vjp(g)):
                if node is None or gi is None or gi.flush(reference).prune(BACKWARD_WINDOW).is_zero:
                    continue
                node.grad = gi if node.grad is None else node.grad + gi

    # ----- helpers --------------------------------------------------------------------------
    def _unbroadcast(self, g: torch.Tensor, shape: tuple) -> torch.Tensor:
        while g.dim() > len(shape):
            g = g.sum(0)
        for i, s in enumerate(shape):
            if s == 1 and g.shape[i] != 1:
                g = g.sum(i, keepdim=True)
        return g

    def _rescale_broadcast(self, gs: Series, out: Node, inp: Node) -> Series:
        return self._summed(gs, _broadcast_dims(out.axes, inp.axes))

    def _summed(self, gs: Series, dims) -> Series:
        """``gs``, a sum over the particles of ``dims``, as the true sum over their n = base r coordinates: a growing dim
        is a law of large numbers (base * mean, one power of r) for an even order, and for an order that is odd under
        some source (exactly zero mean in the limit) its CLT fluctuation sqrt(n) x rms, a random variable of the limit
        (the particles' sum scaled by sqrt(base / V) is the same Gaussian in law)."""
        coef, power = self.layout.sum_factor(dims)
        if power == 0 and coef == 1.0:
            return gs
        out = Series()
        for e, t in gs.terms.items():
            if odd_product(t.parity, {}):
                out.add_term(e + Fraction(power, 2), t.coef * math.sqrt(coef), par_generic(t.parity))
            else:
                out.add_term(e + power, t.coef * coef, t.parity)
        return out.prune()

    # ----- primitives -----------------------------------------------------------------------
    def add(self, a: Node, b: Node, name: str = "") -> Node:
        shape = torch.broadcast_shapes(a.shape, b.shape)
        axes = a.axes if len(a.axes) >= len(b.axes) else b.axes
        out = Series()
        for x in (a.value, b.value):
            for e, t in x.terms.items():
                out.add_term(e, t.coef.expand(shape), t.parity)
        node = Node(out.prune(), axes, shape, name)

        def vjp(g: Series):
            return [self._rescale_broadcast(g.map(lambda c: self._unbroadcast(c, a.shape)), node, a),
                    self._rescale_broadcast(g.map(lambda c: self._unbroadcast(c, b.shape)), node, b)]
        return self.record(node, [a, b], vjp)

    def scale(self, x: Node, s: Scalar, name: str = "") -> Node:
        node = Node(x.value.times(s), x.axes, x.shape, name)
        return self.record(node, [x], lambda g: [g.times(s)])

    def linear_map(self, x: Node, fn, axes: tuple, name: str = "", sums: tuple = ()) -> Node:
        """A fixed linear map of the arrays (reshape, rope, ...). ``sums``: the dims whose coordinates the map copies x
        into (new axes of copies), which its gradient sums over (`_summed`)."""
        out = x.value.map(fn)
        shape = tuple(fn(x.zeros(self.dtype)).shape)
        node = Node(out, axes, shape, name)

        def vjp(g: Series):
            _, back = torch.func.vjp(fn, x.zeros(self.dtype))
            return [self._summed(g.map(lambda c: back(c)[0]), sums)]
        return self.record(node, [x], vjp)

    def detach(self, x: Node, name: str = "") -> Node:
        """The same value with no gradient flowing back through it (the executor's ``detach``)."""
        return Node(x.value, x.axes, x.shape, name, x.mask)

    def concat(self, xs: list[Node], dim: int, axes: tuple, name: str = "") -> Node:
        """Concatenation along array dimension ``dim``: the sum of each part placed in its slot of zeros (linear in
        every part, so every order is the parts' orders placed side by side)."""
        total = sum(x.shape[dim] for x in xs)
        out, start = None, 0
        for x in xs:
            def place(a, start=start, n=x.shape[dim]):
                before, after = list(a.shape), list(a.shape)
                before[dim], after[dim] = start, total - start - n
                return torch.cat([a.new_zeros(before), a, a.new_zeros(after)], dim)
            part = self.linear_map(x, place, axes)
            out = part if out is None else self.add(out, part)
            start += x.shape[dim]
        out.name = name
        return out

    def bilinear(self, fn, a: Node, b: Node, axes: tuple, moment: tuple = (), shift=0, name: str = "") -> Node:
        """``fn(A, B)`` bilinear. ``moment``: the growing dims fn sums over (an inner product): the true
        sum is base * mean (one power of r each); odd integrands vanish exactly in the LLN limit, and with a fixed-size
        output their CLT fluctuation (a random variable of the limit, `series.bilinear`) is kept instead."""
        coef, power = self.layout.sum_factor(moment)
        fixed_output = not any(self.layout.grows(d) for d in axes if isinstance(d, Dim))
        fluctuation = (Fraction(shift) + Fraction(power, 2), math.sqrt(coef)) \
            if moment and fixed_output and self.fluctuations else None
        value = series_bilinear(fn, a.value, b.value, shift=Fraction(shift) + power, rescale=coef, moment=bool(moment),
                                fluctuation=fluctuation)
        shape = tuple(fn(a.zeros(self.dtype), b.zeros(self.dtype)).shape)
        node = Node(value, axes, shape, name)

        def vjp(g: Series):
            ga, gb = Series(), Series()
            for eg, tg in g.terms.items():
                for eb, tb in b.value.terms.items():
                    _, back = torch.func.vjp(lambda u: fn(u, tb.coef), a.zeros(self.dtype))
                    self._add_gradient(ga, node, a, eg + eb + shift, back(tg.coef)[0], tg.parity, tb.parity)
                for ea, ta in a.value.terms.items():
                    _, back = torch.func.vjp(lambda u: fn(ta.coef, u), b.zeros(self.dtype))
                    self._add_gradient(gb, node, b, eg + ea + shift, back(tg.coef)[0], tg.parity, ta.parity)
            return [ga.prune(), gb.prune()]
        return self.record(node, [a, b], vjp)

    def _add_gradient(self, out: Series, node: Node, inp: Node, exponent, array: torch.Tensor, par_g: dict,
                      par_other: dict) -> None:
        """One term of the gradient of ``inp`` (``array``: the vjp summed over every dim the input was broadcast along).
        A growing broadcast dim is a sum over n = base r coordinates of products g x other: with an even integrand a law
        of large numbers, base * mean (one power of r per dim); with an odd one (exactly zero mean in the limit: the
        output gradient and the other operand are independent mean-zero programs) its CLT fluctuation sqrt(n) x rms, a
        random variable of the limit (the particles' sum scaled by sqrt(base / V) is the same Gaussian in law)."""
        coef, power = self.layout.sum_factor(_broadcast_dims(node.axes, inp.axes))
        parity = par_mul(par_g, par_other)
        if power == 0:
            out.add_term(exponent, array, parity)
        elif odd_product(par_g, par_other):
            out.add_term(exponent + Fraction(power, 2), array * math.sqrt(coef), par_generic(parity))
        else:
            out.add_term(exponent + power, array * coef, parity)

    def smooth(self, fn, inputs: list[Node], degrees: list, axes: tuple, shift=0, odd: bool = False,
               name: str = "", linear: int | None = None) -> Node:
        """A smooth (or positively homogeneous) nonlinear map, expanded in the width (`series.smooth`); ``linear``:
        the input fn is linear in (parities)."""
        likes = [x.zeros(self.dtype) for x in inputs]
        value = series_smooth(fn, [x.value for x in inputs], degrees, shift=shift, odd=odd, like=likes, linear=linear)
        shape = tuple(fn(*likes).shape)
        node = Node(value, axes, shape, name)
        bases = base_points([x.value for x in inputs], degrees)
        arrays = [t.coef if t is not None else z for (_, t), z in zip(bases, likes)]
        pars = [t.parity if t is not None else {} for _, t in bases]
        out_e = Fraction(shift) + sum((Fraction(d) * b for (b, _), d in zip(bases, degrees) if d is not None),
                                      Fraction(0))
        if linear is None:
            jac_pars = [par_even(pars[0]) if (odd and len(inputs) == 1) else par_generic(*pars)] * len(inputs)
        else:       # d fn / d (the linear input) has no part in it; the others' derivatives are linear in it
            rest = par_generic(*(p for j, p in enumerate(pars) if j != linear))
            jac_pars = [rest if i == linear else par_mul(pars[linear], rest) for i in range(len(inputs))]

        def vjp(g: Series):
            _, back = torch.func.vjp(fn, *arrays)
            outs = [Series() for _ in inputs]
            for eg, tg in g.terms.items():
                for i, gi in enumerate(back(tg.coef)):
                    outs[i].add_term(eg + out_e - bases[i][0], gi, par_mul(tg.parity, jac_pars[i]))
            return [self._rescale_broadcast(o.prune(), node, x) for o, x in zip(outs, inputs)]
        return self.record(node, list(inputs), vjp)


__all__ = ["Layout", "Node", "Tape", "Saturated", "Scalar", "Series", "Term", "WINDOW"]
