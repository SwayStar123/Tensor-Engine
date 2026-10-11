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
from .nulltest import Resolution
from .claim_bridge import sum_power
from ..graph import Dim, Graph
from ..provenance import OWN


# Orders kept below a gradient's leading one: the updates read only the leading order of a gradient (the module docstring),
# and each kept order is one more vector every Gaussian matrix on the way back is conditioned on
BACKWARD_WINDOW = Fraction(1, 2)


class Layout:
    """Base and virtual sizes of a graph's dims. ``virtual``: particles per unit of base size of a
    width-growing dim (a virtual width ratio)."""

    def __init__(self, graph: Graph, base: dict, virtual: int):
        self.graph, self.base, self.virtual = graph, dict(base), virtual
        self.sources: dict[str, frozenset[str]] = {}    # parity source -> the growing dims its random entries vary along
        for d in graph.dims.values():
            w = d.size.get("width")
            if w not in (0, 1):
                raise NotImplementedError(f"dim {d.name} grows like width^{w}; only fixed or linear dims are supported")

    @staticmethod
    def grows(d: Dim) -> bool:
        return d.size.get("width") == 1

    def add_source(self, key: str, dims) -> None:
        """Register a random init (a parity source, `provenance.source`) with the dims of its entries."""
        self.sources[key] = frozenset(d.name for d in dims if isinstance(d, Dim) and self.grows(d))

    def along(self, parity: dict, dims) -> dict:
        """The part of ``parity`` that can zero a sum over the particles of ``dims``: the sources whose entries vary
        along one of them. A source not indexed by the summed dims is one draw shared by every particle of the sum (a
        weight of fixed size, or one indexed by other dims, e.g. a value copied along the summed dim by `expand`): a part
        odd under it has a nonzero mean over those particles for the draw, since its flip zeroes only the mean over
        draws. (Unregistered keys are kept.)"""
        names = {d.name for d in dims if isinstance(d, Dim) and self.grows(d)}
        return {k: v for k, v in parity.items()
                if not (self.sources.get(k.removesuffix(OWN)) is not None and not self.sources[k.removesuffix(OWN)] & names)}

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

    def particles(self, dims) -> int:
        """The number of particles a sum over these dims has: the terms of one entry of its gradient."""
        return math.prod(self.vsize(d) for d in dims if isinstance(d, Dim))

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
    def __init__(self, layout: Layout, dtype=torch.float64, fluctuations: bool = True, resolution: Resolution | None = None):
        self.layout, self.dtype, self.fluctuations = layout, dtype, fluctuations
        self.entries: list[_Entry] = []
        self.recording = True
        self.resolution = resolution or Resolution()    # the null tests of the run's law-of-large-numbers sums (`_split_null`)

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
            odd = [(c, p) for c, p in t.parts() if odd_product(self.layout.along(p, dims), {})]
            even = [(c * coef, p) for c, p in t.parts() if not odd_product(self.layout.along(p, dims), {})]
            if odd:       # one Gaussian: the particles' sum of every odd part (their joint sample)
                total = sum((c for c, _ in odd[1:]), odd[0][0])
                out.add_term(e + sum_power(power, zero_mean=True), total * math.sqrt(coef), {})
            if even:
                out.add_parts(e + sum_power(power, zero_mean=False), even)
        return out.prune()

    def _summed_map(self, g: Series, mapfn, dims, name: str = "") -> Series:
        """``_summed`` of ``g`` under the linear map ``mapfn`` that sums coordinates (an unbroadcast, the transpose of a
        copy): the summed squares (``mapfn`` of the squared entries, which a map with 0/1 entries sums) give each even
        order's standard error for `_split_null`."""
        coef, power = self.layout.sum_factor(dims)
        if power == 0 and coef == 1.0:
            return g.map(mapfn)
        out = Series()
        for e, t in g.terms.items():
            odd = [(mapfn(c), p) for c, p in t.parts() if odd_product(self.layout.along(p, dims), {})]
            if odd:
                total = sum((c for c, _ in odd[1:]), odd[0][0])
                out.add_term(e + sum_power(power, zero_mean=True), total * math.sqrt(coef), {})
            for c, p in t.parts():
                if not odd_product(self.layout.along(p, dims), {}):
                    self._split_null(out, e, mapfn(c), mapfn(c * c), coef, power, p, name, self.layout.particles(dims))
        return out.prune()

    # ----- primitives -----------------------------------------------------------------------
    def add(self, a: Node, b: Node, name: str = "") -> Node:
        shape = torch.broadcast_shapes(a.shape, b.shape)
        axes = a.axes if len(a.axes) >= len(b.axes) else b.axes
        out = Series()
        for x in (a.value, b.value):
            for e, t in x.terms.items():
                out.add_parts(e, [(c.expand(shape), p) for c, p in t.parts()])
        node = Node(out.prune(), axes, shape, name)

        def vjp(g: Series):
            return [self._summed_map(g, lambda c: self._unbroadcast(c, a.shape), _broadcast_dims(node.axes, a.axes), a.name),
                    self._summed_map(g, lambda c: self._unbroadcast(c, b.shape), _broadcast_dims(node.axes, b.axes), b.name)]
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
            return [self._summed_map(g, lambda c: back(c)[0], sums, x.name)]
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
        fluctuation = (Fraction(shift) + sum_power(power, zero_mean=True), math.sqrt(coef)) \
            if moment and fixed_output and self.fluctuations else None
        value = series_bilinear(fn, a.value, b.value,
                                shift=Fraction(shift) + sum_power(power, zero_mean=False), rescale=coef,
                                moment=bool(moment),
                                fluctuation=fluctuation, along=lambda p: self.layout.along(p, moment))
        shape = tuple(fn(a.zeros(self.dtype), b.zeros(self.dtype)).shape)
        node = Node(value, axes, shape, name)

        def vjp(g: Series):
            ga, gb = Series(), Series()
            for eg, tg in g.terms.items():
                for eb, tb in b.value.terms.items():
                    for cb, pb in tb.parts():
                        _, back = torch.func.vjp(lambda u: fn(u, cb), a.zeros(self.dtype))
                        _, back2 = torch.func.vjp(lambda u: fn(u, cb * cb), a.zeros(self.dtype))
                        _, back3 = torch.func.vjp(lambda u: fn(u, cb * cb * cb), a.zeros(self.dtype))
                        for cg, pg in tg.parts():
                            self._add_gradient(ga, node, a, eg + eb + shift, back(cg)[0], pg, pb, back2(cg * cg)[0],
                                               back3(cg * cg * cg)[0])
                for ea, ta in a.value.terms.items():
                    for ca, pa in ta.parts():
                        _, back = torch.func.vjp(lambda u: fn(ca, u), b.zeros(self.dtype))
                        _, back2 = torch.func.vjp(lambda u: fn(ca * ca, u), b.zeros(self.dtype))
                        _, back3 = torch.func.vjp(lambda u: fn(ca * ca * ca, u), b.zeros(self.dtype))
                        for cg, pg in tg.parts():
                            self._add_gradient(gb, node, b, eg + ea + shift, back(cg)[0], pg, pa, back2(cg * cg)[0],
                                               back3(cg * cg * cg)[0])
            return [ga.prune(), gb.prune()]
        return self.record(node, [a, b], vjp)

    def _add_gradient(self, out: Series, node: Node, inp: Node, exponent, array: torch.Tensor, par_g: dict,
                      par_other: dict, second: torch.Tensor | None = None, third: torch.Tensor | None = None) -> None:
        """One term of the gradient of ``inp`` (``array``: the vjp summed over every dim the input was broadcast along;
        ``second``: the same sum of the squared terms, for `_split_null`). A growing broadcast dim is a sum over
        n = base r coordinates of products g x other: with an even integrand a law of large numbers, base * mean (one power
        of r per dim); with an odd one (exactly zero mean in the limit: the output gradient and the other operand are
        independent mean-zero programs) its CLT fluctuation sqrt(n) x rms, a random variable of the limit (the particles'
        sum scaled by sqrt(base / V) is the same Gaussian in law)."""
        summed = _broadcast_dims(node.axes, inp.axes)
        coef, power = self.layout.sum_factor(summed)
        parity = par_mul(par_g, par_other)
        if power == 0:
            out.add_term(exponent, array, parity)
        elif odd_product(self.layout.along(parity, summed), {}):
            out.add_term(exponent + sum_power(power, zero_mean=True), array * math.sqrt(coef), {})
        else:
            self._split_null(out, exponent, array, second, coef, power, parity, inp.name,
                             self.layout.particles(_broadcast_dims(node.axes, inp.axes)), third)

    def _split_null(self, out: Series, exponent, array: torch.Tensor, second: torch.Tensor | None, coef: float,
                    power: int, parity: dict, name: str = "", terms: int = 0,
                    third: torch.Tensor | None = None) -> None:
        """A law-of-large-numbers sum (base * mean, r^power) whose mean parity cannot prove zero. Its sample mean over the
        V particles has standard error sqrt(second) (the sum of squares: the sum of V terms of zero mean has exactly that
        spread), so an entry within the threshold z (`nulltest.threshold`) standard errors of zero is *not resolved from a zero-mean
        sum* at this particle count; the Monte Carlo residue of such a sum, scaled by r^power, would otherwise be read as a growing term of the
        limit (a mean exactly zero by an independence parity cannot see, e.g. a gradient against the activation it
        is a function of, E[g x] = sigma^2 E[g'] = O(1/n) by Stein's lemma). Those entries are taken as zero-mean sums,
        their CLT fluctuation (r^(power/2)) kept; the resolution is the stated limitation (`nulltest`: the threshold is
        derived from a family-wise false-alarm rate, the floor reported per tensor ``name`` for sums of ``terms`` particles).
        Entries beyond it are the law of large numbers. ``second`` None: no test (every entry is the LLN)."""
        if second is None:
            out.add_term(exponent + sum_power(power, zero_mean=False), array * coef, parity)
            return
        resolved = self.resolution.resolved(name, array, second, terms, third)
        if bool(resolved.any()):
            out.add_term(exponent + sum_power(power, zero_mean=False), array * resolved * coef, parity)
        if not bool(resolved.all()):
            out.add_term(exponent + sum_power(power, zero_mean=True), array * ~resolved * math.sqrt(coef), {})

    def smooth(self, fn, inputs: list[Node], degrees: list, axes: tuple, shift=0, odd: bool = False,
               name: str = "", linear: int | None = None) -> Node:
        """A smooth (or positively homogeneous) nonlinear map, expanded in the width (`series.smooth`); ``linear``:
        the input fn is linear in (parities)."""
        likes = [x.zeros(self.dtype) for x in inputs]
        value = series_smooth(fn, [x.value for x in inputs], degrees, shift=shift, odd=odd, like=likes, linear=linear)
        shape = tuple(fn(*likes).shape)
        node = Node(value, axes, shape, name)
        bases = base_points([x.value for x in inputs], degrees)
        arrays = [t.coef.contiguous() if t is not None else z for (_, t), z in zip(bases, likes)]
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
                for cg, pg in tg.parts():
                    for i, gi in enumerate(back(cg)):
                        outs[i].add_term(eg + out_e - bases[i][0], gi, par_mul(pg, jac_pars[i]))
            return [self._rescale_broadcast(o.prune(), node, x) for o, x in zip(outs, inputs)]
        return self.record(node, list(inputs), vjp)


__all__ = ["Layout", "Node", "Tape", "Saturated", "Scalar", "Series", "Term", "WINDOW"]
