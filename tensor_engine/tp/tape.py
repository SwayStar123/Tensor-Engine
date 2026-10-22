"""Reverse-mode differentiation of width series, and the layout of the limit's arrays.

Every value is a `Node` holding a `Series` and the axes of its arrays: "B" (batch), "P" (positions;
also the query positions of attention scores), "K" (key positions), or a graph `Dim`. A width-growing
dim (exponent 1 in width) has a *virtual* size (its particles); fixed dims keep their size.

Backward passes use each op's derivative at its leading-order inputs (the Master Theorem limit of
the gradient), applied to every order of the incoming gradient; a normaliser's is its exact derivative at the input's full
series, with the radial moment that makes a weighted sum producing its input exact (`Tape.smooth`'s ``radial``,
`Tape._weighted`). Exponent bookkeeping:
* a sum over a width-growing dim of true size base * r is ``base * mean`` over its particles, one
  more power of r (moments, see `bilinear(..., moment=...)`);
* the derivative of such a sum with respect to one coordinate has no such factor;
* a broadcast over a width-growing dim in the forward pass is such a sum in the backward pass.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import torch

from .series import (Saturated, Scalar, Series, Term, WINDOW, _coord_union, base_points,
                     bilinear as series_bilinear, odd_product, par_even, par_generic, par_mul, smooth as series_smooth)
from .nulltest import Resolution
from .updates import REACH, UNREACHED
from .claim_bridge import sum_power
from ..graph import Dim, Graph
from ..provenance import OWN


CONDITION = 1e-6    # |sum_c w_c| / sum_c |w_c| below which 1 / S amplifies rounding: executed slices (`_weighted`)

# Orders kept below a gradient's leading one: the updates read only the leading order of a gradient (the module docstring),
# and each kept order is one more vector every Gaussian matrix on the way back is conditioned on
BACKWARD_WINDOW = Fraction(1, 2)


def _depends_on(value: torch.Tensor | None, source: torch.Tensor) -> bool:
    """Whether autograd's expression for ``value`` reads the leaf ``source``."""
    stack = [] if value is None or value.grad_fn is None else [value.grad_fn]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if getattr(node, "variable", None) is source:
            return True
        stack.extend(parent for parent, _ in node.next_functions if parent is not None)
    return False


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

    def along(self, parity: dict, coords: dict, dims) -> dict:
        """Odd sources whose current coordinates vary along one of ``dims``."""
        names = {d.name for d in dims if isinstance(d, Dim) and self.grows(d)}
        return {key: sign for key, sign in parity.items() if coords.get(key.removesuffix(OWN), frozenset()) & names}

    def source_along(self, parity: dict, dims) -> dict:
        """Init-source restriction used inside the implicit Gaussian-matrix representation."""
        names = {d.name for d in dims if isinstance(d, Dim) and self.grows(d)}
        return {key: sign for key, sign in parity.items()
                if self.sources.get(key.removesuffix(OWN), names) & names}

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
    """A tape value with its series, physical layout, mask, and accumulated cotangent."""
    __slots__ = ("value", "axes", "shape", "grad", "cov", "rad", "over", "name", "mask")

    def __init__(self, value: Series, axes: tuple, shape: tuple, name: str = "", mask: torch.Tensor | None = None):
        self.value, self.axes, self.shape, self.name, self.mask = value, tuple(axes), tuple(shape), name, mask
        self.clear()

    def clear(self) -> None:
        self.grad: Series | None = None
        self.cov: Series | None = None
        self.rad: list = []
        self.over: tuple | None = None

    def cotangent(self) -> Series | None:
        """The loss gradient (``grad`` + ``cov``)."""
        if self.cov is None:
            return self.grad
        return self.cov if self.grad is None else self.grad + self.cov

    def accept(self, pull: "Pull") -> None:
        """Add what a consumer passed back: its contributions (each flushed against its reference, then the window), and a
        covered part with its radial moment, kept as such if it is over the same axes as the one already held."""
        total = Series()
        for series, reference in pull.terms:
            total = total + (series if reference is None else series.flush(reference))
        if not total.prune(BACKWARD_WINDOW).is_zero:
            self.grad = total if self.grad is None else self.grad + total
        if pull.cov is None or pull.cov.prune(BACKWARD_WINDOW).is_zero:
            return
        if self.over not in (None, pull.over):         # a second normaliser over other axes: its moment is not over ours
            self.grad = pull.cov if self.grad is None else self.grad + pull.cov
            return
        self.cov = pull.cov if self.cov is None else self.cov + pull.cov
        self.rad = self.rad + pull.rad
        self.over = pull.over

    def zeros(self, dtype) -> torch.Tensor:
        return torch.zeros(self.shape, dtype=dtype)

    def __repr__(self) -> str:
        return f"Node({self.name}: {self.value})"


@dataclass
class Pull:
    """What a backward step passes to one input: ``terms`` (series, flush reference: the scale of the cotangent it was
    computed from, `Series.flush`; None for an exact closed form, never flushed) and a covered part (`Node`)."""
    terms: list
    cov: Series | None = None
    rad: list = field(default_factory=list)
    over: tuple | None = None


@dataclass
class _Entry:
    out: Node
    inputs: list
    vjp: object
    exact: bool = False         # vjp reads the output node (its covered part) and returns `Pull`s


def _scale(g: Series) -> float:
    """The scale of a series' leading order (lower ones may be huge): the reference of `Series.flush`."""
    return float(g.terms[g.lead].coef.abs().max())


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

    def record(self, out: Node, inputs: list, vjp, exact: bool = False) -> Node:
        if self.recording:
            self.entries.append(_Entry(out, inputs, vjp, exact))
        return out

    def clear(self) -> None:
        self.entries = []

    def backward(self, seeds: list[tuple[Node, Series]]) -> None:
        for node, g in seeds:
            node.accept(Pull([(g, None)]))
        for entry in reversed(self.entries):
            g = entry.out.cotangent()
            if g is None or g.is_zero:
                continue
            if entry.exact:
                pulls = entry.vjp(entry.out)
            else:
                reference = _scale(g)
                pulls = [None if gi is None else Pull([(gi, reference)]) for gi in entry.vjp(g)]
            for node, pull in zip(entry.inputs, pulls):
                if node is not None and pull is not None:
                    node.accept(pull)

    # ----- helpers --------------------------------------------------------------------------
    def _unbroadcast(self, g: torch.Tensor, shape: tuple) -> torch.Tensor:
        while g.dim() > len(shape):
            g = g.sum(0)
        for i, s in enumerate(shape):
            if s == 1 and g.shape[i] != 1:
                g = g.sum(i, keepdim=True)
        return g

    def _along(self, parity: dict, coords: dict, dims) -> dict:
        if isinstance(self.layout, Layout):
            return self.layout.along(parity, coords, dims)
        return self.layout.along(parity, dims)

    def _sum_scale(self, parity: dict, coords: dict, dims) -> tuple[Fraction, float]:
        """Exponent and coefficient for independent (CLT) and coherent (LLN) summed axes."""
        independent = [d for d in dims if odd_product(self._along(parity, coords, (d,)), {})]
        coherent = [d for d in dims if d not in independent]
        clt_coef, clt_power = self.layout.sum_factor(independent) if independent else (1.0, 0)
        lln_coef, lln_power = self.layout.sum_factor(coherent) if coherent else (1.0, 0)
        return sum_power(clt_power, zero_mean=True) + sum_power(lln_power, zero_mean=False), \
            math.sqrt(clt_coef) * lln_coef

    def _coordinate_action(self, mapping: dict, source_axes, target_axes, name: str) -> dict[str, str | None]:
        source = {d.name for d in source_axes if isinstance(d, Dim) and self.layout.grows(d)}
        target = {d.name for d in target_axes if isinstance(d, Dim) and self.layout.grows(d)}
        action = {getattr(key, "name", key): getattr(value, "name", value) if value is not None else None
                  for key, value in mapping.items()}
        if set(action) != source:
            raise NotImplementedError(
                f"{name}: coordinate action must declare axes {sorted(source)}, got {sorted(action)}")
        invalid = {value for value in action.values() if value is not None and value not in target}
        if invalid:
            raise NotImplementedError(
                f"{name}: coordinate action targets {sorted(invalid)} outside axes {sorted(target)}")
        live = [value for value in action.values() if value is not None]
        if len(live) != len(set(live)):
            raise NotImplementedError(f"{name}: coordinate action has duplicate targets {sorted(live)}")
        return action

    def identity_action(self, source_axes, target_axes) -> dict[str, str | None]:
        """Declare preservation of same-named growing axes and explicit dropping of the rest."""
        targets = {d.name for d in target_axes if isinstance(d, Dim) and self.layout.grows(d)}
        return {d.name: d.name if d.name in targets else None
                for d in source_axes if isinstance(d, Dim) and self.layout.grows(d)}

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
        removed = {d.name for d in dims if isinstance(d, Dim)}
        for e, t in gs.terms.items():
            odd = [(c, p, d) for c, p, d in t.full_parts()
                   if odd_product(self._along(p, d, dims), {})]
            even = [(c * coef, p, {k: frozenset(v) - removed for k, v in d.items()})
                    for c, p, d in t.full_parts()
                    if not odd_product(self._along(p, d, dims), {})]
            for c, p, deps in odd:
                exponent, coefficient = self._sum_scale(p, deps, dims)
                out.add_term(e + exponent, c * coefficient, p,
                             {k: frozenset(v) - removed for k, v in deps.items()})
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
            odd = [(mapfn(c), p, d) for c, p, d in t.full_parts()
                   if odd_product(self._along(p, d, dims), {})]
            if odd:
                removed = {d.name for d in dims if isinstance(d, Dim)}
                for c, p, deps in odd:
                    exponent, coefficient = self._sum_scale(p, deps, dims)
                    out.add_term(e + exponent, c * coefficient, p,
                                 {k: frozenset(v) - removed for k, v in deps.items()})
            for c, p, d in t.full_parts():
                if not odd_product(self._along(p, d, dims), {}):
                    remaining = {k: frozenset(v) - {x.name for x in dims if isinstance(x, Dim)}
                                 for k, v in d.items()}
                    self._split_null(out, e, mapfn(c), mapfn(c * c), coef, power, p, name,
                                     self.layout.particles(dims), remaining)
        return out.prune()

    # ----- primitives -----------------------------------------------------------------------
    def add(self, a: Node, b: Node, name: str = "") -> Node:
        shape = torch.broadcast_shapes(a.shape, b.shape)
        axes = a.axes if len(a.axes) >= len(b.axes) else b.axes
        out = Series()
        for x in (a.value, b.value):
            for e, t in x.terms.items():
                out.add_parts(e, [(c.expand(shape), p, d) for c, p, d in t.full_parts()])
        out_axes = {d.name for d in axes if isinstance(d, Dim)}
        node = Node(out.prune().restrict_coords(out_axes), axes, shape, name)

        def vjp(g: Series):
            return [self._summed_map(g, lambda c: self._unbroadcast(c, a.shape), _broadcast_dims(node.axes, a.axes), a.name),
                    self._summed_map(g, lambda c: self._unbroadcast(c, b.shape), _broadcast_dims(node.axes, b.axes), b.name)]
        return self.record(node, [a, b], vjp)

    def scale(self, x: Node, s: Scalar, name: str = "") -> Node:
        node = Node(x.value.times(s), x.axes, x.shape, name)

        def vjp(out: Node):     # x . g is unchanged: s x . g / s (a covered part stays covered)
            plain = [] if out.grad is None else [(out.grad.times(s), _scale(out.cotangent()))]
            if out.cov is None:
                return [Pull(plain)]
            return [Pull(plain, out.cov.times(s), out.rad, out.over)]
        return self.record(node, [x], vjp, exact=True)

    def linear_map(self, x: Node, fn, axes: tuple, name: str = "", *, forward_map: dict | None = None,
                   transpose_map: dict | None = None, sums: tuple = (), reduces: tuple = ()) -> Node:
        """Apply a fixed linear map with its forward and transpose coordinate actions.

        Each action maps input axis names to output axis names; ``None`` explicitly drops a reduced or copied
        coordinate. The transpose action is declared separately because copying and reduction interchange.
        """
        shape = tuple(fn(x.zeros(self.dtype)).shape)
        if len(shape) != len(axes):
            raise NotImplementedError(f"{name}: TP physical rank {len(shape)} does not match axes {axes}")
        if forward_map is None or transpose_map is None:
            raise NotImplementedError(
                f"{name or 'linear_map'}: forward and transpose coordinate actions must be declared")
        forward = self._coordinate_action(forward_map, x.axes, axes, name or "linear_map forward")
        transpose = self._coordinate_action(transpose_map, axes, x.axes, name or "linear_map transpose")
        out = self._summed_map(x.value, fn, reduces, name).map_coords(forward)
        node = Node(out, axes, shape, name)

        def vjp(g: Series):
            _, back = torch.func.vjp(fn, x.zeros(self.dtype))
            return [self._summed_map(g, lambda c: back(c)[0], sums, x.name).map_coords(transpose)]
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
            forward = {d.name: d.name if d in axes else None for d in x.axes
                       if isinstance(d, Dim) and self.layout.grows(d)}
            transpose = {d.name: d.name if d in x.axes else None for d in axes
                         if isinstance(d, Dim) and self.layout.grows(d)}
            part = self.linear_map(x, place, axes, forward_map=forward, transpose_map=transpose)
            out = part if out is None else self.add(out, part)
            start += x.shape[dim]
        out.name = name
        return out

    def bilinear(self, fn, a: Node, b: Node, axes: tuple, moment: tuple = (), shift=0, name: str = "",
                 weighted: int | None = None) -> Node:
        """``fn(A, B)`` bilinear. ``moment``: the growing dims fn sums over (an inner product): the true
        sum is base * mean (one power of r each); odd integrands vanish exactly in the LLN limit, and each output
        coordinate's CLT fluctuation (a random variable of the limit, `series.bilinear`) is kept instead. ``weighted``: fn
        is the weighted sum sum_c w_c v_c with that operand the weights, over its dims the output lacks (none: one
        weight per output entry), broadcast along the rest (`_weighted`)."""
        coef, power = self.layout.sum_factor(moment)
        fluctuation = (lambda parity, coords: (Fraction(shift) + self._sum_scale(parity, coords, moment)[0],
                                                self._sum_scale(parity, coords, moment)[1])) \
            if moment and self.fluctuations else None
        value = series_bilinear(fn, a.value, b.value,
                                shift=Fraction(shift) + sum_power(power, zero_mean=False), rescale=coef,
                                moment=bool(moment), output_axes={d.name for d in axes if isinstance(d, Dim)},
                                fluctuation=fluctuation, along=lambda p, d: self._along(p, d, moment),
                                name=name or "bilinear",
                                )
        shape = tuple(fn(a.zeros(self.dtype), b.zeros(self.dtype)).shape)
        node = Node(value, axes, shape, name)
        operands = (a, b)

        def pull(i: int, g: Series, other: Series | None = None) -> Series:
            """The gradient of operand i from the cotangent g (the other operand's value: ``other``, default its own)."""
            inp, other = operands[i], operands[1 - i].value if other is None else other
            out = Series()
            for eo, to in other.terms.items():
                for co, po, do in to.full_parts():
                    def at(u, c):
                        return fn(u, c) if i == 0 else fn(c, u)
                    _, back = torch.func.vjp(lambda u: at(u, co), inp.zeros(self.dtype))
                    _, back2 = torch.func.vjp(lambda u: at(u, co * co), inp.zeros(self.dtype))
                    for eg, tg in g.terms.items():
                        for cg, pg, dg in tg.full_parts():
                            self._add_gradient(out, node, inp, eg + eo + shift, back(cg)[0], pg, po,
                                               back2(cg * cg)[0], dg, do)
            return out.prune()

        if weighted is None:
            return self.record(node, [a, b], lambda g: [pull(0, g), pull(1, g)])

        def vjp(out: Node):
            g = out.cotangent()
            exact = None if out.cov is None else self._weighted(fn, out, operands, weighted, pull)
            return [exact if i == weighted and exact is not None else Pull([(pull(i, g), _scale(g))]) for i in range(2)]
        return self.record(node, [a, b], vjp, exact=True)

    def _weighted(self, fn, out: Node, operands: tuple, k: int, pull) -> Pull | None:
        """The gradient of the weights w (operand k) of out = sum_c w_c v_c when out carries a covered part G with its
        radial moment R = sum_D out . G (`Node`), D the covered axes, along which w is broadcast: since out = S x (mean_w v),
        S = sum_c w_c, pointwise in the other axes,

            sum_D G . v_c = sum_t (w_t / S) sum_D G . (v_c - v_t) + R / S,

        Use the radial identity on well-conditioned slices; evaluate other slices normally. None when the covered axes
        are not all ones w is broadcast along."""
        w, v = operands[k], operands[1 - k]
        covered = [out.axes[i] for i in out.over]
        if any(d in w.axes for d in covered):
            return None
        summed = [d for d in w.axes if isinstance(d, Dim) and d not in out.axes]      # the weighted dims c
        if summed and (any(a not in v.axes for a in w.axes) or any(w.axes.count(d) > 1 or v.axes.count(d) > 1
                                                                  for d in summed)):      # (values not matched by dim)
            return None
        on_w, on_v = [w.axes.index(d) for d in summed], [v.axes.index(d) for d in summed]

        def total(c):           # S in the output's layout
            ones = torch.ones(v.shape, dtype=self.dtype)
            return fn(c, ones) if k == 0 else fn(ones, c)
        if w.value.is_zero:
            return None
        lead = w.value.terms[w.value.lead].coef          # S's leading order is w's where conditioned
        good = total(lead).abs() > CONDITION * total(lead.abs())
        if not bool(good.any()):
            return None
        s_out = w.value.map(total)
        cov_good, cov_bad = out.cov.map(lambda c: c * good), out.cov.map(lambda c: c * ~good)
        executed = cov_bad if out.grad is None else out.grad + cov_bad
        terms = [] if executed.is_zero else [(pull(k, executed), _scale(executed))]
        if summed and not cov_good.is_zero:
            share = series_smooth(lambda c: _ratio(c, c.sum(on_w, keepdim=True)), [w.value], [0])
            deviation = Series()            # v_c - mean_w v as sum_t (w_t / S)(v_c - v_t): copies exactly zero
            for t in itertools.product(*(range(w.shape[i]) for i in on_w)):
                deviation = deviation + series_bilinear(lambda a, b: _into(a, w.axes, v.axes, b.shape) * b,
                                                        share.map(lambda c, t=t: _at(c, on_w, t)),
                                                        v.value.map(lambda c, t=t: c - _at(c, on_v, t)))
            terms.append((pull(k, cov_good, deviation), _scale(out.cov)))
        rad = sum((moment() for moment in out.rad), Series())
        if not rad.is_zero:
            def first(c):           # (R and S are constant along the covered axes)
                return _at(c, out.over, (0,) * len(out.over))
            moment = series_smooth(_ratio, [rad.map(lambda c: c * first(good)), s_out.map(first)], [1, -1], linear=0)
            dropped = [d for d in out.axes if d not in w.axes and d not in covered]
            radial = self._summed_map(moment, lambda c: _into(c, out.axes, w.axes, w.shape), dropped, w.name)
            _report_unreached(radial, sum((series for series, _ in terms), Series()))
            terms.append((radial, None))
        return Pull(terms)

    def _add_gradient(self, out: Series, node: Node, inp: Node, exponent, array: torch.Tensor, par_g: dict,
                      par_other: dict, second: torch.Tensor | None = None, coords_g=None, coords_other=None) -> None:
        """One term of the gradient of ``inp`` (``array``: the vjp summed over every dim the input was broadcast along;
        ``second``: the same sum of the squared terms, for `_split_null`), a sum over those dims (`_add_sum`)."""
        self._add_sum(out, exponent, array, par_mul(par_g, par_other), _broadcast_dims(node.axes, inp.axes), second,
                      inp.name, _coord_union(coords_g or {}, coords_other or {}))

    def _add_sum(self, out: Series, exponent, array: torch.Tensor, parity: dict, summed, second: torch.Tensor | None,
                 name: str, coords=None) -> None:
        """A sum over the particles of ``summed`` (``array``; ``second`` the sum of the squared terms) as the true sum. A
        growing dim is a sum over n = base r coordinates of products: with an even integrand a law of large numbers,
        base * mean (one power of r per dim); with an odd one (exactly zero mean in the limit: independent mean-zero
        programs) its CLT fluctuation sqrt(n) x rms, a random variable of the limit (the particles' sum scaled by
        sqrt(base / V) is the same Gaussian in law)."""
        coef, power = self.layout.sum_factor(summed)
        coords = coords or {}
        remaining = {k: frozenset(v) - {d.name for d in summed if isinstance(d, Dim)} for k, v in coords.items()}
        if power == 0:
            out.add_term(exponent, array, parity, remaining)
        elif odd_product(self._along(parity, coords, summed), {}):
            delta, coefficient = self._sum_scale(parity, coords, summed)
            out.add_term(exponent + delta, array * coefficient, parity, remaining)
        else:
            self._split_null(out, exponent, array, second, coef, power, parity, name,
                             self.layout.particles(summed), remaining)

    def _split_null(self, out: Series, exponent, array: torch.Tensor, second: torch.Tensor | None, coef: float,
                    power: int, parity: dict, name: str = "", terms: int = 0, coords=None) -> None:
        """A law-of-large-numbers sum (base * mean, r^power) whose mean parity cannot prove zero, nor an exact fact
        remove (`_weighted`). Its sample mean over the V particles has standard error sqrt(second) (the sum of squares: the
        sum of V terms of zero mean has exactly that spread), so an entry within the threshold z (`nulltest.threshold`)
        standard errors of zero is *not resolved from a zero-mean sum* at this particle count; the Monte Carlo residue of
        such a sum, scaled by r^power, would otherwise be read as a growing term of the limit (e.g. Stein's
        E[g x] = sigma^2 E[g'] for a gradient against the activation it is a function of). Those entries are taken as
        zero-mean sums, their CLT fluctuation (r^(power/2)) kept; the resolution is the stated limitation (`nulltest`: the
        threshold is derived from a family-wise false-alarm rate, the floor reported per tensor ``name`` for sums of
        ``terms`` particles). Entries beyond it are the law of large numbers. ``second`` None: no test (every entry is the
        LLN)."""
        if second is None:
            out.add_term(exponent + sum_power(power, zero_mean=False), array * coef, parity, coords)
            return
        resolved = self.resolution.resolved(name, array, second, terms)
        if bool(resolved.any()):
            out.add_term(exponent + sum_power(power, zero_mean=False), array * resolved * coef, parity, coords)
        if not bool(resolved.all()):
            out.add_term(exponent + sum_power(power, zero_mean=True), array * ~resolved * math.sqrt(coef), parity, coords)

    def smooth(self, fn, inputs: list[Node], degrees: list, axes: tuple, shift=0, odd: bool = False,
               name: str = "", linear: int | None = None, radial: tuple | None = None) -> Node:
        """A smooth (or positively homogeneous) nonlinear map, expanded in the width (`series.smooth`); ``linear``:
        the input fn is linear in (parities). ``radial`` = (share, over): fn normalises its single input x over the
        array axes ``over``, f(x) = x / sqrt(ms(x) + eps) (a fixed gain or centring aside), and share(x) = eps / (ms + eps)
        (kept along ``over``) is its closed form of x . J^T g = share(x) f(x) . g (`_radial`)."""
        likes = [x.zeros(self.dtype) for x in inputs]
        value = series_smooth(fn, [x.value for x in inputs], degrees, shift=shift, odd=odd, like=likes, linear=linear,
                              all_orders=radial is not None)
        value = value.restrict_coords({d.name for d in axes if isinstance(d, Dim)})
        shape = tuple(fn(*likes).shape)
        node = Node(value, axes, shape, name)
        if radial is not None and shift != 0:
            raise ValueError(f"{name}: a normaliser's radial identity is for an unshifted map")
        if radial is not None and self._radial_holds(inputs[0], radial[0]):
            return self.record(node, list(inputs), lambda out: self._radial(fn, inputs[0], out, *radial), exact=True)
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
                for cg, pg, dg in tg.full_parts():
                    tracked = [a.detach().requires_grad_() for a in arrays]
                    image = fn(*tracked)
                    jacobian_actions = (torch.autograd.grad(image, tracked, cg, create_graph=True, allow_unused=True)
                                        if image.requires_grad else (None,) * len(tracked))
                    for i, gi in enumerate(back(cg)):
                        base_coords = {}
                        for j, (_, term) in enumerate(bases):
                            if term is None or not _depends_on(jacobian_actions[i], tracked[j]):
                                continue
                            for _, _, deps in term.full_parts():
                                base_coords = _coord_union(base_coords, deps)
                        outs[i].add_term(eg + out_e - bases[i][0], gi, par_mul(pg, jac_pars[i]),
                                         _coord_union(dg, base_coords))
            return [self._rescale_broadcast(o.prune(), node, x) for o, x in zip(outs, inputs)]
        return self.record(node, list(inputs), vjp)

    @staticmethod
    def _radial_holds(x: Node, share) -> bool:
        """Whether the normaliser's series is the exact one: its input of order 0 (its eps compared with the true scale, not
        a coefficient's) with no slice whose leading order vanishes (zero slices, where eps is the scale)."""
        return x.value.lead == 0 and bool((share(x.value.terms[x.value.lead].coef) < 1).all())

    def _radial(self, fn, x: Node, out: Node, share, over: tuple) -> list:
        """The input gradient of a normaliser: J(x)^T g expanded at x's full series (every order, not only the leading
        one; even in x, linear in g), passed back as covered with its radial moment R = share(x) sum_over f(x) . g, both
        closed forms of the executed map (eps included); R, a moment of its own, is computed only if read."""
        g = out.cotangent()
        parts = [(e, c, p, d) for e, t in g.terms.items() for c, p, d in t.full_parts()]

        def back(xs, gs):
            return torch.func.vjp(fn, xs)[1](gs)[0]
        # every (order, part) of g at once: the expansion in x is shared, g enters linearly (its parity a factor)
        stacked = Series.of(torch.stack([c for _, c, _, _ in parts]))
        batch = series_smooth(torch.func.vmap(back, in_dims=(None, 0)), [x.value, stacked], [None, 1], linear=1, even=0,
                              all_orders=True)
        cov = Series()
        for i, (e, _, p, input_coords) in enumerate(parts):
            for delta, t in batch.terms.items():
                cov.add_parts(e + delta, [(c[i], par_mul(q, p), _coord_union(deps, input_coords))
                                      for c, q, deps in t.full_parts()])

        def radial() -> Series:
            rho = series_smooth(share, [x.value], [None], even=0, all_orders=True)
            if rho.is_zero:
                return rho
            moment, dims = Series(), [out.axes[i] for i in over]
            for ef, tf in out.value.terms.items():
                for cf, pf, df in tf.full_parts():
                    for eg, tg in g.terms.items():
                        for cg, pg, dg in tg.full_parts():
                            self._add_sum(moment, ef + eg, (cf * cg).sum(over, keepdim=True), par_mul(pf, pg), dims,
                                          (cf * cf * cg * cg).sum(over, keepdim=True), x.name,
                                          _coord_union(df, dg))
            return series_bilinear(lambda r, m: r * m, rho, moment.prune())
        return [Pull([], cov.flush(_scale(g)).prune(), [radial], over)]


def _report_unreached(radial: Series, rest: Series) -> None:
    """Report when a radial term overtakes the other terms only beyond the diagnostic reach."""
    if radial.is_zero:
        return
    if rest.is_zero or radial.lead <= rest.lead:
        return
    ratio = rest.terms[rest.lead].coef.pow(2).mean().sqrt() / radial.terms[radial.lead].coef.pow(2).mean().sqrt()
    crossover = float(ratio) ** (1 / float(radial.lead - rest.lead))
    if crossover > REACH:
        UNREACHED.append(crossover)


def _ratio(r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """r / s, 0 where s is (zero slices are read on the executed path)."""
    return torch.where(s != 0, r / torch.where(s != 0, s, torch.ones_like(s)), torch.zeros_like(r))


def _at(c: torch.Tensor, axes, index) -> torch.Tensor:
    """The entries of c at ``index`` along ``axes``, kept as size-1 axes."""
    for axis, i in zip(axes, index):
        c = c.narrow(axis, i, 1)
    return c


def _into(c: torch.Tensor, axes: tuple, to: tuple, shape: tuple) -> torch.Tensor:
    """c (laid out along ``axes``) summed over the axes ``to`` lacks, laid out along ``to`` and broadcast to ``shape``."""
    kept = [a for a in axes if a in to]
    c = c.sum([i for i, a in enumerate(axes) if a not in to]) if len(kept) < len(axes) else c
    c = c.permute([kept.index(a) for a in to if a in kept])
    for i, a in enumerate(to):
        if a not in kept:
            c = c.unsqueeze(i)
    return c.expand(shape)


__all__ = ["Layout", "Node", "Tape", "Saturated", "Scalar", "Series", "Term", "WINDOW"]
