"""Width series: the value of a tensor in the infinite-width limit, order by order in the width ratio.

A tensor of a width-n network is ``sum_k r^e_k Z_k``: r is the width ratio (as in `torch_model.Shape`,
n = base * r), the e_k are exact rational exponents, and each Z_k is the limiting per-coordinate
random variable of that order, sampled by Monte Carlo over "particles" (coordinates of a virtual
width). Fixed-size tensors (logits, attention scores over fixed heads) are deterministic in the limit
and use the same representation without particles.

Orders: the leading term is the limit after dividing by r^lead; lower terms are kept down to
``WINDOW`` below the leading order (enough to see a change that is up to r^-1 smaller than the
value). Smooth nonlinear maps normally expand to second order around their base point; callers that
need every represented order request all contributing Taylor combinations. Fluctuation (CLT) corrections of nonzero
moments, relative size r^-1/2, are not represented. A moment whose LLN
limit is structurally zero instead *is* its fluctuation, one Gaussian variable per output coordinate whether that
output dimension is fixed or growing (`bilinear`, ``fluctuation``; `LimitModel(fluctuations=False)` drops it again).

Parity (Tensor Programs bookkeeping, used to find exact zeros): every init random object (a Gaussian
matrix, a set of initial vectors) is a *source*; flipping its sign is a symmetry of the init
distribution. Each term records, per source, whether it is odd (-1) or of mixed parity (0) under that
flip; absent means even. A moment E[a b] whose integrand is odd under some source is exactly zero
(the Monte Carlo estimate would only be noise), so it is dropped structurally.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import torch

WINDOW = Fraction(1)
MAX_PARTS = 6         # parts of different parity kept apart in one order (`Term.of`)
MAX_TAYLOR_DEGREE = 8


def _coord_union(*maps) -> dict:
    out = {}
    for mapping in maps:
        for key, axes in mapping.items():
            out[key] = out.get(key, frozenset()) | frozenset(axes)
    return out


def _coord_restrict(coords, axes) -> dict:
    if axes is None:
        return {key: frozenset(values) for key, values in coords.items()}
    axes = frozenset(axes)
    return {key: values & axes for key, values in coords.items() if values & axes}


# ----- parity (shared with the symbolic bookkeeping) ---------------------------------------------

from ..provenance import (OWN, without_own, odd_product, par_even, par_generic, par_merge, par_mul, source,  # noqa: E402,F401
                          zdot_parity)


# ----- terms and series -------------------------------------------------------------------------

@dataclass
class Term:
    """One order's coefficient, ``coef``, with its source parity and coordinate-dependence map (``coords``), and
    the parity of the whole (``parity``: the conservative merge of the
    components', mixed wherever they differ) and, when the order is a sum of parts of different parity, those
    ``comps`` as ((coef, parity), ...), one per distinct parity, summing to ``coef``. A moment sums products of
    components, so the exact zeros of each part survive a sum of parts odd under different sources
    (g = g_U + g_W with g_U odd in U and g_W odd in W: E[g x] = E[g_U x] + E[g_W x] = 0, where the merged parity
    "mixed in U and W" would sample it). A term that is the same random variable as at init plus a change is such a sum
    (`mark_init`)."""
    coef: torch.Tensor
    parity: dict
    coords: dict = None
    comps: tuple | None = None

    def full_parts(self) -> list[tuple[torch.Tensor, dict, dict]]:
        return list(self.comps) if self.comps else [(self.coef, self.parity, dict(self.coords or {}))]

    def parts(self) -> list[tuple[torch.Tensor, dict]]:
        return [(coef, parity) for coef, parity, _ in self.full_parts()]

    @staticmethod
    def of(parts: list[tuple[torch.Tensor, dict]]) -> "Term":
        """The term that is the sum of these (coef, parity) parts, parts of equal parity added together. At most
        ``MAX_PARTS`` parts are kept: beyond that the two weakest (smallest RMS) are merged, their parity the conservative
        merge, so the exact zeros of the strongest parts survive and the exactness lost is bounded by the weakest parts'
        share of the term (a Monte Carlo residue of at most that share)."""
        merged: dict = {}
        normalized = [(part[0], part[1], part[2] if len(part) == 3 else {}) for part in parts]
        for c, p, coords in normalized:
            coords = {k: frozenset(v) for k, v in coords.items()}
            key = (frozenset(p.items()), frozenset(coords.items()))
            merged[key] = (merged[key][0] + c, merged[key][1], coords) if key in merged else (c, dict(p), coords)
        comps = list(merged.values())
        while len(comps) > MAX_PARTS:
            comps.sort(key=lambda cp: float(cp[0].detach().abs().max()))
            (c1, p1, d1), (c2, p2, d2) = comps[0], comps[1]
            comps = [(c1 + c2, par_merge(p1, p2), _coord_union(d1, d2))] + comps[2:]
        if len(comps) == 1:
            return Term(*comps[0])
        total, parity, coords = comps[0]
        for c, p, deps in comps[1:]:
            total, parity = total + c, par_merge(parity, p)
            coords = _coord_union(coords, deps)
        return Term(total, parity, coords, tuple(comps))

    def mapped(self, fn) -> "Term":
        """The term under a linear map of its coefficient (every component)."""
        if not self.comps:
            return Term(fn(self.coef), self.parity, dict(self.coords or {}))
        return Term.of([(fn(c), p, coords) for c, p, coords in self.comps])

    def __repr__(self) -> str:
        rms = self.coef.double().pow(2).mean().sqrt().item() if self.coef.numel() else 0.0
        return f"Term(rms={rms:.4g}, shape={tuple(self.coef.shape)}, parity={self.parity})"


class Series:
    """``sum_e r^e coef_e`` with exact exponents e; a missing order is exactly zero."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict | None = None):
        self.terms: dict[Fraction, Term] = dict(terms or {})

    @staticmethod
    def of(coef: torch.Tensor, exp=0, parity: dict | None = None, coords=None) -> "Series":
        return Series({Fraction(exp): Term(coef, dict(parity or {}), dict(coords or {}))})

    @property
    def lead(self) -> Fraction | None:
        return max(self.terms) if self.terms else None

    @property
    def is_zero(self) -> bool:
        return not self.terms

    def coef(self, e) -> torch.Tensor | None:
        t = self.terms.get(Fraction(e))
        return None if t is None else t.coef

    def leading(self) -> "Series":
        return Series({self.lead: self.terms[self.lead]}) if self.terms else Series()

    def items(self):
        return sorted(self.terms.items(), key=lambda kv: -kv[0])

    def add_term(self, e, coef: torch.Tensor, parity: dict, coords=None) -> None:
        self.add_parts(e, [(coef, parity, dict(coords or {}))])

    def add_parts(self, e, parts: list) -> None:
        """Add ``parts`` ((coef, parity) each) to order ``e``; parts of equal parity merge, the others stay apart."""
        e = Fraction(e)
        parts = [(part[0], part[1], part[2] if len(part) == 3 else {}) for part in parts]
        existing = self.terms[e].full_parts() if e in self.terms else []
        if not existing and len(parts) == 1:
            self.terms[e] = Term(parts[0][0], dict(parts[0][1]), dict(parts[0][2]))
        else:
            self.terms[e] = Term.of(existing + list(parts))

    def __add__(self, other: "Series") -> "Series":
        out = Series(self.terms)
        for e, t in other.terms.items():
            out.add_parts(e, t.full_parts())
        return out.prune()

    def __neg__(self) -> "Series":
        return Series({e: t.mapped(lambda c: -c) for e, t in self.terms.items()})

    def __sub__(self, other: "Series") -> "Series":
        return self + (-other)

    def scale(self, c: float, e=0) -> "Series":
        """Multiply by the deterministic scalar c * r^e."""
        e = Fraction(e)
        if c == 0:
            return Series()
        return Series({k + e: t.mapped(lambda x: x * c) for k, t in self.terms.items()})

    def times(self, s: "Scalar") -> "Series":
        return self.scale(s.coef, s.exp)

    def map(self, fn) -> "Series":
        """Apply a linear map to every order (parity unchanged)."""
        return Series({e: t.mapped(fn) for e, t in self.terms.items()}).prune()

    def restrict_coords(self, axes) -> "Series":
        """Keep only coordinate-dependence axes present in the mapped value."""
        axes = frozenset(axes)
        return Series({e: Term.of([(c, p, _coord_restrict(d, axes)) for c, p, d in t.full_parts()])
                       for e, t in self.terms.items()})

    def map_coords(self, axis_map: dict[str, str | None]) -> "Series":
        """Apply a declared input-to-output coordinate map, with ``None`` meaning reduction or copying."""
        def mapped(coords):
            return {key: targets for key, values in coords.items()
                    if (targets := frozenset(axis_map[axis] for axis in values if axis_map[axis] is not None))}
        return Series({e: Term.of([(c, p, mapped(d)) for c, p, d in t.full_parts()])
                       for e, t in self.terms.items()})

    def add_coords(self, coords, axes) -> "Series":
        """Add input coordinate dependence to every component of an elementwise result."""
        coords = _coord_restrict(coords, axes)
        return Series({e: Term.of([(c, p, _coord_union(d, coords)) for c, p, d in t.full_parts()])
                       for e, t in self.terms.items()})

    def prune(self, window: Fraction = WINDOW) -> "Series":
        """Drop exactly-zero orders and orders more than ``window`` below the leading one (and, in an order that is a
        sum of parts, the parts that are exactly zero)."""
        terms = {e: t for e, t in self.terms.items() if bool(torch.any(t.coef != 0))}
        for e, t in terms.items():
            if t.comps:
                live = [(c, p, axes) for c, p, axes in t.comps if bool(torch.any(c != 0))]
                if len(live) < len(t.comps):
                    terms[e] = Term.of(live)
        if terms:
            top = max(terms)
            terms = {e: t for e, t in terms.items() if e >= top - window}
        self.terms = terms
        return self

    def flush(self, reference: float, rtol: float = 1e-10) -> "Series":
        """Drop the orders whose largest entry is at most ``rtol`` times ``reference`` (the leading order's scale of the
        series the result was computed from; lower orders can be orders of magnitude larger): what an exact cancellation (a
        derivative that annihilates its input, e.g. a Sinkhorn projection's on column-constant gradients) leaves as
        rounding error, which a sign-like update (Adam) would otherwise normalise to O(1)."""
        self.terms = {e: t for e, t in self.terms.items() if float(t.coef.abs().max()) > rtol * reference}
        return self

    def rms(self) -> dict[Fraction, float]:
        """RMS of each order's coefficient (over particles and all entries)."""
        return {e: t.coef.double().pow(2).mean().sqrt().item() for e, t in self.items()}

    def value_rms(self, r: float) -> float:
        """RMS of the series evaluated at width ratio r (all kept orders)."""
        total = None
        for e, t in self.terms.items():
            x = t.coef.double() * float(r) ** float(e)
            total = x if total is None else total + x
        return 0.0 if total is None else total.pow(2).mean().sqrt().item()

    def detach(self) -> "Series":
        return Series({e: t.mapped(lambda c: c.detach()) for e, t in self.terms.items()})

    def __repr__(self) -> str:
        parts = [f"r^{e}: {t}" for e, t in self.items()]
        return "Series(" + ("; ".join(parts) if parts else "0") + ")"


@dataclass(frozen=True)
class Scalar:
    """A deterministic scalar c * r^exp (a hyperparameter at width ratio r)."""
    coef: float
    exp: Fraction = Fraction(0)

    def __mul__(self, other: "Scalar") -> "Scalar":
        return Scalar(self.coef * other.coef, self.exp + other.exp)

    def value(self, r: float) -> float:
        return self.coef * float(r) ** float(self.exp)


# ----- products and smooth maps -----------------------------------------------------------------

def bilinear(fn, a: Series, b: Series, shift=0, rescale: float = 1.0, moment: bool = False,
             fluctuation=None, along=None, output_axes=None, name: str = "bilinear") -> Series:
    """Apply bilinear ``fn`` orderwise. For a moment, drop parity-proven zero means or retain their configured
    fluctuation; ``along`` determines summed-axis variation and ``output_axes`` bounds retained provenance."""
    out = Series()
    shift = Fraction(shift)
    along = along or (lambda parity, coords: parity)
    output_axes = None if output_axes is None else frozenset(output_axes)
    for ea, ta in a.terms.items():
        for eb, tb in b.terms.items():
            if not moment:
                if not ta.comps and not tb.comps:
                    out.add_term(ea + eb + shift, fn(ta.coef, tb.coef) * rescale, par_mul(ta.parity, tb.parity),
                                 _coord_restrict(_coord_union(ta.coords or {}, tb.coords or {}), output_axes))
                else:
                    out.add_parts(ea + eb + shift, [(fn(ca, cb) * rescale, par_mul(pa, pb),
                                                     _coord_restrict(_coord_union(da, db), output_axes))
                                                    for ca, pa, da in ta.full_parts() for cb, pb, db in tb.full_parts()])
                continue
            for ca, pa, da in ta.full_parts():
                for cb, pb, db in tb.full_parts():
                    parity = par_mul(pa, pb)
                    coords = _coord_union(da, db)
                    if not odd_product(along(pa, da), along(pb, db)):
                        out.add_term(ea + eb + shift, fn(ca, cb) * rescale, par_mul(pa, pb),
                                     _coord_restrict(coords, output_axes))
                    elif fluctuation is not None:
                        exponent, coefficient = fluctuation(parity, coords) if callable(fluctuation) else fluctuation
                        # Conditional on shared inputs, coordinatewise integrands remain independent exactly along
                        # the output axes on which an odd witness itself varies; reduction removes all other axes.
                        output_coords = _coord_restrict(coords, output_axes)
                        variation = frozenset().union(*output_coords.values()) if output_coords else frozenset()
                        odd_sources = {key.removesuffix(OWN) for key, sign in parity.items() if sign == -1}
                        odd_variation = frozenset().union(
                            *(output_coords.get(key, frozenset()) for key in odd_sources))
                        unsupported = variation - odd_variation
                        if unsupported:
                            raise NotImplementedError(
                                f"{name}: zero-LLN moment has mixed dependence on surviving axes "
                                f"{sorted(unsupported)}")
                        if not variation:
                            parity = {}
                        out.add_term(ea + eb + Fraction(exponent), fn(ca, cb) * coefficient, parity,
                                     output_coords)
    return out.prune()


class Saturated(RuntimeError):
    """A bounded nonlinearity (or softmax) received an input that grows with width."""


def base_points(xs: list[Series], degrees: list) -> list[tuple[Fraction, Term | None]]:
    """Expansion point of each input: its leading order if the map is homogeneous in it (degree d),
    else order 0 (the input must not grow)."""
    out = []
    for x, d in zip(xs, degrees):
        if d is None:
            if x.lead is not None and x.lead > 0:
                raise Saturated(f"input grows like r^{x.lead}")
            b = Fraction(0)
        else:
            b = x.lead if x.lead is not None else Fraction(0)
        out.append((b, x.terms.get(b)))
    return out


def smooth(fn, xs: list[Series], degrees: list, shift=0, odd: bool = False, like: list | None = None,
           window: Fraction = WINDOW, linear: int | None = None, even: int | None = None,
           all_orders: bool = False) -> Series:
    """Second-order expansion of a smooth map ``fn(*arrays)`` of series.

    ``degrees[i]``: fn is positively homogeneous of that degree in input i (e.g. relu: 1, a norm: 0),
    so the expansion is around the input's leading order; None: a general map, expanded around order
    0 (its input must stay O(1)). ``shift``: an extra fixed exponent of the output. ``odd``: fn is an
    odd function of its single input (parity is kept). ``linear``: fn is linear in that input (odd, degree 1, the
    others fixed), so a term keeps the parity of that input's part times a generic function of the others'.
    ``even``: fn is even in that input (its odd-order derivatives are odd functions of it, the even-order ones even).
    ``all_orders`` expands every Taylor combination contributing within ``window`` instead of stopping at degree two."""
    bases = base_points(xs, degrees)
    like = like or [None] * len(xs)
    arrays = [t.coef.contiguous() if t is not None else torch.zeros_like(_shape_of(x, z)) for (b, t), x, z in zip(bases, xs, like)]
    out_e = Fraction(shift) + sum((Fraction(d) * b for (b, _), d in zip(bases, degrees) if d is not None), Fraction(0))
    pars = [t.parity if t is not None else {} for _, t in bases]
    roles = [None] * len(xs)
    if odd and len(xs) == 1:
        roles[0] = "odd"
    if linear is not None:
        roles[linear] = "linear"
    if even is not None:
        roles[even] = "even"

    def parity(tangents: dict) -> dict:
        """Parity of fn's derivative at the base points along ``tangents`` (input -> its tangents' parities). A
        generic input (and an odd one beyond first order) is a generic function of its base point and its tangents."""
        out = {}
        for k, (p, role) in enumerate(zip(pars, roles)):
            ts = tangents.get(k, [])
            if role == "linear":
                factor = p if not ts else ts[0]
            elif role == "even":
                factor = par_even(p) if len(ts) % 2 == 0 else p
                for t in ts:
                    factor = par_mul(factor, t)
            elif role == "odd" and len(ts) < 2:
                factor = par_mul(ts[0], par_even(p)) if ts else p
            else:
                factor = par_generic(p, *ts)
            out = par_mul(out, factor)
        return out

    base_coords = {}
    for _, term in bases:
        if term is not None:
            for _, _, coords in term.full_parts():
                base_coords = _coord_union(base_coords, coords)
    corrections = []          # (relative order, input index, tangent, parity, coordinates)
    for i, (x, (b, _)) in enumerate(zip(xs, bases)):
        for e, t in x.terms.items():
            if e < b and e - b >= -window:
                corrections.extend((e - b, i, c, p, d) for c, p, d in t.full_parts())
    max_degree = None
    if all_orders and corrections:
        min_gap = min(-d for d, *_ in corrections)
        max_degree = int(window / min_gap)
        if max_degree > MAX_TAYLOR_DEGREE:
            raise NotImplementedError(
                f"full Taylor expansion requires degree {max_degree} for minimum relative order gap {min_gap}; "
                f"maximum supported degree is {MAX_TAYLOR_DEGREE}"
            )

    out = Series()
    out.add_term(out_e, fn(*arrays), parity({}), base_coords)
    for delta, i, tan, par, coords in corrections:
        tangents = [torch.zeros_like(a) for a in arrays]
        tangents[i] = tan.contiguous()
        _, d1 = torch.func.jvp(fn, tuple(arrays), tuple(tangents))
        out.add_term(out_e + delta, d1, parity({i: [par]}), _coord_union(base_coords, coords))
    for d_k, i, u, pu, du in corrections:
        for d_l, j, v, pv, dv in corrections:
            if d_k + d_l < -window or i == j == linear:      # (the second derivative in a linear input is zero)
                continue
            tu = [torch.zeros_like(a) for a in arrays]
            tv = [torch.zeros_like(a) for a in arrays]
            tu[i], tv[j] = u.contiguous(), v.contiguous()

            def first(*args, _tu=tuple(tu)):
                return torch.func.jvp(fn, args, _tu)[1]

            _, d2 = torch.func.jvp(first, tuple(arrays), tuple(tv))
            out.add_term(out_e + d_k + d_l, 0.5 * d2,
                         parity({i: [pu, pv]} if i == j else {i: [pu], j: [pv]}),
                         _coord_union(base_coords, _coord_union(du, dv)))
    if all_orders and corrections:
        def directional(function, directions):
            def derivative(*args):
                return torch.func.jvp(function, args, directions)[1]
            return derivative

        assert max_degree is not None
        for degree in range(3, max_degree + 1):
            for chosen in itertools.combinations_with_replacement(range(len(corrections)), degree):
                selected = [corrections[k] for k in chosen]
                delta = sum((d for d, *_ in selected), Fraction(0))
                if delta < -window:
                    continue
                inputs = [i for _, i, _, _, _ in selected]
                if linear is not None and inputs.count(linear) > 1:
                    continue
                derivative = fn
                tangent_parities = {}
                coords = base_coords
                for _, i, tangent, part, deps in selected:
                    directions = [torch.zeros_like(a) for a in arrays]
                    directions[i] = tangent.contiguous()
                    derivative = directional(derivative, tuple(directions))
                    tangent_parities.setdefault(i, []).append(part)
                    coords = _coord_union(coords, deps)
                multiplicities = (chosen.count(k) for k in set(chosen))
                divisor = math.prod(math.factorial(n) for n in multiplicities)
                out.add_term(out_e + delta, derivative(*arrays) / divisor, parity(tangent_parities), coords)
    return out.prune(window)


def _shape_of(x: Series, like: torch.Tensor | None) -> torch.Tensor:
    if x.terms:
        return next(iter(x.terms.values())).coef
    if like is None:
        raise ValueError("an all-zero input needs a template array (like=)")
    return like
