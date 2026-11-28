"""Width series: the value of a tensor in the infinite-width limit, order by order in the width ratio.

A tensor of a width-n network is ``sum_k r^e_k Z_k``: r is the width ratio (as in `torch_model.Shape`,
n = base * r), the e_k are exact rational exponents, and each Z_k is the limiting per-coordinate
random variable of that order, sampled by Monte Carlo over "particles" (coordinates of a virtual
width). Fixed-size tensors use the same representation without a particle axis; their coefficients
can remain random, as with a Gaussian readout.

Orders: the leading term is the limit after dividing by r^lead; lower terms are kept down to
``WINDOW`` (a run's own: `LimitModel(window=...)`) below each coordinate's own leading order, and recorded below
it as the unknown floor (enough to see a change that is up to r^-1 smaller than its value). Smooth nonlinear maps normally expand to second order around their base point; callers that
need every represented order request all contributing Taylor combinations. Fluctuation (CLT) corrections of moments, relative
size r^-1/2, are *not* part of the Master Theorem limit and are not represented, with one exception: a
moment whose LLN limit is exactly zero (a LoRA's A x, a readout's logits, per-head scores over growing heads)
keeps its scaled particle contraction as a term per output coordinate (`bilinear`, ``fluctuation``;
`LimitModel(fluctuations=False)` drops it again). A fresh Gaussian readout is conditionally Gaussian
given its features, using their empirical Gram as a Monte Carlo estimate of covariance, with the
readout's scales included. Under the fresh-readout theorem's assumptions the estimation error
vanishes as particle count V grows; the unit-variance linear witness has excess kurtosis 6/V.

Parity (Tensor Programs bookkeeping, used to find exact zeros): every init random object (a Gaussian
matrix, a set of initial vectors, each row of a weight's fixed side: `LimitModel._slices`) is a *source*; flipping its
sign is a symmetry of the init distribution. Each term records, per source, whether it is odd (-1) or of mixed parity (0)
under that flip; absent means even. A moment E[a b] whose integrand is odd under some source varying along the summed
dims, or summed out before (`tape.Layout.sum_of`), is exactly zero (the Monte Carlo estimate would only be noise), so it
is dropped structurally.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import itertools
import math
import threading
from collections.abc import Set
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction

import torch
from torch._C._functorch import is_functorch_wrapped_tensor

WINDOW = Fraction(1)
_WINDOW = contextvars.ContextVar("window", default=WINDOW)
ROUNDING = 1e-10     # a value at most this fraction of the terms it sums is an exact cancellation's rounding
UNDETERMINED = "no decided order: none above its floor, below which orders were pruned (undetermined)"
# Parts of different parity kept apart in one order (`Term.of`); beyond them the pair losing the least oddness (`_lost`)
# merges into mixed parity where they differ (conservative: a moment it no longer proves zero is sampled and null-tested,
# `tape.Tape._split_null`). Slices carry their init's key too (`LimitModel._slices`), so a merge never loses what one
# source per init gives; an init holds its slices apart (`program.with_init`).
MAX_PARTS = 6
ENUMERATED_DEGREE = 8  # Explicit mixed-direction combinations are manageable through this degree.
DIRECTIONAL_JVP_DEGREE = 12  # Nested directional JVPs cost exponentially many evaluations in the degree.


# ----- parity (shared with the symbolic bookkeeping) ---------------------------------------------

from ..errors import LimitRefusal  # noqa: E402
from ..provenance import Parity, odd_product, par_even, par_generic, par_merge, par_mul  # noqa: E402,F401
from ..bitmask import Registry  # noqa: E402
from .slices import HELD, SliceView, dense  # noqa: E402

_FAMILIES = Registry()


class Families(Set):
    """An immutable set of Gaussian families (`GaussianMatrix.family`) a term depends on, held as a bit mask
    (`bitmask.Registry`): a deep network's terms depend on O(depth) families each. Built from any iterable by `of`;
    equal only to `Families` (compare ``frozenset(f)`` with a frozenset); pickled by its members."""
    __slots__ = ("mask",)

    def __init__(self, mask: int = 0):
        self.mask = mask

    @classmethod
    def of(cls, families) -> "Families":
        return families if type(families) is Families else cls(_FAMILIES.mask(families))

    _from_iterable = of

    def __contains__(self, family) -> bool:
        return _FAMILIES.has(self.mask, family)

    def __iter__(self):
        return iter(_FAMILIES.members(self.mask))

    def __len__(self) -> int:
        return self.mask.bit_count()

    def __eq__(self, other) -> bool:
        if not isinstance(other, Families):
            return NotImplemented
        return self.mask == other.mask

    def __hash__(self) -> int:
        return hash(self.mask)

    def __reduce__(self):
        return Families.of, (frozenset(self),)

    def __or__(self, other) -> "Families":
        other = other if type(other) is Families else Families.of(other)
        mask = self.mask | other.mask
        return self if mask == self.mask else other if mask == other.mask else Families(mask)

    __ror__ = __or__

    def union(self, *others) -> "Families":
        mask = self.mask
        for other in others:
            mask |= other.mask if type(other) is Families else Families.of(other).mask
        return self if mask == self.mask else Families(mask)

    def __repr__(self) -> str:
        return f"Families({sorted(self, key=repr)})"


# ----- terms and series -------------------------------------------------------------------------


class Origin(Enum):
    """How this order shift was derived; dependency on random coefficients is deliberately not recorded."""

    ALGEBRAIC = "algebraic"
    CLT = "CLT fluctuation"
    MIXED = "mixed algebraic and CLT"


def product_origin(*origins: Origin) -> Origin:
    if Origin.MIXED in origins:
        return Origin.MIXED
    return Origin.CLT if Origin.CLT in origins else Origin.ALGEBRAIC


def derivation_origin(*terms: tuple[Fraction, "Series", Term]) -> Origin:
    """Origin of a product order: only factors supplying its relative shift matter below leading order."""
    shifted = [term.origin for exponent, series, term in terms if exponent < series.lead]
    return product_origin(*(shifted or [term.origin for _, _, term in terms]))


def sum_origin(*origins: Origin) -> Origin:
    return origins[0] if origins and all(origin is origins[0] for origin in origins) else Origin.MIXED

def _lost(a: tuple, b: tuple, shared: dict) -> int:
    """What merging two parts (`Term.of`) loses: each key odd in one of them only, weighted by ``shared`` (the number of
    parts odd under it: an init's whole key, odd in all its slices, outweighs one slice's), and each other key or
    family on which they differ, weighing one."""
    (_, p, d, _), (_, q, e, _) = a, b
    odd = p.odd ^ q.odd
    rest = ((p.mixed ^ q.mixed) & ~(p.odd | q.odd)).bit_count() + (d.mask ^ e.mask).bit_count()
    return rest + sum(shared[bit] for bit in _bits(odd))


def _merge_uniform(comps: list, bound: int) -> list:
    """``comps`` (coef, parity, families, weight) with, while more than one part too many, the weakest parts of the
    largest uniform group merged into one: parts equal but in the keys odd in them only (a random init's slices), so a
    merge loses only those keys (`_lost`). The greedy pair merge would pair them first instead (O(K^3) over K slices);
    both are conservative, this one costs O(K) per round."""
    while len(comps) > bound + 1:
        counts: dict = {}
        for _, p, _, _ in comps:
            for bit in _bits(p.odd):
                counts[bit] = counts.get(bit, 0) + 1
        unique = sum(bit for bit, n in counts.items() if n == 1)
        groups: dict = {}
        for i, (_, p, d, _) in enumerate(comps):
            groups.setdefault((p.odd & ~unique, p.mixed, d.mask), []).append(i)
        group = max(groups.values(), key=len)
        if len(group) < 2:
            break
        take = sorted(group, key=lambda i: comps[i][3])[:len(comps) - bound]
        c, p, d = _merged([comps[i][0] for i in take]), *comps[take[0]][1:3]
        for i in take[1:]:
            p, d = par_merge(p, comps[i][1]), d | comps[i][2]
        taken = set(take)
        comps = [(c, p, d, _peak(c))] + [cp for i, cp in enumerate(comps) if i not in taken]
    return comps


def _bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _is_live(c) -> bool:
    """Whether ``c`` has any nonzero entry, avoiding PyTorch dispatch on `SliceView`s."""
    if type(c) is SliceView:
        live = c.slices._live_list
        ids = c.ids
        return live[ids[0]] if len(ids) == 1 else any(live[i] for i in ids)
    return bool(c.any())


def _peak(c) -> float:
    """The largest |entry| of a part's coefficient (`Term.of`'s merge weight)."""
    if type(c) is SliceView:
        if len(c.ids) == 1:
            return c.slices._peaks_list[c.ids[0]]
        return float(c.slices.peaks[list(c.ids)].max())
    return float(c.detach().abs().max())


def _sum(coefs: list):
    """``coefs`` summed in order. A run of views of disjoint slices of one init adds as the view of their union: each
    entry is one slice's, the rest add exact zeros (equal to the sequential sum up to the sign of a zero)."""
    if len(coefs) == 1:
        return coefs[0]
    if not any(type(c) is SliceView for c in coefs):
        total = coefs[0] + coefs[1]
        if len(coefs) == 2:
            return total
        can_inplace = not total.requires_grad and not is_functorch_wrapped_tensor(total)
        for c in coefs[2:]:
            if (can_inplace and total.shape == c.shape and total.dtype == c.dtype
                    and not c.requires_grad and not is_functorch_wrapped_tensor(c)):
                total.add_(c)
            else:
                total = total + c
                can_inplace = not total.requires_grad and not is_functorch_wrapped_tensor(total)
        return total
    total, run, ids, seen = None, None, [], set()

    def flush(total):
        if run is None:
            return total
        view = SliceView(run, tuple(ids))
        return view if total is None else total + view.dense()
    for c in coefs:
        if type(c) is SliceView and c.slices is run:
            c_ids = c.ids
            if len(c_ids) == 1:
                i = c_ids[0]
                if i not in seen:
                    seen.add(i)
                    ids.append(i)
                    continue
            elif seen.isdisjoint(c_ids):
                ids.extend(c_ids)
                seen.update(c_ids)
                continue
        total, run, ids, seen = flush(total), None, [], set()
        if type(c) is SliceView:
            run, ids, seen = c.slices, list(c.ids), set(c.ids)
        else:
            total = c if total is None else dense(total) + c
    return flush(total)


def _merged(coefs: list):
    """`_sum` of parts a term joins, refused where it adds a row-held init's views to another part: its peak (a merge
    weight, `_peak`) would miss the slices the init does not hold."""
    if len(coefs) == 1:
        return coefs[0]
    total = _sum(coefs)
    if type(total) is not SliceView and any(type(c) is SliceView and c.slices.held for c in coefs):
        raise LimitRefusal(HELD)
    return total


@dataclass(slots=True)
class Term:
    """One coefficient order, retaining distinct parity/dependency components for structural-zero checks; weak
    components are conservatively merged above ``MAX_PARTS``."""
    coef: torch.Tensor
    parity: Parity
    comps: tuple | None = None
    component_dependencies: Families = Families()
    origin: Origin = Origin.ALGEBRAIC
    _live: bool = field(default=False, init=False, repr=False, compare=False)
    _unique_keys: bool = field(default=True, init=False, repr=False, compare=False)
    _key_set: frozenset | None = field(default=None, init=False, repr=False, compare=False)
    _deps_mask: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.parity) is not Parity:
            self.parity = Parity.of(self.parity)
        if type(self.component_dependencies) is not Families:
            self.component_dependencies = Families.of(self.component_dependencies)
        if self.comps is not None:
            self._unique_keys = False

    @property
    def dependencies(self) -> Families:
        """All Gaussian families on which any component depends."""
        if not self.comps:
            return self.component_dependencies
        if self._deps_mask is None:
            mask = 0
            for _, _, d in self.comps:
                mask |= d.mask
            self._deps_mask = mask
        return Families(self._deps_mask)

    def parts(self) -> list[tuple[torch.Tensor, Parity, Families]]:
        return list(self.comps) if self.comps else [(self.coef, self.parity, self.component_dependencies)]

    @staticmethod
    def of(parts: list[tuple[torch.Tensor, dict, Families]], origin=Origin.ALGEBRAIC, bound: int = MAX_PARTS) -> "Term":
        """Build a term from coefficient, parity, and dependency parts, at most ``bound`` of them."""
        if len(parts) == 1:
            c, p, d = parts[0]
            return Term(dense(c), p, component_dependencies=d, origin=origin)
        if len(parts) == 2 and bound >= 2:
            (c1, p1, d1), (c2, p2, d2) = parts
            p1 = p1 if type(p1) is Parity else Parity.of(p1)
            p2 = p2 if type(p2) is Parity else Parity.of(p2)
            d1 = d1 if type(d1) is Families else Families.of(d1)
            d2 = d2 if type(d2) is Families else Families.of(d2)
            if p1 == p2 and d1 == d2:
                return Term(dense(_merged([c1, c2])), p1, component_dependencies=d1, origin=origin)
            term = Term(dense(_sum([c1, c2])), par_merge(p1, p2), ((c1, p1, d1), (c2, p2, d2)), origin=origin)
            term._unique_keys = True
            return term
        merged: dict = {}
        for c, p, dependencies in parts:
            key = (p if type(p) is Parity else Parity.of(p),
                   dependencies if type(dependencies) is Families else Families.of(dependencies))
            cs = merged.get(key)
            if cs is None:
                merged[key] = [c]
            else:
                cs.append(c)
        comps = [(_merged(cs) if len(cs) > 1 else cs[0], *key) for key, cs in merged.items()]
        merged_over_bound = False
        if len(comps) > bound:      # an exactly zero part's parity would only spoil the part it merged into
            comps = [cp for cp in comps if _is_live(cp[0])] or comps[:1]
        if len(comps) > bound:      # merge the pair that loses the least provenance, then the weakest (`MAX_PARTS`)
            merged_over_bound = True
            comps = _merge_uniform([(c, p, d, _peak(c)) for c, p, d in comps], bound)
            while len(comps) > bound:
                shared: dict = {}
                for cp in comps:
                    for bit in _bits(cp[1].odd):
                        shared[bit] = shared.get(bit, 0) + 1
                i, j = min(itertools.combinations(range(len(comps)), 2), key=lambda ij: (
                    _lost(comps[ij[0]], comps[ij[1]], shared), comps[ij[0]][3] + comps[ij[1]][3]))
                (c1, p1, d1, _), (c2, p2, d2, _) = comps[i], comps[j]
                c = _merged([c1, c2])
                comps = [(c, par_merge(p1, p2), d1 | d2, _peak(c))] + [
                    cp for k, cp in enumerate(comps) if k not in (i, j)]
            comps = [cp[:3] for cp in comps]
        if len(comps) == 1:
            return Term(dense(comps[0][0]), comps[0][1], component_dependencies=comps[0][2], origin=origin)
        odd = comps[0][1].odd
        mixed = comps[0][1].mixed
        for _, p, _ in comps[1:]:
            mixed |= p.mixed | (odd ^ p.odd)
            odd = odd & p.odd & ~mixed
        term = Term(dense(_sum([c for c, _, _ in comps])), Parity(odd, mixed), tuple(comps), origin=origin)
        term._unique_keys = not merged_over_bound or len({(p, d) for _, p, d in comps}) == len(comps)
        return term

    def mapped(self, fn, slice_uniform: bool = False) -> "Term":
        """The term under a linear map of its coefficient (every component). ``slice_uniform``: ``fn`` acts uniformly
        on every `SliceView` of one `Slices` (e.g. a gather or pointwise map), so one call per `Slices` suffices."""
        if not self.comps:
            return Term(fn(self.coef), self.parity, component_dependencies=self.component_dependencies,
                        origin=self.origin)
        if slice_uniform:
            drop_dead = len(self.comps) > MAX_PARTS and self._unique_keys
            cache: dict[int, tuple] = {}
            parts = []
            first_part = None
            for idx, (c, p, d) in enumerate(self.comps):
                if type(c) is SliceView:
                    entry = cache.get(id(c.slices))
                    if entry is None:
                        out_c = fn(c)
                        if type(out_c) is SliceView and out_c.ids == c.ids:
                            entry = cache[id(c.slices)] = (out_c.slices, out_c.slices._live_list if drop_dead else None)
                        else:
                            cache[id(c.slices)] = (None, None)
                            if not drop_dead or _is_live(out_c):
                                parts.append((out_c, p, d))
                            elif idx == 0:
                                first_part = (out_c, p, d)
                            continue
                    s_out, live = entry
                    if s_out is None:
                        out_c = fn(c)
                        if not drop_dead or _is_live(out_c):
                            parts.append((out_c, p, d))
                        elif idx == 0:
                            first_part = (out_c, p, d)
                    else:
                        ids = c.ids
                        if not drop_dead or (live[ids[0]] if len(ids) == 1 else any(live[i] for i in ids)):
                            parts.append((SliceView(s_out, ids), p, d))
                        elif idx == 0:
                            first_part = (SliceView(s_out, ids), p, d)
                else:
                    out_c = fn(c)
                    if not drop_dead or _is_live(out_c):
                        parts.append((out_c, p, d))
                    elif idx == 0:
                        first_part = (out_c, p, d)
            return Term.of(parts or [first_part], self.origin)
        return Term.of([(fn(c), p, d) for c, p, d in self.comps], self.origin)

    def __repr__(self) -> str:
        rms = self.coef.double().pow(2).mean().sqrt().item() if self.coef.numel() else 0.0
        return f"Term(rms={rms:.4g}, shape={tuple(self.coef.shape)}, parity={self.parity})"


def highest(*orders) -> Fraction | None:
    """The largest of the ``orders`` given (None: none)."""
    given = [order for order in orders if order is not None]
    return max(given) if given else None


@dataclass(frozen=True)
class Floor:
    """The unknown part of a series: nonzero contributions lost to a window, at orders at or below ``order``, each of
    a parity ``parity`` bounds (`par_merge`), on the coordinates ``support`` marks (a mask broadcasting to the
    coefficients; None: every one)."""
    order: Fraction
    parity: Parity = Parity()
    support: torch.Tensor | None = field(default=None, compare=False)

    def shifted(self, e, parity=None) -> "Floor":
        """At ``e`` more orders, of ``parity`` (default its own), on every coordinate (another op's unknown part)."""
        return Floor(self.order + Fraction(e), self.parity if parity is None else Parity.of(parity))

    def mapped(self, fn, shapes=(), dtype=torch.float64) -> "Floor | None":
        """Through the linear map ``fn`` of the coefficients (of ``shapes``, ``dtype``): on the coordinates it carries the
        support to (None: none). Positive random weights on the support keep a cancellation from hiding one
        (probability zero)."""
        if self.support is None:
            return self
        shape = torch.broadcast_shapes(self.support.shape, *shapes)
        weights = 1 + torch.rand(shape, generator=torch.Generator().manual_seed(0), dtype=dtype)
        support = fn(self.support.expand(shape) * weights) != 0
        return replace(self, support=support) if bool(support.any()) else None


def kept_window() -> Fraction:
    """The orders kept below each coordinate's leading one: `WINDOW`, or the run's own (`kept`)."""
    return _WINDOW.get()


@contextlib.contextmanager
def kept(window: Fraction):
    """Keep ``window`` orders (`kept_window`) inside the block."""
    token = _WINDOW.set(window)
    try:
        yield
    finally:
        _WINDOW.reset(token)


def merged(*floors: Floor | None) -> Floor | None:
    """The union of unknown parts: the highest order, the merged parity (two parts' orders overlap below it), on the
    union of their supports."""
    given = [f for f in floors if f is not None]
    if not given:
        return None
    supports = [f.support for f in given]
    support = None if any(s is None for s in supports) else functools.reduce(torch.logical_or, supports)
    return Floor(max(f.order for f in given), functools.reduce(par_merge, (f.parity for f in given)), support)


def floor_of(terms: dict, support: torch.Tensor | None = None) -> Floor | None:
    """The floor of dropping ``terms`` (order -> `Term`), nonzero on ``support`` (None: anywhere)."""
    if not terms:
        return None
    return Floor(max(terms), functools.reduce(par_merge, (p for t in terms.values() for _, p, _ in t.parts())),
                 support)


def product_floor(*xs: "Series", shift=0) -> Floor | None:
    """The floor of a product of ``xs`` (orders add, plus ``shift``; parities multiply): each factor's floor times the
    others' tops and parities (`Series.parity`)."""
    tops = [x.top for x in xs]
    if None in tops:
        return None
    floors = []
    for i, x in enumerate(xs):
        if x.floor is not None:
            others = functools.reduce(par_mul, (y.parity for j, y in enumerate(xs) if j != i), Parity())
            floors.append(x.floor.shifted(sum(tops) - tops[i] + Fraction(shift), par_mul(x.floor.parity, others)))
    return merged(*floors)


def moment_floor(floor: Floor | None, moment, collapse=None) -> Floor | None:
    """``floor`` through a particle sum (``moment(parity)``: (coefficient, power, CLT), `tape.Layout.sum_of`): its
    power, and a CLT's (or an unrepresented one's) parity ``collapse``-d (default even), as `bilinear` does a term's."""
    if floor is None:
        return None
    coef, power, clt = moment(floor.parity)
    return floor.shifted(power, (collapse or (lambda parity: {}))(floor.parity) if clt or coef == 0 else None)


class Series:
    """``sum_e r^e coef_e`` with exact exponents e; a missing order above the ``floor`` (`Floor`, None: nothing was
    pruned), or off its support, is exactly zero."""

    __slots__ = ("terms", "floor", "_pruned_window")

    def __init__(self, terms: dict | None = None, floor: Floor | None = None):
        self.terms: dict[Fraction, Term] = dict(terms or {})
        self.floor = floor
        self._pruned_window: Fraction | None = None

    @staticmethod
    def of(coef: torch.Tensor, exp=0, parity: dict | None = None, origin=Origin.ALGEBRAIC, *,
           dependencies=Families()) -> "Series":
        return Series({exp if type(exp) is Fraction else Fraction(exp):
                       Term(coef, Parity() if parity is None else parity, component_dependencies=dependencies,
                            origin=origin)})

    @property
    def lead(self) -> Fraction | None:
        """The decided leading order: the highest term above the floor, or nonzero off its support (None: exactly zero
        or `undetermined`)."""
        if not self.terms:
            return None
        if self.floor is None:
            return max(self.terms)
        above = [e for e, t in self.terms.items() if self.decided(e, t)]
        return max(above) if above else None

    def decided(self, e, t: Term) -> bool:
        """Whether the order ``e`` (term ``t``) is complete somewhere: above the floor, or nonzero off its support."""
        floor = self.floor
        return floor is None or e > floor.order or floor.support is not None and bool(
            torch.logical_and(t.coef != 0, ~floor.support).any())

    @property
    def top(self) -> Fraction | None:
        """The highest order the series may hold (None: exactly zero)."""
        if self.floor is None:
            return max(self.terms) if self.terms else None
        return highest(self.lead, self.floor.order)

    @property
    def parity(self) -> Parity:
        """A parity of every part, the unknown one included: their merge."""
        parities = [p for t in self.terms.values() for _, p, _ in t.parts()]
        parities += [] if self.floor is None else [self.floor.parity]
        return functools.reduce(par_merge, parities) if parities else Parity()

    @property
    def is_zero(self) -> bool:
        """No decided order: exactly zero unless `undetermined`."""
        return not self.terms if self.floor is None else self.lead is None

    @property
    def undetermined(self) -> bool:
        """No decided lead above the floor: not a decided zero, nor (a floor on some coordinates above every decided
        order) a whole-series order; its decided coordinates still read alone (`map`)."""
        return self.floor is not None and (self.lead is None or self.lead <= self.floor.order)

    def coef(self, e) -> torch.Tensor | None:
        t = self.terms.get(e if type(e) in (Fraction, int) else Fraction(e))
        return None if t is None else t.coef

    def items(self):
        return sorted(self.terms.items(), key=lambda kv: -kv[0])

    def add_term(self, e, coef: torch.Tensor, parity: dict, origin=Origin.ALGEBRAIC, *,
                 dependencies=Families()) -> None:
        self.add_parts(e, [(coef, parity, dependencies)], origin)

    def add_parts(self, e, parts: list, origin=Origin.ALGEBRAIC) -> None:
        """Add ``parts`` ((coef, parity, dependencies) each) to order ``e``; parts of equal parity and dependencies
        merge, the others stay apart."""
        e = e if type(e) is Fraction else Fraction(e)
        self._pruned_window = None
        prev = self.terms.get(e)
        if prev is None:
            if len(parts) == 1:
                c, p, d = parts[0]
                self.terms[e] = Term(c, p, component_dependencies=d, origin=origin)
            else:
                self.terms[e] = Term.of(list(parts), origin)
            return
        combined = sum_origin(prev.origin, origin)
        if len(parts) == 1:
            c, p, d = parts[0]
            p = p if type(p) is Parity else Parity.of(p)
            d = d if type(d) is Families else Families.of(d)
            if not prev.comps and type(c) is not SliceView and type(prev.coef) is not SliceView:
                if p == prev.parity and d == prev.component_dependencies:
                    self.terms[e] = Term(prev.coef + c, p, component_dependencies=d, origin=combined)
                else:
                    nt = Term(prev.coef + c, par_merge(prev.parity, p),
                              ((prev.coef, prev.parity, prev.component_dependencies), (c, p, d)), origin=combined)
                    nt._unique_keys = True
                    self.terms[e] = nt
                return
            if (prev.comps and prev._unique_keys and len(prev.comps) < MAX_PARTS and type(c) is not SliceView
                    and not any(type(pc) is SliceView for pc, _, _ in prev.comps)
                    and not any(pp == p and pd == d for _, pp, pd in prev.comps)):
                nt = Term(prev.coef + c, par_merge(prev.parity, p), (*prev.comps, (c, p, d)), origin=combined)
                nt._unique_keys = True
                self.terms[e] = nt
                return
        self.terms[e] = Term.of(prev.parts() + list(parts), combined)

    def __add__(self, other: "Series") -> "Series":
        if not other.terms and other.floor is None:
            out = Series(self.terms, self.floor)
            out._pruned_window = self._pruned_window
            return out.prune()
        if (not self.terms and self.floor is None
                and all(not t.comps or (len(t.comps) <= MAX_PARTS and t._unique_keys) for t in other.terms.values())):
            out = Series(other.terms, other.floor)
            out._pruned_window = other._pruned_window
            return out.prune()
        out = Series(self.terms, merged(self.floor, other.floor))
        for e, t in other.terms.items():
            if e not in out.terms and (not t.comps or (len(t.comps) <= MAX_PARTS and t._unique_keys)):
                out.terms[e] = t
            else:
                out.add_parts(e, t.parts(), t.origin)
        return out.prune()

    def __neg__(self) -> "Series":
        terms = {}
        for e, t in self.terms.items():
            if not t.comps:
                nt = Term(-t.coef, t.parity, component_dependencies=t.component_dependencies, origin=t.origin)
                nt._live = t._live
            else:
                nt = t.mapped(lambda c: -c)
            terms[e] = nt
        out = Series(terms, self.floor)
        out._pruned_window = self._pruned_window
        return out

    def __sub__(self, other: "Series") -> "Series":
        return self + (-other)

    def scale(self, c: float, e=0) -> "Series":
        """Multiply by the deterministic scalar c * r^e."""
        e = e if type(e) is Fraction else Fraction(e)
        if c == 0:
            return Series()
        if (c == 1
                and all((not t.comps and t.coef.is_floating_point())
                        or (t.comps and len(t.comps) <= MAX_PARTS and t._unique_keys
                            and all(x.is_floating_point() and not (type(x) is SliceView and x.slices.held)
                                    for x, _, _ in t.comps))
                        for t in self.terms.values())):
            out = Series(self.terms if e == 0 else {k + e: t for k, t in self.terms.items()},
                         None if self.floor is None else replace(self.floor, order=self.floor.order + e))
            out._pruned_window = self._pruned_window
            return out
        return Series({k + e: t.mapped(lambda x: x * c) for k, t in self.terms.items()},
                      None if self.floor is None else replace(self.floor, order=self.floor.order + e))

    def times(self, s: "Scalar") -> "Series":
        return self.scale(s.coef, s.exp)

    def map(self, fn, slice_uniform: bool = False) -> "Series":
        """Apply a linear map to every order (parity unchanged)."""
        dtype = next((t.coef.dtype for t in self.terms.values()), torch.float64)
        return Series({e: t.mapped(fn, slice_uniform=slice_uniform) for e, t in self.terms.items()},
                      self.floor and self.floor.mapped(fn, [t.coef.shape for t in self.terms.values()], dtype)).prune()

    def view(self, fn, bijective: bool = True) -> "Series":
        """Apply a coordinate-reindexing linear map ``fn`` (no arithmetic: reshape, transpose, permute, slice).
        ``bijective``: every input coordinate appears once in the output (preserves liveness and pruning)."""
        terms = {}
        all_fast = bijective
        for e, t in self.terms.items():
            if not t.comps:
                nt = Term(fn(t.coef), t.parity, component_dependencies=t.component_dependencies, origin=t.origin)
                if bijective:
                    nt._live = t._live
            elif len(t.comps) <= MAX_PARTS and t._unique_keys and not any(type(c) is SliceView for c, _, _ in t.comps):
                nt = Term(fn(t.coef), t.parity, tuple((fn(c), p, d) for c, p, d in t.comps), origin=t.origin)
                nt._unique_keys = True
                nt._deps_mask = t._deps_mask
                if bijective:
                    nt._live = t._live
            else:
                nt = t.mapped(fn)
                all_fast = False
            terms[e] = nt
        floor = self.floor
        if floor is not None and floor.support is not None:
            if bijective:
                shape = torch.broadcast_shapes(floor.support.shape, *(t.coef.shape for t in self.terms.values()))
                support = fn(floor.support.expand(shape))
                floor = replace(floor, support=support) if bool(support.any()) else None
            else:
                dtype = next((t.coef.dtype for t in self.terms.values()), torch.float64)
                floor = floor.mapped(fn, [t.coef.shape for t in self.terms.values()], dtype)
        out = Series(terms, floor)
        if all_fast and self._pruned_window == kept_window():
            out._pruned_window = self._pruned_window
            return out
        return out.prune()

    def floored(self, floor: Floor | None) -> "Series":
        """Merge ``floor`` into the floor; the orders at or below it stay (an incomplete coefficient's known part), unless
        no term is decided, when they merge into it."""
        if floor is not None:
            self._pruned_window = None
        self.floor = merged(self.floor, floor)
        if self.floor is not None and self.lead is None and self.terms:
            self.floor, self.terms = merged(self.floor, floor_of(self.terms)), {}
            self._pruned_window = None
        return self

    def prune(self, window: Fraction | None = None) -> "Series":
        """Drop zero parts and, per coordinate, every order more than ``window`` (None: `kept_window`) below that
        coordinate's own leading order, into the floor (an order stays only where some coordinate keeps it: disjoint
        rows can first appear at different orders); an undetermined series keeps no term (`floored`)."""
        window = kept_window() if window is None else window
        if self._pruned_window == window:
            return self
        live_terms = {}
        for e, t in self.terms.items():
            if t._live:
                live_terms[e] = t
            elif bool(t.coef.any()):
                lt = self._live(t) if t.comps else t
                lt._live = True
                live_terms[e] = lt
        self.terms = live_terms
        if self.floor is not None:
            self.floored(None)
        terms = self.terms
        if len(terms) <= 1:
            self._pruned_window = window
            return self
        orders = sorted(terms, reverse=True)
        if orders[0] - orders[-1] <= window:      # every coordinate's window reaches every order
            self._pruned_window = window
            return self
        shape = torch.broadcast_shapes(*(terms[e].coef.shape for e in orders))
        cut, support = {}, None
        seen = seen_j = None
        all_seen = False
        p = q = 0
        for j, e in enumerate(orders):
            if orders[0] - e <= window:
                continue
            while p < j and orders[p] - e > window:
                if orders[p] in terms:
                    nz_p = terms[orders[p]].coef != 0
                    seen = nz_p if seen is None else (seen | nz_p)
                p += 1
                if not all_seen and seen is not None and bool(seen.all()):
                    all_seen = True
            t = terms[e]
            nz = t.coef != 0
            has_held = bool(t.comps) and any(type(c) is SliceView and c.slices.held for c, _, _ in t.comps)
            if all_seen and not has_held:
                cut[e] = t
                nz_full = nz.expand(shape) if nz.shape != shape else nz
                support = nz_full if support is None else (support | nz_full)
                del terms[e]
                continue
            cut_mask = nz if all_seen else (nz & seen)
            if bool(cut_mask.any()):
                cut[e] = t
                cm_full = cut_mask.expand(shape) if cut_mask.shape != shape else cut_mask
                support = cm_full if support is None else (support | cm_full)
                if all_seen:
                    keep = torch.zeros(shape, dtype=torch.bool, device=t.coef.device)
                else:
                    if seen_j is None:
                        seen_j, q = seen, p
                    elif p > q:
                        seen_j, q = seen_j | seen, p
                    while q < j:
                        if orders[q] in terms:
                            seen_j = seen_j | (terms[orders[q]].coef != 0)
                        q += 1
                    seen_j = seen_j | nz
                    q = j + 1
                    keep = ~seen & seen_j
                    if keep.shape != shape:
                        keep = keep.expand(shape)
                if not has_held and not bool(keep.any()):
                    del terms[e]
                    continue
                if has_held:
                    nt = t.mapped(lambda c: torch.where(keep, c, torch.zeros_like(c)))
                else:
                    zero = torch.zeros((), dtype=t.coef.dtype, device=t.coef.device)
                    nt = t.mapped(lambda c: torch.where(
                        keep, c, zero if c.dtype == zero.dtype else torch.zeros((), dtype=c.dtype, device=c.device)))
                if not bool(nt.coef.any()):
                    del terms[e]
                else:
                    nt = self._live(nt) if nt.comps else nt
                    nt._live = True
                    terms[e] = nt
        self.terms = terms
        if cut:
            self.floored(floor_of(cut, support))
        self._pruned_window = window
        return self

    @staticmethod
    def _live(t: "Term") -> "Term":
        if not t.comps:
            return t
        live = [(c, p, d) for c, p, d in t.comps if _is_live(c)]
        return Term.of(live, t.origin) if live and len(live) < len(t.comps) else t

    def flush(self, reference: float, rtol: float = ROUNDING) -> "Series":
        """Drop the orders whose largest entry is at most ``rtol`` times ``reference`` (the leading order's scale of the
        series the result was computed from; lower orders can be orders of magnitude larger): what an exact cancellation (a
        derivative that annihilates its input, e.g. a Sinkhorn projection's on column-constant gradients) leaves as
        rounding error, which a sign-like update (Adam) would otherwise normalise to O(1). Not a pruning: the floor stays."""
        self._pruned_window = None
        self.terms = {e: t for e, t in self.terms.items() if float(t.coef.abs().max()) > rtol * reference}
        return self

    def rms(self) -> dict[Fraction, float]:
        """RMS of each kept order's coefficient (over particles and all entries); raw: incomplete orders included."""
        return {e: t.coef.double().pow(2).mean().sqrt().item() for e, t in self.items()}

    def value_rms(self, r: float) -> float:
        """RMS of the series evaluated at width ratio r (all kept orders); an undetermined one has none."""
        if self.undetermined:
            raise LimitRefusal(f"the series' value: {UNDETERMINED}")
        total = None
        for e, t in self.terms.items():
            x = t.coef.double() * float(r) ** float(e)
            total = x if total is None else total + x
        return 0.0 if total is None else total.pow(2).mean().sqrt().item()

    def detach(self) -> "Series":
        return Series({e: t.mapped(lambda c: c.detach()) for e, t in self.terms.items()}, self.floor)

    def __repr__(self) -> str:
        parts = [f"r^{e}: {t}" for e, t in self.items()] + ([] if self.floor is None else [f"floor r^{self.floor.order}"])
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

def bilinear(fn, a: Series, b: Series, shift=0, rescale: float = 1.0, moment=None, fluctuations: bool = False,
             collapse=None, nonzero=None, dropped=None, sliced=None) -> Series:
    """``fn`` bilinear: sum over pairs of orders, r^(e_a + e_b + shift) rescale * fn(A, B).

    ``moment``: fn sums over width-growing dims, ``moment(parity)`` the (coefficient, power of r, CLT) of a pair's
    particle sum (`tape.Layout.sum_of`). A CLT pair vanishes in the LLN limit; with ``fluctuations`` it is kept as its
    CLT-order particle contraction (``nonzero(sum, sum of squares)`` masks roundoff of an exact zero), else dropped
    (``dropped()``). A pair of coefficient 0 (odd only under sources summed out before) is not represented: a nonzero
    one is an unknown part at its CLT's order (the floor, of the collapsed parity).

    The contraction is one sample shared by every use, so cross-input correlations are kept; for a fresh Gaussian
    readout it is conditionally Gaussian with the empirical Gram as covariance (converging with the particles; finite
    samples can give a Gaussian mixture). Per output coordinate it is a global variable: a later LLN over other
    coordinates sees it as a constant factor, so its parity there is even (``collapse``, default ``{}``; a growing
    output keeps its own axes' sources, `tape.Layout.collapsed`); this assumes the later integrand odd under its source
    for every value of the global (p33 Lemma 2, eq. (5)). Only odd pairs get a fluctuation: for others it is a relative
    r^-1/2 correction to a nonzero LLN term (not represented). The floor sums as a term of its parity does.

    ``sliced(ca, cb, square)``: fn(ca, cb) (fn(ca^2, cb^2) with ``square``) from a structure of a sliced operand
    (`tape.Tape._sliced`), or None to evaluate it."""
    shift = shift if type(shift) is Fraction else Fraction(shift)
    collapse = collapse or (lambda parity: Parity())
    floor = product_floor(a, b, shift=shift)
    out = Series(floor=floor if moment is None else moment_floor(floor, moment, collapse))
    unit = rescale == 1.0
    a_lead, b_lead = a.lead, b.lead

    def apply(ca, cb, square=False):
        known = None if sliced is None else sliced(ca, cb, square)
        if known is not None:
            return known
        return fn(ca * ca, cb * cb) if square else fn(ca, cb)

    def scaled(x):
        return x if unit and type(x) is not SliceView else x * rescale

    def pair_origin(ea, ta, eb, tb):
        if ea < a_lead:
            return product_origin(ta.origin, tb.origin) if eb < b_lead else ta.origin
        return tb.origin if eb < b_lead else product_origin(ta.origin, tb.origin)

    for ea, ta in a.terms.items():
        for eb, tb in b.terms.items():
            if moment is None:
                origin = pair_origin(ea, ta, eb, tb)
                if not ta.comps and not tb.comps:
                    out.add_term(ea + eb + shift, scaled(fn(ta.coef, tb.coef)),
                                 par_mul(ta.parity, tb.parity), origin,
                                 dependencies=ta.component_dependencies | tb.component_dependencies)
                else:
                    a_parts = ta.comps or ((ta.coef, ta.parity, ta.component_dependencies),)
                    b_parts = tb.comps or ((tb.coef, tb.parity, tb.component_dependencies),)
                    out.add_parts(ea + eb + shift, [(scaled(apply(ca, cb)), par_mul(pa, pb), da | db)
                                                    for ca, pa, da in a_parts for cb, pb, db in b_parts], origin)
                continue
            origin = None
            a_parts = ta.comps or ((ta.coef, ta.parity, ta.component_dependencies),)
            b_parts = tb.comps or ((tb.coef, tb.parity, tb.component_dependencies),)
            for ca, pa, da in a_parts:
                for cb, pb, db in b_parts:
                    parity = par_mul(pa, pb)
                    coef, power, clt = moment(parity)
                    if coef == 0:
                        if bool((nonzero_at := apply(ca, cb) != 0).any()):
                            out.floored(Floor(ea + eb + shift + power, Parity.of(collapse(parity)), nonzero_at))
                        continue
                    if not clt:
                        if origin is None:
                            origin = pair_origin(ea, ta, eb, tb)
                        out.add_term(ea + eb + shift + power, scaled(apply(ca, cb)) * coef, parity,
                                     origin, dependencies=da | db)
                        continue
                    total = apply(ca, cb)
                    if nonzero is not None:
                        total = total * nonzero(total, apply(ca, cb, square=True))
                    if not _is_live(total):
                        continue
                    if fluctuations:
                        out.add_term(ea + eb + shift + power, scaled(total) * coef, collapse(parity), Origin.CLT,
                                     dependencies=da | db)
                    elif dropped is not None:
                        dropped()
    return out.prune()


class Saturated(RuntimeError):
    """A bounded nonlinearity (or softmax) received an input that grows with width; ``refused``: the refusals that
    input reads (`tape.Node.refused`)."""

    def __init__(self, message: str, refused: frozenset = frozenset()):
        super().__init__(message)
        self.refused = refused


def l2_clamp_branches(x: Series, square_sum, eps: float, factor: Scalar, like: torch.Tensor):
    """(clamped slices, one unclamped mask per input-leading order, tied slices, undetermined slices): the squared norm
    minus eps^2 decides at its highest order that is not rounding of the terms it sums. A slice tied through every order
    (||x|| == eps to rounding, or a zero input at eps = 0) is undecided: it reads as clamped, unless eps = 0 (no value
    then). One tied through every order above the squared norm's floor (`product_floor`) is undetermined: its unknown part
    decides; it reads as clamped."""
    if eps < 0:
        raise ValueError(f"an L2 clamp at a negative epsilon ({eps})")
    squared, size = {}, {}
    for ea, ta in x.terms.items():
        for eb, tb in x.terms.items():
            e = ea + eb + factor.exp
            squared[e] = squared.get(e, 0) + factor.coef * square_sum(ta.coef * tb.coef)
            size[e] = size.get(e, 0) + abs(factor.coef) * square_sum((ta.coef * tb.coef).abs())
    zero = torch.zeros_like(square_sum(like))
    squared[Fraction(0)] = squared.get(Fraction(0), zero) - eps ** 2
    size[Fraction(0)] = size.get(Fraction(0), zero) + eps ** 2
    tied = torch.ones_like(zero, dtype=torch.bool)
    above = torch.zeros_like(tied)
    floor = product_floor(x, x, shift=factor.exp)
    for e, coefficient in sorted(squared.items(), reverse=True):
        if floor is not None and e <= floor.order:
            break
        noise = coefficient.abs() <= ROUNDING * size[e]
        above |= tied & ~noise & (coefficient > 0)
        tied &= noise
    remaining, branches = above.clone(), []
    for _, term in x.items():
        support = square_sum(term.coef.square()) != 0
        mask = remaining & support
        if bool(mask.any()):
            branches.append(mask)
        remaining &= ~support
    undetermined = int(tied.sum()) if floor is not None else 0
    return ~above, branches, int(tied.sum()) - undetermined, undetermined


def base_points(xs: list[Series], degrees: list) -> list[tuple[Fraction, Term | None]]:
    """Expansion point of each input: its leading order (an undetermined one's floor) if the map is homogeneous in it
    (degree d), else order 0 (the input must not grow)."""
    out = []
    for x, d in zip(xs, degrees):
        if d is None:
            if x.lead is not None and x.lead > 0:
                raise Saturated(f"input grows like r^{x.lead}")
            b = Fraction(0)
        else:
            b = x.top if x.top is not None else Fraction(0)
        out.append((b, x.terms.get(b)))
    return out


def smooth_order(xs: list[Series], degrees: list, shift=0) -> Fraction:
    """The order a smooth map of ``xs`` expands at (`smooth`): ``shift`` plus each homogeneous input's degree times its
    base point."""
    return Fraction(shift) + sum((Fraction(d) * b for (b, _), d in zip(base_points(xs, degrees), degrees) if d is not None),
                                 Fraction(0))


def smooth_parity(xs: list[Series], roles: list) -> Parity:
    """A parity of every order of a smooth map of ``xs`` (`smooth`'s ``roles``), its unknown part's included: the
    product of a linear input's parity (`Series.parity`) and a nonlinear one's generic parity (any degree of it)."""
    out = Parity()
    for x, role in zip(xs, roles):
        if role != "independent":
            out = par_mul(out, x.parity if role == "linear" else par_generic(x.parity))
    return out


def linear_floor(floor: Floor | None, xs: list[Series], degrees: list, roles: list, shift=0) -> Floor | None:
    """The floor that a cotangent's unknown part ``floor`` gives a smooth map linear in it (its last input; ``degrees`` and
    ``roles`` as in `smooth`, for ``xs`` and it): at the map's order, of its parity bound."""
    if floor is None:
        return None
    unknown = Series(floor=floor)
    return Floor(smooth_order(xs + [unknown], degrees, shift), smooth_parity(xs + [unknown], roles))


def _second_order_omitted(corrections, roles, window) -> list:
    """The relative orders a second-order expansion omits: its pairs below ``window`` and every third-order product
    (higher ones are lower), but none repeating a linear input."""
    options = {(d, i) for d, i, *_ in corrections}
    return [sum(d for d, _ in combo) for degree in (2, 3)
            for combo in itertools.combinations_with_replacement(options, degree)
            if not any(roles[i] == "linear" and [j for _, j in combo].count(i) > 1 for _, i in combo)
            and (degree == 3 or sum(d for d, _ in combo) < -window)]


def _directional_coefficients(fn, arrays, corrections, powers, roles, max_degree, name):
    """Taylor coefficients and contributing tangent metadata along the correction curve."""
    def curve(t):
        arguments = list(arrays)
        for power, (_, i, tangent, *_) in zip(powers, corrections):
            arguments[i] = arguments[i] + tangent * t.pow(power)
        return fn(*arguments)

    derivative = curve
    zero = arrays[0].new_zeros(())
    one = arrays[0].new_ones(())
    metadata = [{(tuple(() for _ in arrays), Origin.ALGEBRAIC, Families())}] + [set() for _ in range(max_degree)]
    result = []
    for degree in range(1, max_degree + 1):
        previous = derivative

        def derivative(t, _previous=previous):
            return torch.autograd.functional.jvp(_previous, (t,), (one,), create_graph=True)[1]

        try:
            coefficient = derivative(zero).detach() / math.factorial(degree)
        except RuntimeError as error:
            raise RuntimeError(f"{name}: exact Taylor coefficient degree {degree} failed: {error}") from error
        for power, (_, i, _, part, dependencies, tangent_origin) in zip(powers, corrections):
            if power > degree:
                continue
            for tangent_groups, origin, tangent_dependencies in metadata[degree - power]:
                if roles[i] == "linear" and tangent_groups[i]:
                    continue
                groups = [list(group) for group in tangent_groups]
                groups[i].append(Parity.of(part))
                metadata[degree].add((tuple(tuple(group) for group in groups),
                                      product_origin(origin, tangent_origin), tangent_dependencies | dependencies))
        result.append((degree, coefficient, metadata[degree]))
    return result


def _broadcast_shape(a: torch.Tensor, b: torch.Tensor) -> tuple | None:
    """The broadcast shape of ``a`` and ``b`` (None if they do not broadcast)."""
    n = max(a.dim(), b.dim())
    x, y = (1,) * (n - a.dim()) + tuple(a.shape), (1,) * (n - b.dim()) + tuple(b.shape)
    if any(p != q and 1 not in (p, q) for p, q in zip(x, y)):
        return None
    return tuple(q if p == 1 else p for p, q in zip(x, y))


def _shape_kernel(reference):
    """A Meta kernel of a binary op: the broadcast shape for contiguous same-device, same-dtype tensors (and a unit or
    absent integer ``alpha``), ``reference`` otherwise."""
    def kernel(a, b, **kwargs):
        alpha = kwargs.get("alpha", 1)
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.device == b.device
                and a.dtype == b.dtype and a.is_contiguous() and b.is_contiguous()
                and type(alpha) is int and alpha == 1):
            shape = a.shape if a.shape == b.shape else _broadcast_shape(a, b)
            if shape is not None:
                return torch.empty(shape, dtype=a.dtype, device=a.device)
        return reference(a, b, **kwargs)
    return kernel


_FAST_ZERO = {"depth": 0, "library": None}
_FAST_ZERO_LOCK = threading.Lock()


def _register_shape_kernels() -> "torch.library.Library":
    library = torch.library.Library("aten", "IMPL", "Meta")
    try:
        for op in (torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor):
            reference = op.py_kernels.get(torch._C.DispatchKey.Meta)
            if reference is None:
                raise RuntimeError(f"torch {torch.__version__} has no Python Meta kernel for {op}")
            library.impl(op, _shape_kernel(reference))
    except BaseException:
        library._destroy()
        raise
    return library


@contextlib.contextmanager
def _fast_zero_tangents():
    """Forward-mode AD pads a missing tangent with a zero tensor: a shape-only Meta add / mul kernel replaces torch's
    slow Python one where it is equivalent. Process-global while active, so no other thread may run torch ops."""
    with _FAST_ZERO_LOCK:
        if _FAST_ZERO["depth"] == 0:
            _FAST_ZERO["library"] = _register_shape_kernels()
        _FAST_ZERO["depth"] += 1
    try:
        yield
    finally:
        with _FAST_ZERO_LOCK:
            _FAST_ZERO["depth"] -= 1
            if _FAST_ZERO["depth"] == 0:
                _FAST_ZERO["library"]._destroy()
                _FAST_ZERO["library"] = None


def smooth(fn, xs: list[Series], degrees: list, shift=0, like: list | None = None,
           window: Fraction | None = None, roles: list[str | None] | None = None, all_orders: bool = False,
           name: str | None = None, active: list[bool] | None = None) -> Series:
    """Expand a smooth map around its width-leading inputs; ``all_orders`` retains the full window (enumerated
    combinations through ENUMERATED_DEGREE, nested directional JVPs beyond); ``name`` labels the op in errors.
    ``active`` states semantic use separately from homogeneity: the result depends only on the Gaussian families of
    the active inputs (all by default); ``window``: None is `kept_window`."""
    window = kept_window() if window is None else window
    if active is not None and len(active) != len(xs):
        raise ValueError(f"active has {len(active)} entries for {len(xs)} inputs")
    bases = base_points(xs, degrees)
    like = like or [None] * len(xs)
    arrays = [t.coef.contiguous() if t is not None else torch.zeros_like(_shape_of(x, z)) for (b, t), x, z in zip(bases, xs, like)]
    out_e = (shift if type(shift) is Fraction else Fraction(shift)) + sum(
        (Fraction(d) * b for (b, _), d in zip(bases, degrees) if d is not None), Fraction(0))
    pars = [t.parity if t is not None else Parity() for _, t in bases]
    active = [True] * len(xs) if active is None else active
    base_dependencies = Families().union(
        *(t.dependencies for (_, t), is_active in zip(bases, active) if t is not None and is_active))
    roles = list(roles or [None] * len(xs))
    if len(roles) != len(xs) or any(role not in (None, "odd", "even", "linear", "independent") for role in roles):
        raise ValueError("roles must give one valid role per smooth-map input")

    def parity(tangents: dict) -> Parity:
        """Parity of fn's derivative at the base points along ``tangents`` (input -> its tangents' parities). A
        generic input (and an odd one beyond first order) is a generic function of its base point and its tangents."""
        out = Parity()
        for k, (p, role) in enumerate(zip(pars, roles)):
            ts = tangents.get(k)
            if role == "linear":
                factor = p if not ts else ts[0]
            elif role == "independent":
                continue
            elif role == "even":
                factor = par_even(p) if not ts or len(ts) % 2 == 0 else p
                if ts:
                    for t in ts:
                        factor = par_mul(factor, t)
            elif role == "odd" and (not ts or len(ts) < 2):
                factor = par_mul(ts[0], par_even(p)) if ts else p
            else:
                factor = par_generic(p, *(ts or ()))
            out = par_mul(out, factor)
        return out

    corrections = []          # (relative order, input index, tangent, parity, dependencies, provenance)
    floors = []               # where each input's pruned orders (its floor, its orders below the window) enter
    for i, (x, (b, _)) in enumerate(zip(xs, bases)):
        if roles[i] == "independent":
            continue
        for e, t in x.terms.items():
            if e < b and e - b >= -window:
                corrections.extend((e - b, i, c, p, d, t.origin) for c, p, d in t.parts())
        lost = highest(None if x.floor is None else x.floor.order, *(e for e in x.terms if e - b < -window))
        if lost is not None:
            floors.append(out_e + lost - b)
    base_origin = product_origin(*(t.origin for _, t in bases if t is not None))
    if not corrections:
        out = Series(floor=Floor(max(floors), smooth_parity(xs, roles)) if floors else None)
        out.add_term(out_e, fn(*arrays), parity({}), base_origin, dependencies=base_dependencies)
        return out.prune(window)

    max_degree = None
    gap = None
    if all_orders:
        min_gap = min(-d for d, *_ in corrections)      # > 0: a correction is an order below its base point
        numerators = [int((-delta / min_gap).numerator) for delta, *_ in corrections]
        denominators = [int((-delta / min_gap).denominator) for delta, *_ in corrections]
        scale = math.lcm(*denominators)
        steps = [numerator * scale // denominator for numerator, denominator in zip(numerators, denominators)]
        divisor = math.gcd(*steps)
        gap = min_gap * Fraction(divisor, scale)
        powers = [int(-delta / gap) for delta, *_ in corrections]
        budget = max_degree = int(window / gap)
        varying = {i for _, i, *_ in corrections}
        reach = None            # the largest power a polynomial's combinations reach (None: unbounded)
        if all(degrees[i] is not None and degrees[i] > 0 for i in varying):
            input_powers = {i: max(p for p, (_, j, *_) in zip(powers, corrections) if j == i) for i in varying}
            reach = sum(max(0, int(degrees[i])) * input_powers[i] for i in varying)
            max_degree = min(max_degree, reach)
        if reach is None or reach > budget:     # the combinations beyond the window
            floors.append(out_e - (budget + 1) * gap)
    else:
        floors.extend(out_e + d for d in _second_order_omitted(corrections, roles, window))
    operation = name or getattr(fn, "__name__", "smooth map")
    out = Series(floor=Floor(max(floors), smooth_parity(xs, roles)) if floors else None)
    out.add_term(out_e, fn(*arrays), parity({}), base_origin, dependencies=base_dependencies)
    with _fast_zero_tangents():
        if all_orders and max_degree > ENUMERATED_DEGREE:
            if max_degree > DIRECTIONAL_JVP_DEGREE:
                raise LimitRefusal(
                    f"{operation}: exact Taylor degree {max_degree} for window {window} and gap {gap} exceeds "
                    f"the directional-JVP budget degree {DIRECTIONAL_JVP_DEGREE} with {len(corrections)} corrections "
                    f"(cost is exponential in the degree)"
                )
            for degree, coefficient, degree_metadata in _directional_coefficients(
                    fn, arrays, corrections, powers, roles, max_degree, operation):
                if not degree_metadata:
                    continue
                parities = [parity({i: list(group) for i, group in enumerate(groups) if group})
                            for groups, _, _ in degree_metadata]
                combined_parity = functools.reduce(par_merge, parities)
                origins = [origin for _, origin, _ in degree_metadata]
                dependencies = base_dependencies.union(*(item[2] for item in degree_metadata))
                out.add_term(out_e - degree * gap, coefficient, combined_parity, sum_origin(*origins),
                             dependencies=dependencies)
            return out.prune(window)

        arrays_t = tuple(arrays)
        n_in = len(arrays)
        zeros: list[torch.Tensor | None] = [None] * n_in

        def tangents_for(idx: int, tan_c: torch.Tensor) -> tuple:
            if n_in == 1:
                return (tan_c,)
            t = []
            for k in range(n_in):
                if k == idx:
                    t.append(tan_c)
                else:
                    z = zeros[k]
                    if z is None:
                        z = zeros[k] = torch.zeros_like(arrays[k])
                    t.append(z)
            return tuple(t)

        cont = [(delta, i, tan.contiguous(), par, dep, orig) for delta, i, tan, par, dep, orig in corrections]
        for delta, i, tan_c, par, dependencies, origin in cont:
            _, d1 = torch.func.jvp(fn, arrays_t, tangents_for(i, tan_c))
            out.add_term(out_e + delta, d1, parity({i: [par]}), origin,
                         dependencies=base_dependencies | dependencies)
        for d_k, i, u_c, pu, du, prov_u in cont:
            tu = None
            for d_l, j, v_c, pv, dv, prov_v in cont:
                if d_k + d_l < -window or (i == j and roles[i] == "linear"):
                    continue
                if tu is None:
                    tu = tangents_for(i, u_c)
                tv = tangents_for(j, v_c)

                def first(*args, _tu=tu):
                    return torch.func.jvp(fn, args, _tu)[1]

                _, d2 = torch.func.jvp(first, arrays_t, tv)
                out.add_term(out_e + d_k + d_l, 0.5 * d2,
                             parity({i: [pu, pv]} if i == j else {i: [pu], j: [pv]}), product_origin(prov_u, prov_v),
                             dependencies=base_dependencies | du | dv)
        if all_orders:
            def directional(function, directions):
                def derivative(*args):
                    return torch.func.jvp(function, args, directions)[1]
                return derivative

            for degree in range(3, max_degree + 1):
                for chosen in itertools.combinations_with_replacement(range(len(cont)), degree):
                    power = sum(powers[k] for k in chosen)
                    if power > budget:
                        continue
                    selected = [cont[k] for k in chosen]
                    delta = -power * gap
                    inputs = [i for _, i, *_ in selected]
                    if any(role == "linear" and inputs.count(i) > 1 for i, role in enumerate(roles)):
                        continue
                    derivative = fn
                    tangent_parities = {}
                    selected_dependencies = base_dependencies
                    origin = Origin.ALGEBRAIC
                    for _, i, tan_c, part, dependencies, tangent_origin in selected:
                        selected_dependencies |= dependencies
                        derivative = directional(derivative, tangents_for(i, tan_c))
                        tangent_parities.setdefault(i, []).append(part)
                        origin = product_origin(origin, tangent_origin)
                    multiplicities = (chosen.count(k) for k in set(chosen))
                    divisor = math.prod(math.factorial(n) for n in multiplicities)
                    out.add_term(out_e + delta, derivative(*arrays) / divisor, parity(tangent_parities),
                                 origin, dependencies=selected_dependencies)
    return out.prune(window)


def _shape_of(x: Series, like: torch.Tensor | None) -> torch.Tensor:
    if x.terms:
        return next(iter(x.terms.values())).coef
    if like is None:
        raise ValueError("an all-zero input needs a template array (like=)")
    return like
