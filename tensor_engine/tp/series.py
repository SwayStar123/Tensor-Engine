"""Width series: the value of a tensor in the infinite-width limit, order by order in the width ratio.

A tensor of a width-n network is ``sum_k r^e_k Z_k``: r is the width ratio (as in `torch_model.Shape`,
n = base * r), the e_k are exact rational exponents, and each Z_k is the limiting per-coordinate
random variable of that order, sampled by Monte Carlo over "particles" (coordinates of a virtual
width). Fixed-size tensors (logits, attention scores over fixed heads) are deterministic in the limit
and use the same representation without particles.

Orders: the leading term is the limit after dividing by r^lead; lower terms are kept down to
``WINDOW`` below the leading order (enough to see a change that is up to r^-1 smaller than the
value). Smooth nonlinear maps expand to second order around their base point, which keeps every
kept order exact up to fluctuation corrections. Fluctuation (CLT) corrections of moments, relative
size r^-1/2, are *not* part of the Master Theorem limit and are not represented, with one exception: a
moment whose LLN limit is exactly zero and whose output has fixed dimension (a LoRA's A x, a readout's
logits) *is* its fluctuation, a Gaussian random variable of the limit, kept as a term (`bilinear`,
``fluctuation``; `LimitModel(fluctuations=False)` drops it again).

Parity (Tensor Programs bookkeeping, used to find exact zeros): every init random object (a Gaussian
matrix, a set of initial vectors) is a *source*; flipping its sign is a symmetry of the init
distribution. Each term records, per source, whether it is odd (-1) or of mixed parity (0) under that
flip; absent means even. A moment E[a b] whose integrand is odd under some source is exactly zero
(the Monte Carlo estimate would only be noise), so it is dropped structurally.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import torch

WINDOW = Fraction(1)


# ----- parity (shared with the symbolic bookkeeping) ---------------------------------------------

from ..provenance import (without_own, odd_product, par_even, par_generic, par_merge, par_mul, source,  # noqa: E402,F401
                          zdot_parity)


# ----- terms and series -------------------------------------------------------------------------

@dataclass
class Term:
    """One order's coefficient. ``init``: optionally (coef at init, its parity): the same random
    variable as at initialisation is part of coef, coef = init + change. Moments use it to keep the
    exact zeros of init quantities (e.g. a head's logits) after training, instead of re-estimating
    them by Monte Carlo (a control variate that is exact in the limit)."""
    coef: torch.Tensor
    parity: dict
    init: tuple | None = None

    def parts(self) -> list[tuple[torch.Tensor, dict]]:
        if self.init is None:
            return [(self.coef, self.parity)]
        c0, p0 = self.init
        return [(c0, p0), (self.coef - c0, self.parity)]

    def __repr__(self) -> str:
        rms = self.coef.double().pow(2).mean().sqrt().item() if self.coef.numel() else 0.0
        return f"Term(rms={rms:.4g}, shape={tuple(self.coef.shape)}, parity={self.parity})"


class Series:
    """``sum_e r^e coef_e`` with exact exponents e; a missing order is exactly zero."""

    __slots__ = ("terms",)

    def __init__(self, terms: dict | None = None):
        self.terms: dict[Fraction, Term] = dict(terms or {})

    @staticmethod
    def of(coef: torch.Tensor, exp=0, parity: dict | None = None) -> "Series":
        return Series({Fraction(exp): Term(coef, dict(parity or {}))})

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

    def add_term(self, e, coef: torch.Tensor, parity: dict) -> None:
        e = Fraction(e)
        if e in self.terms:
            t = self.terms[e]
            self.terms[e] = Term(t.coef + coef, par_merge(t.parity, parity))
        else:
            self.terms[e] = Term(coef, dict(parity))

    def __add__(self, other: "Series") -> "Series":
        out = Series(self.terms)
        for e, t in other.terms.items():
            out.add_term(e, t.coef, t.parity)
        return out.prune()

    def __neg__(self) -> "Series":
        return Series({e: Term(-t.coef, t.parity) for e, t in self.terms.items()})

    def __sub__(self, other: "Series") -> "Series":
        return self + (-other)

    def scale(self, c: float, e=0) -> "Series":
        """Multiply by the deterministic scalar c * r^e."""
        e = Fraction(e)
        if c == 0:
            return Series()
        return Series({k + e: Term(t.coef * c, t.parity) for k, t in self.terms.items()})

    def times(self, s: "Scalar") -> "Series":
        return self.scale(s.coef, s.exp)

    def map(self, fn) -> "Series":
        """Apply a linear map to every order (parity unchanged)."""
        return Series({e: Term(fn(t.coef), t.parity) for e, t in self.terms.items()}).prune()

    def prune(self, window: Fraction = WINDOW) -> "Series":
        """Drop exactly-zero orders and orders more than ``window`` below the leading one."""
        terms = {e: t for e, t in self.terms.items() if bool(torch.any(t.coef != 0))}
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
        return Series({e: Term(t.coef.detach(), t.parity) for e, t in self.terms.items()})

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
             fluctuation: tuple | None = None) -> Series:
    """``fn`` bilinear: sum over pairs of orders, r^(e_a + e_b + shift) rescale * fn(A, B).

    ``moment``: fn sums over a width-growing dim (an inner product): pairs whose integrand is odd
    under a source vanish exactly in the limit (their LLN limit is zero).

    ``fluctuation`` = (shift, rescale), only with ``moment``: such a pair is then not dropped but kept as its
    CLT fluctuation, a Gaussian of order r^(e_a + e_b + shift) with variance rescale^2 E[a^2 b^2] over the summed
    particles (the same sum, the n-term sum replaced in law by sqrt(n / V) times the V-particle sum). Its randomness
    is that of the particles, so every use of the same sum sees the same sample, with the joint covariances of the
    particles (A x and A x' are jointly Gaussian with covariance E[x x'] a^2).

    It is a *global* variable (a function of all the particles it sums over), so a later law of large numbers over
    other coordinates sees it as a constant, and no flip of a source it depends on is a symmetry of that conditional
    experiment: its parity is mixed in every source of the pair. Odd would wrongly zero e.g.
    sum_i sign(g_i u) g_i = sign(u) sum_i |g_i|. Only odd pairs get it: for any other pair the fluctuation is a
    relative r^-1/2 correction to a nonzero LLN term (not represented, see the module docstring). For an output of
    fixed dimension (a LoRA's rank, a head's logits) it is the leading behaviour of the product."""
    out = Series()
    shift = Fraction(shift)
    for ea, ta in a.terms.items():
        for eb, tb in b.terms.items():
            if not moment:
                out.add_term(ea + eb + shift, fn(ta.coef, tb.coef) * rescale, par_mul(ta.parity, tb.parity))
                continue
            for ca, pa in ta.parts():
                for cb, pb in tb.parts():
                    if not odd_product(pa, pb):
                        out.add_term(ea + eb + shift, fn(ca, cb) * rescale, par_mul(pa, pb))
                    elif fluctuation is not None:
                        out.add_term(ea + eb + Fraction(fluctuation[0]), fn(ca, cb) * fluctuation[1],
                                     par_generic(par_mul(pa, pb)))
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
           window: Fraction = WINDOW, linear: int | None = None) -> Series:
    """Second-order expansion of a smooth map ``fn(*arrays)`` of series.

    ``degrees[i]``: fn is positively homogeneous of that degree in input i (e.g. relu: 1, a norm: 0),
    so the expansion is around the input's leading order; None: a general map, expanded around order
    0 (its input must stay O(1)). ``shift``: an extra fixed exponent of the output. ``odd``: fn is an
    odd function of its single input (parity is kept). ``linear``: fn is linear in that input (odd, degree 1, the
    others fixed), so a term keeps the parity of that input's part times a generic function of the others'."""
    bases = base_points(xs, degrees)
    like = like or [None] * len(xs)
    arrays = [t.coef if t is not None else torch.zeros_like(_shape_of(x, z)) for (b, t), x, z in zip(bases, xs, like)]
    out_e = Fraction(shift) + sum((Fraction(d) * b for (b, _), d in zip(bases, degrees) if d is not None), Fraction(0))
    pars = [t.parity if t is not None else {} for _, t in bases]
    def parity(args: list) -> dict:
        if linear is None:
            return par_generic(*args)
        return par_mul(args[linear], par_generic(*(a for j, a in enumerate(args) if j != linear)))

    zeroth_par = pars[0] if (odd and len(xs) == 1) else parity(pars)
    out = Series()
    out.add_term(out_e, fn(*arrays), zeroth_par)
    corrections = []          # (relative order, input index, tangent, parity)
    for i, (x, (b, _)) in enumerate(zip(xs, bases)):
        for e, t in x.terms.items():
            if e < b and e - b >= -window:
                corrections.append((e - b, i, t.coef, t.parity))
    for delta, i, tan, par in corrections:
        tangents = [torch.zeros_like(a) for a in arrays]
        tangents[i] = tan
        _, d1 = torch.func.jvp(fn, tuple(arrays), tuple(tangents))
        if linear is not None:
            term_par = parity([par if j == i else p for j, p in enumerate(pars)])
        else:
            term_par = par_generic(par, *pars) if not odd else par_mul(par, par_even(pars[0]))
        out.add_term(out_e + delta, d1, term_par)
    for d_k, i, u, pu in corrections:
        for d_l, j, v, pv in corrections:
            if d_k + d_l < -window:
                continue
            tu = [torch.zeros_like(a) for a in arrays]
            tv = [torch.zeros_like(a) for a in arrays]
            tu[i], tv[j] = u, v

            def first(*args, _tu=tuple(tu)):
                return torch.func.jvp(fn, args, _tu)[1]

            _, d2 = torch.func.jvp(first, tuple(arrays), tuple(tv))
            if linear is None or i == j == linear:      # (the second derivative in a linear input is zero)
                term_par = par_generic(pu, pv, *pars)
            elif i == j:
                term_par = parity([par_generic(pu, pv, pars[i]) if m == i else p for m, p in enumerate(pars)])
            else:
                term_par = parity([pu if m == i else pv if m == j else p for m, p in enumerate(pars)])
            out.add_term(out_e + d_k + d_l, 0.5 * d2, term_par)
    return out.prune(window)


def _shape_of(x: Series, like: torch.Tensor | None) -> torch.Tensor:
    if x.terms:
        return next(iter(x.terms.values())).coef
    if like is None:
        raise ValueError("an all-zero input needs a template array (like=)")
    return like
