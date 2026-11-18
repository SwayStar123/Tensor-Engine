"""The delta rule's position-0 row behind its output norm, integrated over its score at the actual eps
(`docs/research/cross_arch_conversion.md` §2, the delta mixer's output norm; P85, P103-P105, refereed in
`pro_answers/verify/{p85,row0_r2}.md`).

o_0 = s v_0 with s = beta q_0 . k_0; the norm over d_v gives Y = s v / sqrt(eps + U s^2), U = |v|^2 / d_v, whose
derivative along s is K(s) v, K(s) = eps / (eps + U s^2)^(3/2): a kernel of mass 2 / sqrt(U) and width sqrt(eps / U)
that no particle sample resolves. Per head (its U, gate and gradient coefficients fixed: particles), the row's
contribution to a and b is a 1-D integral over the law of s (`Angle`) of K, K^2 and the step psi applied to the whole
per-head gradient b + a K (`independent`, `curvature`; `pair` for two kernel channels with no
background), certified by `taylor.integrate` with breakpoints at the kernel's scale and its decades, the step's
switch radius (where a K = -b) and, for the pair, the sqrt kink s_1 = sqrt(eps (1 - r) / (r u_1)), r = |a_2 / a_1|^(2/3)
and the switch's edge. The eps -> 0 limit is never the value (its error is eps^(1/3), 1-8% at eps = 1e-6, P85 R3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from ..errors import KernelRefused
from .taylor import Iv, Jet, Segment, integrate, real

Step = Literal["id", "sign", "damped"]
REGIMES = ("none", "part", "all")     # the pair's flip at s_1: never, Pr(|s_2| < sqrt(t / u_2)), always
DECADE = 2.0        # kernel-scale breakpoints sqrt(eps / u) DECADE^j


def _mp(fn):
    """``fn`` (mpmath, 30 digits) elementwise on a float array."""
    import mpmath as mp     # a dev extra: imported where the quadrature runs, not by `value_moment`'s readers

    def one(x):
        with mp.workdps(30):    # at the call: a context around the vectorize alone would not cover it
            return float(fn(mp.mpf(float(x))))
    return np.vectorize(one, otypes=[float])


@dataclass(frozen=True)
class Angle:
    """The law of s = beta q . k, q and k independent uniform on S^(dk - 1), at a fixed gate beta:
    p(s) = c / beta (1 - s^2 / beta^2)^((dk - 3) / 2) on |s| < beta,
    c = Gamma(dk / 2) / (sqrt pi Gamma((dk - 1) / 2))."""
    dk: int
    beta: float

    def __post_init__(self):
        if self.dk < 3:
            raise ValueError(f"d_k = {self.dk}: the law of s is unbounded at its edge (bounded for d_k >= 3)")

    @property
    def p0(self) -> Iv:
        """p(0) enclosed: mpmath at 50 digits (its error far below the float64 rounding the enclosure widens by)."""
        import mpmath as mp
        with mp.workdps(50):
            value = mp.gamma(mp.mpf(self.dk) / 2) / (mp.sqrt(mp.pi) * mp.gamma(mp.mpf(self.dk - 1) / 2) * self.beta)
            return real(float(value), 1)

    def density(self, s: Jet) -> Jet:
        return (1 - s * s * (Iv(self.beta) * self.beta).recip()).power((self.dk - 3) / 2) * self.p0

    def mass(self, x: Jet) -> Jet:
        """Pr(|s| < x) for 0 <= x <= beta: X^2 = (s / beta)^2 ~ Beta(1/2, (dk - 1) / 2); its slope 2 p."""
        import mpmath as mp
        cdf = _mp(lambda y: mp.betainc(0.5, (self.dk - 1) / 2, 0, min(y / self.beta, 1) ** 2, regularized=True))
        x0 = x[0]
        value = Iv(np.maximum(x0.lo, 0.0), np.minimum(x0.hi, self.beta)).monotone(cdf)
        return x.compose(value, lambda y: self.density(y) * 2.0)


def kernel(s: Jet, eps: float, u: float) -> Jet:
    """K(s) = eps / (eps + u s^2)^(3/2)."""
    return (s * s * u + eps).power(-1.5) * eps


def switch(eps: float, u: float, k: Iv) -> tuple[float, float] | None:
    """An enclosure [lo, hi] of the s >= 0 where K(s) = k for every k in the interval ``k`` (None if K reaches none of
    them), by interval arithmetic on eps + u s^2 = (eps / k)^(2/3)."""
    if not (k.hi > 0 and k.lo <= Iv(eps).power(-0.5).hi):
        return None
    x = ((Iv(eps) / Iv(np.maximum(k.lo, np.nextafter(0.0, 1.0)), k.hi)).power(Fraction(2, 3)) - eps) / u
    if x.hi < 0:
        return None
    root = Iv(np.maximum(x.lo, 0.0), x.hi).sqrt()
    return float(root.lo), float(root.hi)


def _scales(eps: float, u: float, top: float) -> list[float]:
    """The kernel's width sqrt(eps / u) and its DECADE multiples below ``top``."""
    width = math.sqrt(eps / u)
    return [width * DECADE ** j for j in range(int(math.log(top / width, DECADE)) + 1) if width * DECADE ** j < top]


def _psi(t: Jet, step: Step, sign: float, eta: float) -> Jet:
    """psi(t) on a piece where t has the sign ``sign``: t, sign(t), t / (|t| + eta)."""
    if step == "id":
        return t
    if step == "sign":
        return t.const(sign)
    return t / (t * sign + eta)


def _row(law: Angle, eps: float, u: float, power: int, a: float, b: float, step: Step, eta: float, squared: bool,
         rel: float) -> tuple[float, float]:
    """2 int_0^beta p K^power psi(b + a K)^(1 or 2) ds, with breakpoints at the kernel scales and the switch (P85
    (3.4))."""
    cut = switch(eps, u, Iv(-b) / a) if a and b and step != "id" else None
    if cut is not None and not cut[0] < law.beta:
        cut = None          # the switch lies past the support: one sign on all of it
    edges = [] if cut is None else [cut[0], min(cut[1], law.beta)]
    points = sorted({0.0, law.beta, *_scales(eps, u, law.beta), *edges})

    def f(s, sign):
        kk = kernel(s, eps, u)
        psi = s.const(Iv(-1.0, 1.0)) if sign is None else _psi(kk * a + b, step, sign, eta)
        return law.density(s) * kk.ipow(power) * (psi * psi if squared else psi) * 2.0
    segments = []
    for lo, hi in zip(points[:-1], points[1:]):
        # b + a K is monotone in s >= 0, its one zero within the switch's enclosure: off it, its sign at the midpoint
        # (enclosed) is its sign on the piece; on it, or undecided, |psi| <= 1 bounds the piece as a sliver
        t = (kernel(Jet.variable(Iv((lo + hi) / 2), 0), eps, u) * a + b)[0]
        inside = cut is not None and lo == edges[0]
        sign = 1.0 if step == "id" else None if inside else 1.0 if t.lo > 0 else -1.0 if t.hi < 0 else None
        segments.append(Segment(lambda s, sign=sign: f(s, sign), lo, hi, (False, hi == law.beta), sliver=sign is None))
    return integrate(segments, rel)


def independent(law: Angle, eps: float, u: float, a: float, b: float, step: Step, eta: float = 0.0,
                rel: float = 1e-12) -> tuple[float, float]:
    """(E_s psi(b + a K(s)), error bound): the step's mean over an independent row's score (P85 (3.1))."""
    return _row(law, eps, u, 0, a, b, step, eta, False, rel)


def curvature(law: Angle, eps: float, u: float, a: float, b: float, step: Step, eta: float = 0.0,
              rel: float = 1e-12) -> tuple[float, float]:
    """(E_s K(s)^2 psi(b + a K(s))^2, error bound): the coincident curvature (P85 §10, P103)."""
    return _row(law, eps, u, 2, a, b, step, eta, True, rel)


def pair(first: tuple[Angle, float], second: tuple[Angle, float], a: tuple[float, float], eps: float,
         coincident: bool = False, limit: bool = False, rel: float = 1e-12) -> tuple[float, float]:
    """(F, error bound) for two kernel channels with no background (P105): F = E sign(a_1 K_1(s_1) + a_2 K_2(s_2)),
    or T = E[K_1(s_1) sign(...)] (``coincident``); ``limit``: F_eps - F_0 by one integral of the pointwise difference
    (F_0 at K -> |s|^-3, `coincident` not allowed). By the threshold reduction (P105 (3.1)), at s_1 the sign is
    sign(a_1) unless sqrt(u_2) |s_2| < sqrt(t), t = r (eps + u_1 s_1^2) - eps, r = |a_2 / a_1|^(2/3): one integral over
    s_1 of p_1 sign(a_1) (1 - 2 Pr(|s_2| < sqrt(t / u_2)))."""
    (law1, u1), (law2, u2) = first, second
    if limit and coincident:
        raise ValueError("the limit difference is of F, not T")
    sigma = math.copysign(1.0, a[0])
    if a[0] * a[1] > 0:
        raise ValueError("same-sign channels: the sign is sign(a_1) everywhere")
    ratio = Iv(1.0) if abs(a[0]) == abs(a[1]) else (Iv(abs(a[1])) / abs(a[0])).power(Fraction(2, 3))
    edge = Iv(u2) * law2.beta * law2.beta

    def at(x: Iv, e: float) -> Iv:       # t at u_1 s_1^2 = x
        return ratio * (x + e) - e

    # t is increasing in s_1, so each regime boundary is one point, enclosed (`_kinks`): off the enclosures a piece's
    # regime is its midpoint's (enclosed); on one (a sliver) it is any between its neighbours', their hull taken
    kinks = _kinks(law1, u1, edge, ratio, eps) + (_kinks(law1, u1, edge, ratio, 0.0) if limit else [])
    singular = {law1.beta, *(end for kink in kinks for end in kink)}
    if ratio.lo == ratio.hi == 1:       # t = u_1 s_1^2: its sqrt kink sits at s_1 = 0
        singular.add(0.0)
    points = sorted({0.0, law1.beta, *_scales(eps, u1, law1.beta), *singular})
    pieces = list(zip(points[:-1], points[1:]))
    enclosed = [any(k_lo <= lo and hi <= k_hi for k_lo, k_hi in kinks) for lo, hi in pieces]

    def flipped(s: Jet, e: float, regime: str) -> Jet:
        if regime == "none":
            return s.const(0.0)
        if regime == "all":
            return s.const(1.0)
        if e == 0:      # sqrt(r u_1) s, analytic through s = 0
            return law2.mass(s * (ratio * u1 / Iv(u2)).sqrt())
        return law2.mass((s * s * (ratio * u1) + (ratio - 1) * e).sqrt() * Iv(u2).sqrt().recip())

    def hull(s: Jet, e: float, regimes: tuple[str, ...]) -> Jet:
        found = [flipped(s, e, r)[0] for r in regimes]
        return s.const(Iv(np.min([x.lo for x in found], 0), np.max([x.hi for x in found], 0)))

    def regime(at_s: float, e: float) -> int | None:     # REGIMES' index of t at s_1 = ``at_s``; None: undecided
        t = at(Iv(u1) * at_s * at_s, e)
        return 0 if t.hi <= 0 else 2 if t.lo >= edge.hi else 1 if t.lo > 0 and t.hi < edge.lo else None

    def checked(lo: float, hi: float, e: float) -> int:
        """The midpoint's regime, refused where an end's t is certainly outside it (a boundary no enclosure holds)."""
        mid, ends = regime((lo + hi) / 2, e), (regime(lo, e), regime(hi, e))
        if mid is None or any(end is not None and end != mid for end in ends):
            raise KernelRefused(f"certified quadrature: the pair's regime changes inside [{lo:g}, {hi:g}] at eps {e:g}, "
                                "a kink no breakpoint encloses")
        return mid
    levels = (eps, 0.0) if limit else (eps,)     # F_0's own regimes only for the limit difference
    order = [None if inside else tuple(checked(lo, hi, e) for e in levels) for (lo, hi), inside in
             zip(pieces, enclosed)]

    def between(i: int, which: int) -> tuple[str, ...]:
        """A sliver's possible regimes: from its nearest open neighbour's on the left to the right one's."""
        left = next((order[j][which] for j in range(i - 1, -1, -1) if order[j] is not None), 0)
        right = next((order[j][which] for j in range(i + 1, len(order)) if order[j] is not None), 2)
        return REGIMES[min(left, right):max(left, right) + 1]

    segments = []
    for i, (lo, hi) in enumerate(pieces):
        now, then = (between(i, k) if enclosed[i] else (REGIMES[order[i][k]],) for k in range(2)) if limit else \
            ((between(i, 0) if enclosed[i] else (REGIMES[order[i][0]],)), None)

        def f(s, now=now, then=then):
            weight = law1.density(s) * (2 * sigma)

            def flip(e, regimes):
                return flipped(s, e, regimes[0]) if len(regimes) == 1 else hull(s, e, regimes)
            if limit:
                return weight * (flip(0.0, then) - flip(eps, now)) * 2.0
            out = weight * (1 - flip(eps, now) * 2.0)
            return out * kernel(s, eps, u1) if coincident else out
        segments.append(Segment(f, lo, hi, (lo in singular, hi in singular), sliver=enclosed[i]))
    return integrate(segments, rel)


def _kinks(law: Angle, u: float, edge: Iv, ratio: Iv, eps: float) -> list[tuple[float, float]]:
    """Enclosures [lo, hi] of the pair's s_1 where t = 0 (the sqrt kink, r < 1) and where sqrt(t / u_2) reaches
    beta_2 (``edge`` = u_2 beta_2^2: the switch's edge), those that may lie inside the support."""
    top = u * law.beta ** 2
    found = []
    for x in ((1 - ratio) * eps / ratio, (edge + eps) / ratio - eps):
        if x.hi > 0 and x.lo < top:
            y = x / u
            root = Iv(np.maximum(y.lo, 0.0), y.hi).sqrt()
            found.append((float(root.lo), min(float(root.hi), law.beta)))
    return found


def value_moment(dv: int, power: float) -> float:
    """E[U^power] for U = |v|^2 / d_v, v ~ N(0, I_dv): Gamma(dv / 2, rate dv / 2), (2 / dv)^power Gamma(dv/2 + p) /
    Gamma(dv / 2); infinite at power <= -dv / 2."""
    if power <= -dv / 2:
        return math.inf
    return math.exp(power * math.log(2 / dv) + math.lgamma(dv / 2 + power) - math.lgamma(dv / 2))
