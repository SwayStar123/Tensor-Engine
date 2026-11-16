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
from typing import Literal

import mpmath as mp
import numpy as np

from .taylor import Iv, Jet, Segment, integrate, real

Step = Literal["id", "sign", "damped"]
DECADE = 2.0        # kernel-scale breakpoints sqrt(eps / u) DECADE^j


def _mp(fn):
    """``fn`` (mpmath, 30 digits) elementwise on a float array."""
    with mp.workdps(30):
        return np.vectorize(lambda x: float(fn(mp.mpf(float(x)))), otypes=[float])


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
        with mp.workdps(50):
            value = mp.gamma(mp.mpf(self.dk) / 2) / (mp.sqrt(mp.pi) * mp.gamma(mp.mpf(self.dk - 1) / 2) * self.beta)
            return real(float(value), 1)

    def density(self, s: Jet) -> Jet:
        return (1 - s * s * (Iv(self.beta) * self.beta).recip()).power((self.dk - 3) / 2) * self.p0

    def mass(self, x: Jet) -> Jet:
        """Pr(|s| < x) for 0 <= x <= beta: X^2 = (s / beta)^2 ~ Beta(1/2, (dk - 1) / 2); its slope 2 p."""
        cdf = _mp(lambda y: mp.betainc(0.5, (self.dk - 1) / 2, 0, min(y / self.beta, 1) ** 2, regularized=True))
        x0 = x[0]
        value = Iv(np.maximum(x0.lo, 0.0), np.minimum(x0.hi, self.beta)).monotone(cdf)
        return x.compose(value, lambda y: self.density(y) * 2.0)


def kernel(s: Jet, eps: float, u: float) -> Jet:
    """K(s) = eps / (eps + u s^2)^(3/2)."""
    return (s * s * u + eps).power(-1.5) * eps


def switch(eps: float, u: float, k: float) -> tuple[float, float] | None:
    """An enclosure [lo, hi] of the s >= 0 where K(s) = k (None if K never reaches k), by interval arithmetic on
    eps + u s^2 = (eps / k)^(2/3)."""
    if not 0 < k <= eps ** -0.5:
        return None
    x = ((Iv(eps) / k).power(2 / 3) - eps) / u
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
    cut = switch(eps, u, -b / a) if a and b and step != "id" else None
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
        mid = (lo + hi) / 2
        k = eps / (eps + u * mid * mid) ** 1.5
        inside = cut is not None and lo == edges[0]       # the switch's enclosure: |psi| <= 1 on it
        sign = None if inside else 1.0 if b + a * k > 0 else -1.0
        segments.append(Segment(lambda s, sign=sign: f(s, sign), lo, hi, (False, hi == law.beta), sliver=inside))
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
    r = (abs(a[1]) / abs(a[0])) ** (2 / 3)     # for breakpoints; the integrand reads its enclosure ``ratio``
    ratio = Iv(1.0) if r == 1 else (Iv(abs(a[1])) / abs(a[0])).power(2 / 3)
    edge = u2 * law2.beta ** 2

    def at(x: float, e: float) -> float:       # t at u_1 s_1^2 = x
        return r * (e + x) - e

    singular = set(_kinks(law1, u1, edge, r, eps)) | (set(_kinks(law1, u1, edge, r, 0.0)) if limit else set())
    singular.add(law1.beta)
    if r == 1:          # t = u_1 s_1^2: its sqrt kink sits at s_1 = 0
        singular.add(0.0)
    points = sorted({0.0, law1.beta, *_scales(eps, u1, law1.beta), *singular})

    def flipped(s: Jet, e: float, regime: str) -> Jet:
        if regime == "none":
            return s.const(0.0)
        if regime == "all":
            return s.const(1.0)
        if e == 0:      # sqrt(r u_1) s, analytic through s = 0
            return law2.mass(s * (ratio * u1 / Iv(u2)).sqrt())
        return law2.mass((s * s * (ratio * u1) + (ratio - 1) * e).sqrt() * Iv(u2).sqrt().recip())

    def regime(x: float, e: float) -> str:
        t = at(x, e)
        return "none" if t <= 0 else "all" if t >= edge else "part"

    segments = []
    for lo, hi in zip(points[:-1], points[1:]):
        x = u1 * ((lo + hi) / 2) ** 2
        now, then = regime(x, eps), regime(x, 0.0)

        def f(s, now=now, then=then):
            weight = law1.density(s) * (2 * sigma)
            if limit:
                return weight * (flipped(s, 0.0, then) - flipped(s, eps, now)) * 2.0
            out = weight * (1 - flipped(s, eps, now) * 2.0)
            return out * kernel(s, eps, u1) if coincident else out
        segments.append(Segment(f, lo, hi, (lo in singular, hi in singular)))
    return integrate(segments, rel)


def _kinks(law: Angle, u: float, edge: float, r: float, eps: float) -> list[float]:
    """The pair's s_1 where t = 0 (the sqrt kink, r < 1) and where sqrt(t / u_2) reaches beta_2 (``edge`` = u_2
    beta_2^2: the switch's edge)."""
    return [math.sqrt(x / u) for x in (eps * (1 - r) / r, (edge + eps) / r - eps) if 0 < x < u * law.beta ** 2]


def value_moment(dv: int, power: float) -> float:
    """E[U^power] for U = |v|^2 / d_v, v ~ N(0, I_dv): Gamma(dv / 2, rate dv / 2), (2 / dv)^power Gamma(dv/2 + p) /
    Gamma(dv / 2); infinite at power <= -dv / 2."""
    if power <= -dv / 2:
        return math.inf
    return math.exp(power * math.log(2 / dv) + math.lgamma(dv / 2 + power) - math.lgamma(dv / 2))
