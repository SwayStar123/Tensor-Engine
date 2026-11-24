"""Width certificates: the derived inputs that bound a mean's width limit L = F(0+), F(t) = X(1/t), from its values at
finitely many virtual widths (P411: the widths alone do not identify it). Each certificate is one rule: the identified
set of L from exact node values (HARD_kappa_certificate `abstract` A1-A7, B1), the observable consequences that refute
it, and its premise (`width_certificate`). `bounded` widens the set to the simultaneous sampling box of the contrasts
it reads (A.7); `ratio` projects positive means' intervals onto a ratio of products."""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations, product

import torch
from scipy import optimize, stats

from tensor_engine.assumptions import KAPPA_SAMPLING_NORMAL, Stated
from tensor_engine.sde import Undetermined

NO_CERTIFICATE = "no derived width certificate: three widths do not identify the limit (P411)"


def width_certificate(claim: str, source: str) -> Stated:
    """The premise a width certificate carries (patch: `assumptions.width_certificate`)."""
    return Stated("width certificate", f"`tp.width`: a mean's width limit lies in the identified set of its "
                  f"certificate, {claim} ({source}); the widths only refute it. The set is exact for exact means and "
                  "widened to the sampling box of the contrasts it reads (`KAPPA_SAMPLING_NORMAL`). Supplied, not "
                  "inferred from the widths.")


def lagrange(t) -> list[float]:
    """Weights a with sum a_i F(t_i) = p(0), p the interpolant at the nodes ``t``."""
    return [math.prod(u / (u - s) for j, u in enumerate(t) if j != i) for i, s in enumerate(t)]


def divided(t) -> list[float]:
    """Weights of the divided difference [t_0, ..., t_k]F."""
    return [1 / math.prod(s - u for j, u in enumerate(t) if j != i) for i, s in enumerate(t)]


def _windows(t, size):
    """(nodes, placement onto all of ``t``) of each run of ``size`` consecutive nodes."""
    return [(t[i:i + size], lambda w, i=i: [0.0] * i + list(w) + [0.0] * (len(t) - i - size))
            for i in range(len(t) - size + 1)]


def _label(kind, t):
    return f"{kind} over widths {tuple(round(1 / s, 6) for s in t)}"


@dataclass(frozen=True)
class Remainder:
    """|r(w)| <= M / w^3 at every width >= ``min_width``, X = L + c1 / w + c2 / w^2 + r (P411): T +- M sum |a_i| t_i^3."""
    M: float
    min_width: float
    source: str
    nodes = 3

    def covers(self, w):
        return w >= self.min_width

    def contrasts(self, t):
        return [lagrange(t)]

    def bounds(self, t, c):
        r = self.M * sum(abs(a) * s ** 3 for a, s in zip(lagrange(t), t))
        return c[0] - r, c[0] + r

    def checks(self, t):     # the third divided difference sees only r
        return [(_label("order-3 divided difference", u), on(divided(u)),
                 *(s * self.M * sum(abs(d) * x ** 3 for d, x in zip(divided(u), u)) for s in (-1, 1)))
                for u, on in _windows(t, 4)]

    def premise(self):
        return width_certificate(f"|r(w)| <= {self.M:.6g} / w^3 for w >= {self.min_width:g}", self.source)


@dataclass(frozen=True)
class Derivative:
    """``lower`` <= F^(k) <= ``upper`` on t <= 1 / ``min_width`` (A1): T_k - L = (-1)^(k+1) F^(k)(xi) prod t_i / k!."""
    order: int
    lower: float
    upper: float
    min_width: float
    source: str

    def __post_init__(self):
        if self.order < 1 or self.lower > self.upper:
            raise ValueError(f"order {self.order} >= 1 and lower {self.lower} <= upper {self.upper}")

    @property
    def nodes(self):
        return self.order

    def covers(self, w):
        return w >= self.min_width

    def contrasts(self, t):
        return [lagrange(t)]

    def bounds(self, t, c):
        scale, sign = math.prod(t) / math.factorial(self.order), (-1) ** (self.order + 1)
        ends = (c[0] - sign * self.lower * scale, c[0] - sign * self.upper * scale)
        return min(ends), max(ends)

    def checks(self, t):     # [t_0..t_k]F = F^(k)(zeta) / k!
        k = math.factorial(self.order)
        return [(_label(f"order-{self.order} divided difference", u), on(divided(u)), self.lower / k,
                 self.upper / k) for u, on in _windows(t, self.order + 1)]

    def premise(self):
        return width_certificate(f"{self.lower:.6g} <= F^({self.order})(t) <= {self.upper:.6g}, t = 1/w, for "
                                 f"w >= {self.min_width:g}", self.source)


@dataclass(frozen=True)
class Majorant:
    """F(t) = sum c_m t^m on |t| < 1 / ``width`` with |c_m| <= C ``width``^m for m >= 3 (A5, sharp at C / (1 - t w)):
    T +- C prod t_i / (R - t_i), R = 1 / ``width``; covers widths beyond ``width`` only."""
    C: float
    width: float
    source: str
    nodes = 3

    def covers(self, w):
        return w > self.width

    def contrasts(self, t):
        return [lagrange(t)]

    def bounds(self, t, c):
        r = self.C * math.prod(s / (1 / self.width - s) for s in t)
        return c[0] - r, c[0] + r

    def checks(self, t):     # [t_0..t_3]F = sum_(m>=3) c_m h_(m-3)(t), at most C's majorant's
        R = 1 / self.width
        return [(_label("order-3 divided difference", u), on(divided(u)),
                 *(s * self.C * R / math.prod(R - x for x in u) for s in (-1, 1))) for u, on in _windows(t, 4)]

    def premise(self):
        return width_certificate(f"the 1/w series converges for |w| > {self.width:g} with |c_m| <= {self.C:.6g} "
                                 f"{self.width:g}^m (m >= 3)", self.source)


@dataclass(frozen=True)
class Signs:
    """sign(F^(j)) = s_j on t <= 1 / ``min_width`` for each (j, s_j) in ``signs`` (A7): T_j - L has the sign
    (-1)^(j+1) s_j, T_j the rule on the j finest nodes; the bracket needs one bound on each side."""
    signs: tuple[tuple[int, int], ...]
    min_width: float
    source: str

    @property
    def nodes(self):
        return max(j for j, _ in self.signs)

    def covers(self, w):
        return w >= self.min_width

    def contrasts(self, t):
        return [[0.0] * (len(t) - j) + lagrange(t[len(t) - j:]) for j, _ in self.signs]

    def bounds(self, t, c):
        above = [x for x, (j, s) in zip(c, self.signs) if (-1) ** (j + 1) * s > 0]     # T_j >= L
        below = [x for x, (j, s) in zip(c, self.signs) if (-1) ** (j + 1) * s < 0]
        return max(below, default=-math.inf), min(above, default=math.inf)

    def checks(self, t):     # [t_0..t_j]F = F^(j)(zeta) / j!
        return [(_label(f"order-{j} divided difference", u), on(divided(u)),
                 *((0.0, math.inf) if s > 0 else (-math.inf, 0.0))) for j, s in self.signs for u, on in _windows(t, j + 1)]

    def premise(self):
        return width_certificate(", ".join(f"F^({j}) {'>=' if s > 0 else '<='} 0" for j, s in self.signs)
                                 + f" for w >= {self.min_width:g}", self.source)


def _variation_range(kappa: float) -> tuple[float, float]:
    """B1's sharp [l, u]: (L - Q1) / (D0 / 3) over F'' of one sign varying by at most ``kappa`` on [0, 2h]."""
    def u(a):
        return (1 + (kappa - 1) * (1 - 2 * (1 - a) ** 2)) / (1 + (kappa - 1) * 4 / 3 * (a - 0.5) ** 2)

    def l(a):
        return (1 + (kappa - 1) * 2 * (1 - a) ** 2) / (1 + (kappa - 1) * (1 - 4 / 3 * (a - 0.5) ** 2))
    def extreme(f, s):
        inner = optimize.minimize_scalar(lambda a: s * f(a), bounds=(0.5, 1), method="bounded",
                                         options={"xatol": 1e-12}).x
        return float(s * min(s * f(a) for a in (0.5, 1.0, inner)))
    return extreme(l, 1), extreme(u, -1)


@dataclass(frozen=True)
class CurvatureVariation:
    """F'' of sign ``sign`` with sup |F''| <= ``kappa`` inf |F''| on t <= 1 / ``min_width`` (B1, dyadic nodes):
    L - Q1 in (D0 / 3) [l(kappa), u(kappa)]."""
    sign: int
    kappa: float
    min_width: float
    source: str
    nodes = 3

    def __post_init__(self):
        if self.kappa < 1 or self.sign not in (-1, 1):
            raise ValueError(f"kappa {self.kappa} >= 1 and sign +-1")

    def covers(self, w):
        return w >= self.min_width

    def contrasts(self, t):
        if not math.isclose(t[0], 2 * t[1]) or not math.isclose(t[1], 2 * t[2]):
            raise ValueError(f"B1's kernels are for dyadic nodes, not {t}")
        return [[0.0, -1.0, 2.0], [1.0, -3.0, 2.0]]       # Q1, D0

    def bounds(self, t, c):
        lo, hi = _variation_range(self.kappa)
        ends = (c[0] + lo * c[1] / 3, c[0] + hi * c[1] / 3)
        return min(ends), max(ends)

    def checks(self, t):     # second divided differences: F''(zeta) / 2, one sign, ratios within kappa
        dd = [(_label("order-2 divided difference", u), on(divided(u))) for u, on in _windows(t, 3)]
        one = [(n, [self.sign * x for x in d], 0.0, math.inf) for n, d in dd]
        pairs = [(f"{n} against {m} (ratio within kappa)", [self.sign * (self.kappa * x - y) for x, y in zip(d, e)],
                  0.0, math.inf) for (n, d), (m, e) in permutations(dd, 2)]
        return one + pairs

    def premise(self):
        return width_certificate(f"F'' {'>=' if self.sign > 0 else '<='} 0 varying by at most {self.kappa:g} "
                                 f"for w >= {self.min_width:g}", self.source)


@dataclass(frozen=True)
class Exact:
    """The mean does not depend on the width at widths >= ``min_width``: L is the finest node's value."""
    min_width: float
    source: str
    nodes = 1

    def covers(self, w):
        return w >= self.min_width

    def contrasts(self, t):
        return [[1.0]]

    def bounds(self, t, c):
        return c[0], c[0]

    def checks(self, t):
        return [(_label("change", u), on([1.0, -1.0]), 0.0, 0.0) for u, on in _windows(t, 2)]

    def premise(self):
        return width_certificate(f"width-independent for w >= {self.min_width:g}", self.source)


@dataclass(frozen=True)
class Limit:
    """L in [``lower``, ``upper``], derived from the limit directly (no width read)."""
    lower: float
    upper: float
    source: str
    nodes = 0

    def covers(self, w):
        return False

    def contrasts(self, t):
        return []

    def bounds(self, t, c):
        return self.lower, self.upper

    def checks(self, t):
        return []

    def premise(self):
        return width_certificate(f"limit in [{self.lower:.6g}, {self.upper:.6g}]", self.source)


@dataclass(frozen=True)
class Bounded:
    """A width limit's ``value`` (the identified set's centre at the observed means) and ``bounds``, each mean's
    coverage at least 1 - ``miss``; ``stated`` what they rest on."""
    value: float
    bounds: tuple[float, float]
    miss: float
    stated: tuple[Stated, ...]


def bounded(rows: torch.Tensor, widths, certificate, tail: float, slack=None) -> Bounded | Undetermined:
    """The width limit of the mean whose replicas ``rows`` (replicas x widths, paired: one row per replica) were
    measured at ``widths``, under ``certificate``: its identified set over the box of the contrasts it reads, each
    within its paired t-quantile se (`KAPPA_SAMPLING_NORMAL`; the two-sided miss 2 ``tail`` split over the
    contrasts and checks) plus sum |w_i| ``slack``_i (per-width deterministic error bounds). Undetermined without a
    certificate, when it does not cover its rule's widths, when a check refutes it beyond that box, or when it bounds
    the limit on one side only."""
    if certificate is None:
        return Undetermined(NO_CERTIFICATE)
    order = sorted(range(len(widths)), key=lambda i: widths[i])        # coarsest first: t descending
    covered = [i for i in order if certificate.covers(widths[i])]
    if len(covered) < certificate.nodes:
        return Undetermined(f"its certificate covers widths {[widths[i] for i in covered]}; its rule reads "
                            f"{certificate.nodes} ({certificate.premise().statement})")
    t = [1 / widths[i] for i in covered]
    window, window_t = covered[len(covered) - certificate.nodes:], t[len(t) - certificate.nodes:]

    def full(weights, at):
        out = [0.0] * len(widths)
        for i, w in zip(at, weights):
            out[i] = w
        return torch.tensor(out, dtype=rows.dtype)
    contrasts = [full(w, window) for w in certificate.contrasts(window_t)]
    checks = [(name, full(w, covered), lo, hi) for name, w, lo, hi in certificate.checks(t)]
    count = len(contrasts) + len(checks)
    z = float(stats.t.ppf(1 - tail / max(count, 1), len(rows) - 1))
    slack = torch.zeros(len(widths), dtype=rows.dtype) if slack is None else torch.as_tensor(slack, dtype=rows.dtype)

    def box(w):
        c = rows @ w
        return c.mean().item(), z * c.std().item() / math.sqrt(len(c)) + (w.abs() @ slack).item()
    for name, w, lo, hi in checks:
        mean, radius = box(w)
        if mean - radius > hi or mean + radius < lo:
            return Undetermined(f"its certificate is contradicted by the widths: the {name} is {mean:.6g} +- "
                                f"{radius:.3g}, outside [{lo:.6g}, {hi:.6g}] ({certificate.premise().statement})")
    sides = [box(w) for w in contrasts]
    corners = [certificate.bounds(window_t, c) for c in product(*((m - r, m + r) for m, r in sides))]
    lo, hi = min(c[0] for c in corners), max(c[1] for c in corners)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return Undetermined(f"its certificate bounds the limit on one side only ({certificate.premise().statement})")
    if lo > hi:
        return Undetermined(f"its certificate is contradicted by the widths: its bounds cross ({lo:.6g} > {hi:.6g}; "
                            f"{certificate.premise().statement})")
    centre = certificate.bounds(window_t, [m for m, _ in sides])
    return Bounded((centre[0] + centre[1]) / 2, (lo, hi), 2 * tail, (certificate.premise(), KAPPA_SAMPLING_NORMAL))


def ratio(numerators, denominators) -> Bounded | Undetermined:
    """prod numerators / prod denominators from the means' `Bounded` intervals: their box's projection
    [prod L_n / prod U_d, prod U_n / prod L_d], exact for positive means; coverage by the union bound."""
    sides = (*numerators, *denominators)
    for x in sides:
        if isinstance(x, Undetermined):
            return x
    for x in sides:
        if x.bounds[0] <= 0:
            return Undetermined(f"a mean's interval [{x.bounds[0]:.6g}, {x.bounds[1]:.6g}] does not exclude 0: the "
                                "ratio's projection needs positive means")

    def quotient(pick_n, pick_d):
        return math.prod(pick_n(x) for x in numerators) / math.prod(pick_d(x) for x in denominators)
    return Bounded(quotient(lambda x: x.value, lambda x: x.value),
                   (quotient(lambda x: x.bounds[0], lambda x: x.bounds[1]),
                    quotient(lambda x: x.bounds[1], lambda x: x.bounds[0])),
                   sum(x.miss for x in sides), tuple(dict.fromkeys(s for x in sides for s in x.stated)))
