"""Width certificates: the derived inputs that bound a mean's width limit L = F(0+), F(t) = X(1/t), from its values at
finitely many virtual widths (P411: the widths alone do not identify it). A certificate is one rule: ``nodes`` (how many
of the finest covered widths it reads), ``covers(w)``, ``contrasts(t)`` (the node contrasts its identified set reads),
``bounds(t, c)`` (that set from exact contrast values, monotone in each so the corners of a box give its range),
``checks(t)`` (contrasts over every covered width with the range the premise forces) and ``premise()``. `bounded`
widens the set to the simultaneous sampling box of its contrasts; `ratio` projects positive means onto a ratio of
products. Only certificates a derivation supplies live here (results/pro_answers/HARD_kappa_certificate.d holds the
reviewed rules no derivation supplies yet)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import torch
from scipy import stats

from ..assumptions import KAPPA_SAMPLING_NORMAL, Stated, width_certificate
from ..sde import Undetermined

NO_CERTIFICATE = "no derived width certificate: three widths do not identify the limit (P411)"


@dataclass(frozen=True)
class Limit:
    """L in [``lower``, ``upper``], derived from the limit directly: reads no width."""
    lower: float
    upper: float
    source: str
    nodes = 0

    def __post_init__(self):
        if not self.lower <= self.upper:
            raise ValueError(f"lower {self.lower} <= upper {self.upper}")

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
    """A width limit's ``value`` (the identified set's centre at the observed means) and ``bounds``, covered with
    probability at least 1 - ``miss``; ``stated`` what they rest on."""
    value: float
    bounds: tuple[float, float]
    miss: float
    stated: tuple[Stated, ...]


def bounded(rows: torch.Tensor, widths, certificate, tail: float, slack=None) -> Bounded | Undetermined:
    """The width limit of the mean whose paired replicas ``rows`` (replicas x widths) were measured at ``widths``,
    under ``certificate``: its identified set over the box of the contrasts it reads, each within its paired t-quantile
    se (`KAPPA_SAMPLING_NORMAL`; the two-sided miss 2 ``tail`` split over contrasts and checks) plus sum |w_i|
    ``slack``_i (per-width deterministic error bounds). Undetermined without a certificate, where it does not cover its
    rule's widths, where a check refutes it beyond that box, or where it bounds the limit on one side only."""
    if certificate is None:
        return Undetermined(NO_CERTIFICATE)
    if len(set(widths)) != len(widths):
        raise ValueError(f"widths {widths} repeat a width")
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
    checks = [(name, full(w, covered), low, high) for name, w, low, high in certificate.checks(t)]
    count = len(contrasts) + len(checks)
    if count and len(rows) < 2:
        raise ValueError("a sampling box needs at least two replicas")
    z = float(stats.t.ppf(1 - tail / max(count, 1), len(rows) - 1)) if count else 0.0
    slack = torch.zeros(len(widths), dtype=rows.dtype) if slack is None else torch.as_tensor(slack, dtype=rows.dtype)

    def box(w):
        c = rows @ w
        return c.mean().item(), z * c.std().item() / math.sqrt(len(c)) + (w.abs() @ slack).item()
    for name, w, low, high in checks:
        mean, radius = box(w)
        if mean - radius > high or mean + radius < low:
            return Undetermined(f"its certificate is contradicted by the widths: the {name} is {mean:.6g} +- "
                                f"{radius:.3g}, outside [{low:.6g}, {high:.6g}] ({certificate.premise().statement})")
    sides = [box(w) for w in contrasts]
    corners = [certificate.bounds(window_t, c) for c in product(*((m - r, m + r) for m, r in sides))]
    lo, hi = min(c[0] for c in corners), max(c[1] for c in corners)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return Undetermined(f"its certificate bounds the limit on one side only ({certificate.premise().statement})")
    if lo > hi:
        return Undetermined(f"its certificate is contradicted by the widths: its bounds cross ({lo:.6g} > {hi:.6g}; "
                            f"{certificate.premise().statement})")
    centre = certificate.bounds(window_t, [m for m, _ in sides])
    stated = (certificate.premise(), KAPPA_SAMPLING_NORMAL) if count else (certificate.premise(),)
    return Bounded((centre[0] + centre[1]) / 2, (lo, hi), 2 * tail if count else 0.0, stated)


def ratio(numerators, denominators) -> Bounded | Undetermined:
    """prod numerators / prod denominators from the means' `Bounded` intervals: their box's projection
    [prod L_n / prod U_d, prod U_n / prod L_d], exact for positive means; coverage by the union bound."""
    sides = (*numerators, *denominators)
    for x in sides:
        if isinstance(x, Undetermined):
            return x
    for x in sides:
        if x.bounds[0] <= 0:
            return Undetermined(f"a mean's interval [{x.bounds[0]:.6g}, {x.bounds[1]:.6g}] is not positive: the "
                                "ratio's projection needs positive means")

    def quotient(pick_n, pick_d):
        return math.prod(pick_n(x) for x in numerators) / math.prod(pick_d(x) for x in denominators)
    return Bounded(quotient(lambda x: x.value, lambda x: x.value),
                   (quotient(lambda x: x.bounds[0], lambda x: x.bounds[1]),
                    quotient(lambda x: x.bounds[1], lambda x: x.bounds[0])),
                   sum(x.miss for x in sides), tuple(dict.fromkeys(s for x in sides for s in x.stated)))
