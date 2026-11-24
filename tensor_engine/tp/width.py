"""Width certificates: derived bounds on a mean's width limit, which its values at finitely many virtual widths do not
identify (P411). A certificate's `bounds` is the mean's width limit with its coverage; `ratio` projects positive means
onto a ratio of products. Only certificates a derivation supplies live here: `Limit`, a limit derived directly (the
reviewed rules that read the widths, e.g. derivative or remainder bounds, wait for a derivation to supply one)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..assumptions import Stated, width_certificate
from ..sde import Undetermined

NO_CERTIFICATE = "no derived width certificate: three widths do not identify the limit (P411)"


@dataclass(frozen=True)
class Bounded:
    """A width limit's ``value`` and ``bounds``, covered with probability at least 1 - ``miss``; ``stated`` what they
    rest on."""
    value: float
    bounds: tuple[float, float]
    miss: float
    stated: tuple[Stated, ...]


@dataclass(frozen=True)
class Limit:
    """The width limit in [``lower``, ``upper``], derived from the limit directly (``source``): reads no width."""
    lower: float
    upper: float
    source: str

    def __post_init__(self):
        if not self.lower <= self.upper:
            raise ValueError(f"lower {self.lower} <= upper {self.upper}")

    def bounds(self) -> Bounded:
        premise = width_certificate(f"limit in [{self.lower:.6g}, {self.upper:.6g}]", self.source)
        return Bounded((self.lower + self.upper) / 2, (self.lower, self.upper), 0.0, (premise,))


def ratio(numerators, denominators) -> Bounded | Undetermined:
    """prod numerators / prod denominators from the means' `Bounded` intervals: their box's projection
    [prod L_n / prod U_d, prod U_n / prod L_d] for positive means, each end rounded outward one ulp per operation;
    coverage by the union bound."""
    sides = (*numerators, *denominators)
    for x in sides:
        if isinstance(x, Undetermined):
            return x
    for x in sides:
        if x.bounds[0] <= 0:
            return Undetermined(f"a mean's interval [{x.bounds[0]:.6g}, {x.bounds[1]:.6g}] is not positive: the "
                                "ratio's projection needs positive means")

    def quotient(pick_n, pick_d, toward=None):
        out = 1.0
        for x in numerators:
            out = out * pick_n(x)
            out = out if toward is None else math.nextafter(out, toward)
        for x in denominators:
            out = out / pick_d(x)
            out = out if toward is None else math.nextafter(out, toward)
        return out
    return Bounded(quotient(lambda x: x.value, lambda x: x.value),
                   (quotient(lambda x: x.bounds[0], lambda x: x.bounds[1], -math.inf),
                    quotient(lambda x: x.bounds[1], lambda x: x.bounds[0], math.inf)),
                   sum(x.miss for x in sides), tuple(dict.fromkeys(s for x in sides for s in x.stated)))
