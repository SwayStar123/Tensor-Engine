"""Expectations of square roots enclosed in arb ball arithmetic (python-flint) end to end: `acb.integral` is rigorous
for integrands that honour its ``analytic`` flag (every square root here does), and the cut tails are bounded in arb."""
from __future__ import annotations

import math

from .errors import DerivationError

PRECISION = 96      # arb working bits: 53 for the float plus the integrator's losses (widths are checked, `determined`)
EDGE = 16           # |z| beyond which a standard Gaussian integrand is bounded, not integrated (phi(16) < 1e-55)


def determined(ball, what: str, scale: float | None = None) -> float:
    """The float nearest the ball's midpoint; refused where the radius exceeds half the float spacing at ``scale``
    (None: at that float), so that the float is within one spacing of every point of the enclosure."""
    mid = float(ball.mid())
    if not float(ball.rad()) <= math.ulp(mid if scale is None else scale) / 2:
        raise DerivationError(f"{what}: its enclosure {ball} is wider than the float spacing")
    return mid


def integral(integrand, ends):
    """The real part of Int integrand over consecutive ``ends`` (`acb.integral`, the integrand honouring ``analytic``)."""
    from flint import acb, arb
    return sum((acb.integral(integrand, a, b).real for a, b in zip(ends, ends[1:])), arb(0))


INTERPOLATION = "the mean root energy of an interpolation"


def interpolation_root(s: float, ma: float, mb: float) -> float:
    """E sqrt((1 - sZ)^2 ma + (sZ)^2 mb), Z standard normal (an interpolation a + w (b - a) of independent Gaussians of
    mean squares ``ma``, ``mb`` given the weight w = sZ, `Lerp.first_step`): integrated over |z| <= EDGE, split at the
    real part of the square root's branch points (on the line where ma mb = 0); the tails are below
    2 (sqrt(ma) Q(EDGE) + s (sqrt(ma) + sqrt(mb)) phi(EDGE)), Q the normal upper tail."""
    from flint import arb, ctx
    if min(s, ma, mb) < 0:
        raise ValueError("a weight spread and mean squares must be nonnegative")
    with ctx.workprec(PRECISION):
        s, ma, mb = arb(s), arb(ma), arb(mb)
        if s == 0 or ma + mb == 0:
            return determined(ma.sqrt(), INTERPOLATION)
        scale = ma + mb                 # homogeneous of degree 1/2: integrated at unit ma + mb (the tolerance is absolute)
        ma, mb = ma / scale, mb / scale

        def integrand(z, analytic):
            return ((1 - s * z) ** 2 * ma + (s * z) ** 2 * mb).sqrt(analytic=analytic) * (-z * z / 2).exp()
        edge = arb(EDGE)
        cut = (ma / (s * (ma + mb))).mid()
        ends = [-edge, cut, edge] if cut < edge else [-edge, edge]
        body = integral(integrand, ends)
        normal = (2 * arb.pi()).sqrt()
        tail = 2 * (ma.sqrt() * (edge / arb(2).sqrt()).erfc() / 2
                    + s * (ma.sqrt() + mb.sqrt()) * (-edge * edge / 2).exp() / normal)
        return determined(scale.sqrt() * (body / normal + arb(0).union(tail)), INTERPOLATION)
