"""Expectations of square roots enclosed in arb ball arithmetic (python-flint) end to end: `acb.integral` is rigorous
for integrands that honour its ``analytic`` flag (every square root here does), and the cut tails are bounded in arb.
The mean norm of i.i.d. entries reads their energy's Laplace transform (`laplace_root`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache

from .errors import DerivationError
from .gaussian_forms import Piecewise, _arb, _Phi, _truncated_moments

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


NORM_TAIL = 64      # the largest u = log v integrated before the tail bound (V = e^64; wider tails refuse, `determined`)


@dataclass(frozen=True)
class GaussianImage:
    """The law of f(rZ) up to scale, Z standard normal and f a declared form (`Activation.gaussian_form`): its energy's
    Laplace transform is enclosed in arb where f is piecewise linear (`enclosed`)."""
    form: object
    r: float

    @property
    def enclosed(self) -> bool:
        return isinstance(self.form, Piecewise) and all(len(p) <= 2 for p in self.form.pieces)

    def _pieces(self):
        """(lo, hi, alpha, b) per piece: f(rz) = alpha z + b for z in [lo, hi] (None: infinite)."""
        from flint import arb
        r = arb(self.r)
        edges = [None, *(_arb(e) / r for e in self.form.edges), None]
        for lo, hi, p in zip(edges, edges[1:], self.form.pieces):
            yield lo, hi, (_arb(p[1]) * r if len(p) == 2 else arb(0)), (_arb(p[0]) if p else arb(0))

    @cached_property
    def moments(self):
        """(E f(rZ)^2, E f(rZ)^4)."""
        from flint import arb
        second, fourth = arb(0), arb(0)
        for lo, hi, a, b in self._pieces():
            m = _truncated_moments(lo, hi, 5)
            second += a * a * m[2] + 2 * a * b * m[1] + b * b * m[0]
            fourth += sum(math.comb(4, j) * a ** j * b ** (4 - j) * m[j] for j in range(5))
        return second, fourth

    def zero(self):
        """P(f(rZ) = 0): the mass of the pieces identically 0."""
        from flint import arb
        return sum((_truncated_moments(lo, hi, 1)[0] for lo, hi, a, b in self._pieces() if a == 0 and b == 0), arb(0))

    def laplace(self, t, analytic: bool):
        """E exp(-t w), w = f(rZ)^2 / E f(rZ)^2, for a complex ball t: a constant piece b gives exp(-tau b^2) times its
        mass, tau = t / E f^2; a sloped one, completing the square, exp(-tau b^2 / A) / sqrt(A) (Phi(w_hi) - Phi(w_lo)),
        A = 1 + 2 tau alpha^2, w = sqrt(A) z + 2 tau alpha b / sqrt(A) (non-finite where a square root is not analytic,
        with ``analytic``). For |tau| > 1, tau's magnitude is factored out, sqrt(A) = sqrt(tau) sqrt(1 / tau +
        2 alpha^2), so that w = sqrt(tau) (z / tau + 2 alpha (alpha z + b)) / sqrt(1 / tau + 2 alpha^2) does not cancel."""
        from flint import acb, arb
        tau = t / self.moments[0]
        large = abs(tau) > 1
        out = acb(0)
        for lo, hi, a, b in self._pieces():
            if a == 0:
                out += (-tau * b * b).exp() * ((1 if hi is None else _Phi(hi)) - (0 if lo is None else _Phi(lo)))
                continue
            if large:
                half, q = _root(tau, analytic), _root(1 / tau + 2 * a * a, analytic)
                root, scale = half * q, (-b * b / (1 / tau + 2 * a * a)).exp()
            else:
                root = _root(1 + 2 * tau * a * a, analytic)
                scale = (-b * b * tau / (1 + 2 * tau * a * a)).exp()

            def cdf(z, end):        # Phi(w) at an edge z (None: the end's value, 0 or 1)
                if z is None:
                    return end
                w = half * (z / tau + 2 * a * (a * z + b)) / q if large else (z + 2 * tau * a * (a * z + b)) / root
                return (-w / arb(2).sqrt()).erfc() / 2
            out += scale * (cdf(hi, 1) - cdf(lo, 0)) / root
        return out


def _root(x, analytic: bool):
    """sqrt(x) for a complex ball, as exp(log(x) / 2): tighter than `acb.sqrt` on balls about the real line (non-finite
    on the branch cut, with ``analytic``)."""
    return (x.log(analytic=analytic) / 2).exp()


GAUSSIAN = GaussianImage(Piecewise((), ((0, 1),)), 1.0)     # Z itself


@lru_cache(maxsize=256)
def laplace_root(law: GaussianImage, k: int) -> float:
    """E sqrt(w_1 + ... + w_k) for i.i.d. unit-mean energies of an enclosed ``law``, from E sqrt(S) =
    (2 sqrt(pi))^-1 Int_0^inf (1 - L(t)^k) t^-3/2 dt, L the energy's Laplace transform, at t = e^(2u): the integral
    over [u0, u1] by `acb.integral`; below u0, as t E S - t^2 E S^2 / 2 <= 1 - L^k <= t E S (E S = k,
    E S^2 = k^2 + k nu, nu the variance of w), in [2k e^u0 - (k^2 + k nu) e^(3 u0) / 3, 2k e^u0]; above, with L
    decreasing to the atom p0 = P(w = 0), in [2 (1 - L(e^(2 u1))^k) e^-u1, 2 (1 - p0^k) e^-u1]."""
    from flint import acb, arb, ctx
    if not law.enclosed:
        raise DerivationError(f"the energy law of {law.form} has no enclosed Laplace transform")
    if k < 1:
        raise ValueError("a norm needs at least one entry")
    with ctx.workprec(PRECISION):
        target = arb(2) ** -NORM_TAIL * arb(k).sqrt()       # E sqrt(S) <= sqrt(k): each tail's width within 2^-64 of it
        second, fourth = law.moments
        spread = k * k + k * (fourth / second ** 2 - 1)     # E S^2
        start = math.floor(float((3 * target / spread).log().lower()) / 3)
        low = arb(start)
        atom = law.zero() ** k
        for high in range(8, NORM_TAIL + 1, 8):
            far = 2 * (-arb(high)).exp()
            upper = far * (1 - law.laplace(acb((2 * arb(high)).exp()), False).real ** k)
            if upper - far * (1 - atom) > 0:
                raise DerivationError(f"the energy law of {law.form} declares an atom above its Laplace transform")
            if (far * (1 - atom) - upper).upper() <= target:
                break

        def integrand(u, analytic):
            return 2 * (1 - law.laplace((2 * u).exp(), analytic) ** k) * (-u).exp()
        body = integral(integrand, [arb(u) for u in range(start, high + 1)])     # unit steps: small ellipses
        near = 2 * k * low.exp()
        tails = (near - spread * (3 * low).exp() / 3).union(near) + upper.union(far * (1 - atom))
        return determined((body + tails) / (2 * arb.pi().sqrt()), f"the mean norm of {k} entries of {law}")
