"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from scipy.special import log_ndtr, ndtr

from . import core
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions
from .closed_forms import INV_SQRT_2PI, Exp, Piecewise
from .errors import DerivationError, FirstStepRefused

# Gaussian expectations: composite Gauss-Legendre over panels that resolve the integrand's own length scale, not a fixed
# set of nodes in z. `GL_ORDER` nodes per panel of width `PANEL` (in units of the length scale of f), on [-TAIL, TAIL],
# panel boundaries also at the declared kinks.
GL_ORDER = 24
PANEL = 1.0
TAIL = 10.0
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(GL_ORDER)


ACTIVATIONS = numpy_functions()      # name -> numpy function (`activations.ACTIVATIONS`)


def _gaussian(fn: str):
    """The registry activation ``fn`` (a family member's key: `activations.key`) whose constants are read at a Gaussian
    input; a floored one (sqrt) has none: its input is floored, not Gaussian."""
    if REGISTRY[fn].floored:
        raise DerivationError(f"{fn}: no Gaussian-input constant: its input is floored at a positive constant "
                              "(`Activation.floored`), not Gaussian")
    return REGISTRY[fn]


def _numpy(fn: str):
    """The numpy function of ``fn`` (`activations.function`)."""
    return function(ACTIVATIONS, fn, lambda activation: activation.numpy)


def _panel_edges(feature: float, breaks) -> np.ndarray:
    """Panel boundaries on [-TAIL, TAIL]: uniform of width PANEL min(1, feature) (a multiple of the grid through 0, so 0 is
    a boundary), plus the given kink locations."""
    width = PANEL * min(1.0, feature)
    half = max(1, math.ceil(TAIL / width))
    edges = np.linspace(-TAIL, TAIL, 2 * half + 1)
    inside = [b for b in breaks if -TAIL < b < TAIL]
    return np.unique(np.concatenate([edges, np.array(inside, dtype=float)])) if inside else edges


def _panel_mean(f, edges: np.ndarray, chunk: int = 4096) -> float:
    """The sum of the panels' Gauss-Legendre rules against the standard normal density, a chunk of panels at a time."""
    total = 0.0
    panels = len(edges) - 1
    for start in range(0, panels, chunk):
        stop = min(start + chunk, panels)
        a, b = edges[start:stop, None], edges[start + 1:stop + 1, None]
        z = 0.5 * (b - a) * _GL_NODES[None, :] + 0.5 * (a + b)
        w = 0.5 * (b - a) * _GL_WEIGHTS[None, :] * np.exp(-0.5 * z * z) * INV_SQRT_2PI
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(f(z), dtype=float)
        total += float(np.sum(w * values))
    return total


def _panel_nodes(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = edges[:-1, None], edges[1:, None]
    z = 0.5 * (b - a) * _GL_NODES + 0.5 * (a + b)
    w = 0.5 * (b - a) * _GL_WEIGHTS * np.exp(-0.5 * z * z) * INV_SQRT_2PI
    return z.reshape(-1), w.reshape(-1)


def gaussian_mean(f, feature: float = 1.0, breaks=(), error: bool = False):
    """Composite Gauss-Legendre estimate of E[f(Z)] for Z ~ N(0, 1).

    ``feature`` controls panel width, ``breaks`` are panel boundaries, and ``error=True`` returns the
    h-versus-h/2 difference.
    """
    if not feature > 0:
        raise ValueError(f"feature must be positive, got {feature}")
    value = _panel_mean(f, _panel_edges(feature, breaks))
    if not error:
        return value
    return value, abs(value - _panel_mean(f, _panel_edges(feature / 2, breaks)))


@dataclass(frozen=True)
class ActivationLaw:
    """The marginal gain * f(rZ), Z standard normal, including its sign and atom at zero."""
    fn: str
    r: float
    gain: float = 1.0

    @property
    def unit_input(self) -> float:
        """A degree-one activation's input scale factors out of every norm."""
        return 1.0 if self.r and _gaussian(self.fn).scale == "homogeneous" else self.r

    def scaled(self, factor: float):
        return replace(self, gain=self.gain * factor) if factor else None

    def through(self, fn):
        """On one half-line a degree-one map is just a scalar, including ReLU after ReLU or abs."""
        if not self.gain:
            raise DerivationError(f"{self.fn}: a zero gain has no activation law to compose {fn} onto")
        outer = _gaussian(fn)
        if outer.scale == "homogeneous" and _gaussian(self.fn).nonnegative:
            return self.scaled(float(outer.numpy(self.gain)) / self.gain)
        return None

    @functools.cached_property
    def facts(self):
        from .step_constants import PointMass

        f, r, gain = _gaussian(self.fn), self.r, self.gain
        rms = abs(gain) * act_rms(self.fn, r)
        mean = gain * act_moment(self.fn, 1, r) / rms if rms and not f.odd else 0.0
        atom = None
        if f.zero_pieces and r:
            mass = sum((math.erf(hi / (r * math.sqrt(2))) - math.erf(lo / (r * math.sqrt(2)))) / 2
                       for lo, hi in f.zero_pieces)
            atom = PointMass(mass, zero=True)
        return mean, dict(rms=rms, abs_mean=abs(gain) * act_abs(self.fn, r), kurt=act_kurtosis(self.fn, r), atom=atom)

    def norm(self, rms: float, k: float) -> float:
        r = self.unit_input
        return rms * (activation_norm(self.fn, r, k) / act_rms(self.fn, r))


def _log_laplace(t, energy, mass):
    """log E exp(-t energy). Resolve 1-L near zero and L itself for large t, even at fractional powers."""
    def integrate(g, rates):
        out = np.zeros_like(rates)
        for start in range(0, len(energy), 1024):
            part = slice(start, start + 1024)
            out += np.einsum("ij,j->i", g(-rates[:, None] * energy[part]), mass[part])
        return out

    with np.errstate(over="ignore", divide="ignore"):
        loss = -integrate(np.expm1, t)
        large = loss > 0.5
        log_l = np.log1p(-np.minimum(loss, 0.5))
        log_l[large] = np.log(integrate(np.exp, t[large]))
    return log_l


def _energy_bracket(fn, r, rms, end):
    """Discrete lower/upper amplitudes in RMS units, with Gaussian cell masses. In the tails take zero
    and the conditional RMS: 1-exp(-t energy) is increasing and concave. Bounds exclude float roundoff."""
    a, f = _gaussian(fn), _numpy(fn)
    half = math.ceil(100 * end * max(1, r))
    edges = np.linspace(-end, end, 2 * half + 1)
    right = -np.diff(ndtr(-edges[half:]))
    tail = 2 * ndtr(-end)
    if a.gaussian is Exp:
        # exp(2rZ) tilts Z to N(2r,1).
        low, high = np.exp(r * edges[:-1]), np.exp(r * edges[1:])
        tail_ms = 2 * math.exp(2 * r * r) * ndtr(2 * r - end)
    else:
        slope = r * a.lipschitz
        error = slope * end / (2 * half) + a.program_excess
        y = np.abs(f(r * (edges[:-1] + edges[1:]) / 2))
        low, high = np.maximum(0, y - error), y + error
        # |f| <= |f(0)| + excess + slope |Z|. Integrate its square by parts.
        intercept = abs(float(f(np.zeros(())))) + a.program_excess
        pdf = INV_SQRT_2PI * math.exp(-end ** 2 / 2)
        tail_ms = (intercept ** 2 + slope ** 2) * tail + 2 * slope * (2 * intercept + end * slope) * pdf
    mass = np.concatenate((right[::-1], right, [tail]))
    return (np.append(low, 0) / rms) ** 2, (np.append(high, math.sqrt(tail_ms / tail)) / rms) ** 2, mass


NORM_TOLERANCE = 0.02
_LOG_STEP = 0.25


def _abs_breaks(g, r: float, breaks: tuple[float, ...]) -> tuple[float, ...]:
    """``breaks`` plus the sign changes of g(r z) between consecutive quadrature nodes (the kinks of |g|), each
    refined by bisection to machine precision. Temporary: `activation_norm` moves onto `gauss_quad.expectations`."""
    z, _ = _panel_nodes(_panel_edges(1.0 / r, breaks))
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(g(r * z), dtype=float)
    roots = []
    for i in np.flatnonzero(np.sign(values[:-1]) * np.sign(values[1:]) < 0):
        a, b = z[i], z[i + 1]
        while True:
            mid = 0.5 * (a + b)
            if mid in (a, b):
                break
            a, b = (mid, b) if np.sign(g(np.array(r * mid))) == np.sign(values[i]) else (a, mid)
        roots.append(float(a))
    return breaks + tuple(roots)


@functools.lru_cache(maxsize=128)
def _norm_grid(fn: str, r: float):
    """One transform and its bracketing transforms for all effective counts."""
    a, f = _gaussian(fn), _numpy(fn)
    # Large t resolves zeros on small scales. Add geometric panels at zeros and kinks.
    breaks = _abs_breaks(f, r, tuple(x / r for x in a.breakpoints))
    width = min(0.125, 1 / r)
    cuts = [x + sign * width * 2.0 ** -j for x in (0.0, *breaks) if abs(x) <= TAIL
            for sign in (-1, 1) for j in range(24)]
    edges = _panel_edges(width, (*breaks, *cuts))
    # For exp the norm tilts Z to r + N(0,1), hence log energy spreads over 2r standard units.
    tilt = 2 * r if a.gaussian is Exp else 0
    if tilt:
        edges = np.append(edges, np.linspace(TAIL, TAIL + tilt, 1 + math.ceil(tilt / width))[1:])
    z, w = _panel_nodes(edges)
    w /= w.sum()
    values = f(r * z)
    rms = math.sqrt(float(w @ (values ** 2)))
    u = np.arange(-120 - 10 * tilt, 96 + 10 * tilt + _LOG_STEP, _LOG_STEP)
    t = np.exp(u)
    low, high, mass = _energy_bracket(fn, r, rms, TAIL + tilt)
    logs = np.stack([_log_laplace(t, (values / rms) ** 2, w), _log_laplace(t, low, mass),
                     _log_laplace(t, high, mass)])
    weights = rms * _LOG_STEP / (2 * math.sqrt(math.pi)) * np.exp(-u / 2)
    return logs, weights, t[0] * float(mass @ high)


def activation_norm(fn: str, r: float, k: float) -> float:
    """E norm of k independent f(rZ) entries, continued by L(t)^k at fractional k (not necessarily a law).
    Integrate (1-L(t)^k)/sqrt(t) against d log t / (2 sqrt(pi)). For any k>0, 1-L^k is increasing concave
    (L log-convex by Hölder), hence a positive mixture of min(t,c). Each such integrand is proportional
    to exp(-|log t - log c|/2). Summing the geometric series, the infinite trapezoid / integral lies
    between a/sinh(a) and a/tanh(a), a=step/4 (peak midway / on a node). Beyond the grid use
    1-L^k <= min(1,k t E energy). Analytic enclosure only; float roundoff is not certified.
    """
    if k <= 0:
        return 0.0
    if not r:
        return math.sqrt(k) * act_abs(fn, r)
    r = abs(r)
    activation = _gaussian(fn)
    unit = ActivationLaw(fn, r).unit_input
    scale, r = r / unit, unit
    # Cap both grids before allocating; exp additionally needs its second-moment tilt in float range.
    if r > 128 or (activation.lipschitz is None and (activation.gaussian is not Exp or r > 10)):
        raise FirstStepRefused(f"{fn}: activation norm grid exceeds budget at RMS {r:g}")
    logs, weights, left = _norm_grid(fn, r)
    value, low, high = -np.expm1(k * logs) @ weights
    a = _LOG_STEP / 4
    tail = (k * left * weights[0] + weights[-1]) / math.expm1(2 * a)
    low, high = low * math.tanh(a) / a, (high + tail) * math.sinh(a) / a
    if not (0 < high * (1 - NORM_TOLERANCE) <= value <= low * (1 + NORM_TOLERANCE)):
        raise FirstStepRefused(f"{fn}: activation norm {scale * value:g} at {k:g} uses only enclosed in "
                               f"[{scale * low:g}, {scale * high:g}]")
    return float(scale * value)


_MAX_HALF_CELLS = 1 << 20   # per refinement; geometric doubling bounds the work over all levels


@functools.lru_cache(maxsize=256)
def mapped_moments(fn: str, center: float, scale: float, inner: str, r: float):
    """Mean, absolute, second and fourth moments of f(center + scale g(rZ)), Z standard Gaussian.
    Bound each composite Gauss value by the midpoint's cell enclosure and the tilted tails. The signed
    mean's absolute error is measured in units of E|f|. Bounds exclude floating-point roundoff."""
    f, g = _gaussian(fn), _gaussian(inner)
    # Relative error cannot certify a zero. Require the whole input range to be in a declared zero piece.
    cap = g.magnitude[2] if g.magnitude is not None else None
    radius = abs(scale) * (cap if cap is not None else math.inf) if scale else 0.0
    low = center if g.nonnegative and scale >= 0 else center - radius
    high = center if g.nonnegative and scale <= 0 else center + radius
    if any(a <= low and high <= b for a, b in f.zero_pieces) or (
            not center and f.zero_at_zero and (not scale or (not r and g.zero_at_zero))):
        return (0.0,) * 4
    p = np.array([1., 1., 2., 4.])
    if f.gaussian is Exp and g.preserves_values:
        # Lognormal, including a shift. Do not square a truncated first-moment estimate.
        with np.errstate(over="ignore"):
            values = np.exp(p * center + 0.5 * (p * scale * r) ** 2)
        if not np.isfinite(values).all():
            raise FirstStepRefused("non-finite lognormal moments")
        return tuple(map(float, values))

    # |Y| <= exp(a + b |Z|): exponential tilting puts the p-th moment's tail beyond p b.
    if f.gaussian is Exp:
        if g.lipschitz is None:
            raise FirstStepRefused(f"no exponential moment bound for {fn} after {inner}")
        offset, slope, _ = g.magnitude
        a, b = center + abs(scale) * offset, abs(scale) * slope * r
        if g.nonnegative and scale < 0:
            a, b = center, 0.0
    else:
        # 1+|z| <= exp(|z|); exp itself needs rate r.
        height, b = (1.0, r) if g.gaussian is Exp else (g.magnitude[0] + g.magnitude[1] * r, 1.0)
        a = math.log(max(np.finfo(float).tiny, f.magnitude[0] + f.magnitude[1] * (abs(center) + abs(scale) * height)))
    if not 0 <= b <= 10:
        raise FirstStepRefused(f"{fn} after {inner}: fourth-moment tilt exceeds the grid budget")
    end = 12 + 4 * b
    n = math.ceil(end * max(2048, 1200 * b))

    def integral(z, width):
        # Variation from the midpoint to either edge: input, then output and Gaussian log density.
        v = g.numpy(r * z)
        x = center + scale * v
        dx = abs(scale) * (v * math.expm1(r * width) if g.gaussian is Exp
                           else g.lipschitz * r * width + (g.program_excess if width else 0))
        log_density = -z * z / 2 + width * (np.abs(z) + width / 2)
        if f.gaussian is Exp:
            # Combine the exponents before evaluation: exp(4x) alone may overflow.
            summed = [np.exp(j * (x + dx) + log_density).sum() for j in p]
        else:
            y = f.numpy(x)
            size = np.abs(y) + f.lipschitz * dx + (f.program_excess if width else 0)
            density = np.exp(log_density)
            summed = [density @ t for t in (y, size, size ** 2, size ** 4)]
        return 2 * h * INV_SQRT_2PI * np.array(summed)

    with np.errstate(over="ignore", invalid="ignore"):
        tails = 2 * np.exp(p * a + (p * b) ** 2 / 2 + log_ndtr(p * b - end))
        while True:
            h = end / (2 * n)
            mid = (np.arange(-n, n) + 0.5) * (2 * h)
            middle = integral(mid, 0)
            shift = h * math.sqrt(3 / 5)
            values = (8 * middle + 5 * (integral(mid - shift, 0) + integral(mid + shift, 0))) / 18
            # The increase in the absolute majorant bounds variation in either direction, also for signed Y.
            variation = integral(mid, h) - middle
            variation[0] = variation[1]
            error = np.abs(values - middle) + variation + tails
            if (np.isfinite(values).all() and values[3] > 0
                    and np.all(error <= NORM_TOLERANCE / 4 * values[[1, 1, 2, 3]])):
                return tuple(map(float, values))
            if n >= _MAX_HALF_CELLS:
                raise FirstStepRefused(f"{fn} after {inner}: mapped activation moment enclosure too wide")
            n = min(2 * n, _MAX_HALF_CELLS)


def gaussian_mean_vector(f, covariance) -> float:
    """E[f(U)] for U ~ N(0, covariance) in dimension k: the `gaussian_mean` rule on each coordinate of a standard
    vector Z, U = L Z with L Lᵀ = covariance an eigen-factor (singular covariances allowed). Tensor product, cost
    (panels * GL_ORDER)^k; one slab per first coordinate keeps memory at (panels * GL_ORDER)^(k-1). ``f`` takes an
    array whose last axis is the k coordinates."""
    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=float))
    if values.min() < -1e-12 * max(abs(values).max(), 1.0):
        raise ValueError(f"covariance is not positive semidefinite (eigenvalue {values.min()})")
    lower = vectors * np.sqrt(np.clip(values, 0, None))
    nodes, weights = _panel_nodes(_panel_edges(1.0, ()))
    rest = lower.shape[0] - 1
    grid, mass = np.zeros((1, 0)), np.ones(1)
    for _ in range(rest):
        grid = np.concatenate([np.repeat(grid, len(nodes), axis=0), np.tile(nodes, len(grid))[:, None]], axis=1)
        mass = np.multiply.outer(mass, weights).reshape(-1)
    total = 0.0
    for z, w in zip(nodes, weights):
        points = np.concatenate([np.full((len(grid), 1), z), grid], axis=1) @ lower.T
        total += w * float(np.sum(mass * np.asarray(f(points), dtype=float)))
    return total


def _forms(fn: str, derivative: bool = False):
    """The closed-form Gaussian expectations of fn (``derivative``: of fn'), None where it has none
    (`Activation.gaussian`)."""
    forms = _gaussian(fn).gaussian
    return None if forms is None else forms.derivative() if derivative else forms


def exact_second_moment(fn: str) -> Fraction | None:
    """c with E[fn(x)^2] = c v for x ~ N(0, v), exactly: the verified core's decision of the activation's half-line
    term squared (`Activation.term`; a family member's at its slope, the float64 slope taken as a rational), None
    without a term, where that moment is not quadratic in sqrt(v) or fails at v = 0, or without the core."""
    term = REGISTRY[fn].term
    if term is None or (answer := core.half_line_moments(f"pow {term} 2")) is None:
        return None
    holds_at_zero, moments = answer
    return moments[2] if holds_at_zero and len(moments) == 3 and not moments[0] and not moments[1] else None


def _quadrature(g, r: float, points: tuple[float, ...]) -> float:
    """E[g(r z)] for z ~ N(0, 1) by `gaussian_mean` at g's length scale 1 / r, panels split at g's kinks ``points`` (in
    g's input)."""
    return gaussian_mean(lambda z: g(r * z), feature=1.0 / r, breaks=tuple(x / r for x in points))


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2): |r| sqrt(c) for a decided second moment E fn(x)^2 = c r^2
    (`exact_second_moment`), else `act_moment`'s square root."""
    if (c := exact_second_moment(fn)) is not None:
        return abs(input_rms) * math.sqrt(c)
    return math.sqrt(act_moment(fn, 2, input_rms))


MOMENT_TOLERANCE = 1e-4     # relative width of certified Gaussian moments read by the engine


def checked(what: str | Callable[[], str], low: Fraction, high: Fraction, unit,
            tolerance: float = MOMENT_TOLERANCE) -> tuple[Fraction, Fraction]:
    """[low, high], refused wider than ``tolerance`` of max(|low|, |high|, ``unit``)."""
    if high - low > Fraction(tolerance) * max(abs(low), abs(high), unit):
        what = what() if callable(what) else what
        raise DerivationError(f"{what} is certified only to [{float(low):.9g}, {float(high):.9g}], wider than "
                              f"{tolerance:g} relative")
    return low, high


def _name(fn: str, derivative: bool) -> str:
    return fn + "'" * derivative


def midpoint(bounds: tuple[Fraction, Fraction]) -> float:
    return float((bounds[0] + bounds[1]) / 2)


def _moment_bound(fn: str, p: int, r: float, derivative: bool = False,
                  tolerance: float = MOMENT_TOLERANCE) -> tuple[Fraction, Fraction]:
    """The verified core's enclosure of E g(x)^p, x ~ N(0, r^2), g = fn (``derivative``: fn'), r > 0
    (`gauss_quad.act_moment_bound`; of the activation's program, not of its `program_excess`), `checked` at
    ``tolerance``: relative for even p (a positive moment), else against `gauss_quad.moment_unit`^p (1 for fn'); refused
    beyond the core's range (input RMS above 2^12, or below 2^-32 where fn(0) = 0) and without the core."""
    from .gauss_quad import act_moment_bound, moment_unit
    _gaussian(fn)
    even = p % 2 == 0
    unit = 0 if even else 1 if derivative else moment_unit(fn, r) ** p
    bounds = act_moment_bound(fn, p, r, tolerance, size=0.0 if even else 1.0, derivative=derivative)
    return checked(f"{_name(fn, derivative)}: E g(x)^{p} at input RMS {r:g}", *bounds, unit, tolerance)


def act_moment_range(fn: str, p: int, input_rms: float = 1.0) -> tuple[float, float]:
    """`_moment_bound` rounded outward to floats; fn(0)^p at input RMS 0."""
    if input_rms == 0:
        value = float(_numpy(fn)(np.array(0.0))) ** p
        return value, value
    low, high = _moment_bound(fn, p, abs(input_rms))
    return math.nextafter(float(low), -math.inf), math.nextafter(float(high), math.inf)


def act_moment(fn: str, p: int, input_rms: float = 1.0) -> float:
    """E[fn(x)^p] for x ~ N(0, input_rms^2): exactly fn(0)^p at input RMS 0; the second moment as decided by the core
    where it is quadratic in the input RMS (`exact_second_moment`, relu's 1/2); else the closed form
    (`Activation.gaussian`); else the midpoint of the core's enclosure (`_moment_bound`)."""
    r = abs(input_rms)
    if r == 0:
        return float(_numpy(fn)(np.array(0.0))) ** p
    if p == 2 and (c := exact_second_moment(fn)) is not None:
        return r * r * c
    forms = _forms(fn)
    if isinstance(forms, Piecewise):
        return forms.moment_at_rms(p, r)
    if forms is not None and (value := forms.moment(p, r * r)) is not None:
        return value
    return midpoint(_moment_bound(fn, p, r))


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs (RMS input_rms) have
    correlation rho: the closed-form kernel where the activation has one, else its certified enclosure's midpoint
    (`_certified_correlation`); 1 at input RMS 0 (both outputs fn(0)), refused there where fn(0) = 0."""
    return _correlation(fn, input_rms, rho, derivative=False)


def _correlation(fn: str, input_rms: float, rho: float, derivative: bool) -> float:
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"{fn}: rho must be in [-1, 1], got {rho}")
    r = abs(input_rms)
    forms = _forms(fn, derivative)
    if r == 0:
        if (_gaussian(fn).derivative_at_zero if derivative else float(_numpy(fn)(np.array(0.0)))) == 0:
            raise DerivationError(f"act_corr_map is undefined for {fn} at zero input RMS" if derivative else
                                  f"{fn}: the correlation is undefined at zero input RMS: both outputs are fn(0) = 0")
        return 1.0
    if forms is None:
        return _certified_correlation(fn, r, rho, derivative)
    variance = r * r
    if variance == 0 and isinstance(forms, Piecewise):
        raise DerivationError(f"{fn}: the correlation input variance underflows")
    norm = forms.moment(2, variance) if derivative else act_moment(fn, 2, r)
    if norm == 0:
        raise DerivationError(f"{fn}: the correlation is undefined: second moment zero")
    return forms.kernel(variance, rho) / norm


def _certified_correlation(fn: str, r: float, rho: float, derivative: bool) -> float:
    """The midpoint of `gauss_quad.act_corr_bound` (of fn' where ``derivative``), read by `correlation_midpoint`."""
    from .gauss_quad import act_corr_bound
    name = f"{fn}'" if derivative else fn
    return correlation_midpoint(f"{name}: the correlation map at input RMS {r:g}, rho {rho:g}",
                                *act_corr_bound(fn, r, rho, derivative=derivative))


def correlation_midpoint(what: str, low, high) -> float:
    """The midpoint of an enclosure [low, high] of a correlation (high <= 1), its sign resolved: refused where it holds
    0 unless it is exactly 0, or where its width exceeds `MOMENT_TOLERANCE` times the least |h| and |1 - h| over it."""
    if low <= 0 <= high and (low, high) != (0, 0):
        raise DerivationError(f"{what}: the sign is not resolved: its enclosure [{float(low):.9g}, {float(high):.9g}] "
                              "holds 0")
    if high - low > MOMENT_TOLERANCE * min(abs(low), abs(high), 1 - high):
        raise DerivationError(f"{what} is enclosed only in [{float(low):.9g}, {float(high):.9g}] (width "
                              f"{float(high - low):.3g}), wider than {MOMENT_TOLERANCE:g} of its least |h|, |1 - h|")
    return float((low + high) / 2)


def scalar_moments(label: str, f, input_rms: float, rho: float, points: tuple[float, ...] = (),
                   ms: float | None = None) -> tuple[float, float]:
    """RMS and `act_corr` of a vectorised scalar function ``f`` (``label`` names it in errors) not smooth at the inputs
    ``points``, by `act_rms`'s quadrature unless its mean square ``ms`` is given."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"{label}: rho must be in [-1, 1], got {rho}")
    r = abs(input_rms)
    if r == 0:
        value = abs(float(f(np.zeros(1))[0]))
        if value == 0:
            raise DerivationError(f"{label}: the correlation is undefined at zero input RMS")
        return value, 1.0
    if ms is None:
        ms = _quadrature(lambda x: f(x) ** 2, r, points)
    if ms == 0:
        raise DerivationError(f"{label}: the correlation is undefined: second moment zero")
    return math.sqrt(ms), _act_corr_value(label, f, r, rho, points, ms)


def _act_corr_value(label: str, g, r: float, rho: float, points: tuple[float, ...], norm: float,
                    operation: str = "act_corr") -> float:
    """Correlation of ``g(r Z)`` with ``g(r Z')``, Z' = rho Z + c W: for each outer node z the inner integral over
    w' = rho z + c W runs on panels around rho z of width min(c, 1 / r) split at g's kinks ``points`` (in g's
    input), so no panel straddles the kink line of the second factor; the outer panels resolve where it crosses one."""
    breaks = tuple(x / r for x in points)
    mean = gaussian_mean(lambda z: g(r * z), feature=1.0 / r, breaks=breaks)
    if rho == 0:
        return mean ** 2 / norm
    if rho == 1:
        return 1.0
    if rho == -1:
        cross = gaussian_mean(lambda z: g(r * z) * g(-r * z), feature=1.0 / r, breaks=breaks)
        return cross / norm

    conditional = math.sqrt(1.0 - rho * rho)
    # the inner integral moves across a kink b of the second factor within c / |rho| of z = b / rho: geometric edges
    # there resolve the crossing whatever c is
    edges = _panel_edges(1.0 / r, breaks + tuple(b / rho + m * conditional / abs(rho) for b in breaks
                                                 for m in (-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0)))
    width = PANEL * min(conditional, 1.0 / r)
    half = max(1, math.ceil(TAIL * conditional / width))
    if (len(edges) - 1) * GL_ORDER > 20_000 or 2 * half + len(breaks) > 2_000:
        return _scaled_corr(operation, label, points, g, r, rho, conditional, math.sqrt(norm))

    nodes, weights = _panel_nodes(edges)
    offsets = conditional * np.linspace(-TAIL, TAIL, 2 * half + 1)
    cross = 0.0
    chunk = max(1, 2 ** 20 // ((2 * half + 1 + len(breaks)) * GL_ORDER))    # ~8 MB per array
    for first in range(0, len(nodes), chunk):
        z = nodes[first:first + chunk, None]
        centre = rho * z
        kinks = np.clip(np.array(breaks, dtype=float)[None, :], centre + offsets[0], centre + offsets[-1])
        inner = np.sort(np.concatenate([centre + offsets[None, :], kinks], axis=1), axis=1)
        a, b = inner[:, :-1, None], inner[:, 1:, None]
        w = 0.5 * (b - a) * _GL_NODES + 0.5 * (a + b)                       # (outer, panel, node)
        mass = 0.5 * (b - a) * _GL_WEIGHTS * np.exp(-0.5 * ((w - centre[:, :, None]) / conditional) ** 2) \
            * INV_SQRT_2PI / conditional
        values = (mass * g(r * w)).sum(axis=(1, 2))
        cross += float(np.sum(weights[first:first + chunk] * g(r * z[:, 0]) * values))
    return cross / norm


def _scaled_corr(operation: str, label: str, points, f, r: float, rho: float, conditional: float,
                 rms: float) -> float:
    """Integrate in activation coordinates, where every activation feature has O(1) width."""
    from scipy.integrate import quad    # scipy.integrate loads scipy.optimize: not at the root import
    bound = r * TAIL
    landmarks = {0.0}
    for point in points:
        landmarks.update((point - PANEL, point, point + PANEL))
    # Smooth activations also have their transition at the origin. These boundaries prevent an adaptive rule on a
    # domain of width O(r) from sampling only its saturated tails.
    for width in (PANEL, 2 * PANEL, 4 * PANEL, 8 * PANEL, 16 * PANEL, 32 * PANEL):
        landmarks.update((-width, width))
    edges = [-bound, *sorted(point for point in landmarks if -bound < point < bound), bound]
    scale = 1.0 / (2.0 * math.pi * r * r * conditional * rms * rms)
    variance = 2.0 * r * r * conditional * conditional
    value = 0.0
    error = 0.0

    for x0, x1 in zip(edges, edges[1:]):
        def outer(x: float) -> float:
            inner = 0.0
            conditional_width = r * conditional
            y_edges = sorted(set(edges) | {
                rho * x + multiple * conditional_width
                for multiple in (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)
                if -bound < rho * x + multiple * conditional_width < bound
            })
            for y0, y1 in zip(y_edges, y_edges[1:]):
                part, _ = quad(
                    lambda y: float(f(y)) * math.exp(-(x * x - 2.0 * rho * x * y + y * y) / variance),
                    y0,
                    y1,
                    epsabs=1e-9,
                    epsrel=1e-8,
                    limit=200,
                )
                inner += part
            return float(f(x)) * inner * scale

        part, part_error = quad(outer, x0, x1, epsabs=1e-10, epsrel=1e-8, limit=200)
        value += part
        error += part_error

    if not math.isfinite(value) or error > 1e-6:
        raise RuntimeError(
            f"{operation} quadrature failed for {label}, input_rms={r}, rho={rho}: "
            f"value={value:.3g}, estimated absolute error={error:.3g}"
        )
    return value


def act_corr_map(fn: str, input_rms: float, derivative: bool = False):
    """The vectorised map rho -> E[g(x) g(y)] / E[g(x)^2] of an activation's output correlation (``derivative``: of its
    backward factor fn'(x)) from its inputs' (Mehler's formula; h(1) = 1): `act_corr`'s values: from a closed form
    where one exists, else certified (each nonzero value of certified sign, 0 only where certified exactly 0), the
    derivative's too, of the program's exact derivative (`gauss_quad.Program.derivative`; not of torch's backward
    where the activation has a `program_excess`: softplus above its threshold, where torch's derivative is exactly 1);
    refused where the derivative has a kink inside a cell or the activation has no program."""
    cache = {}

    def scalar(rho: float) -> float:
        if rho not in cache:
            cache[rho] = _correlation(fn, input_rms, rho, derivative)
        return cache[rho]

    def mapped(rho):
        values = np.asarray(rho, dtype=float)
        if values.ndim == 0:
            return scalar(float(values))
        return np.array([scalar(float(value)) for value in values.flat]).reshape(values.shape)

    return mapped


# ----- first-step coefficients (`step_constants`): the Gaussian expectations a backward pass and a step read -----------------

def act_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn(x)| for x ~ N(0, input_rms^2): the mean absolute value of an activation's output, which a sign step's gain on
    the next layer's weights reads (`step_constants`). The closed form where there is one, else the midpoint of the
    verified core's enclosure (`_abs`)."""
    r = abs(input_rms)
    if r == 0:
        return abs(float(_numpy(fn)(np.array(0.0))))
    forms = _forms(fn)
    if forms is not None and (value := forms.abs_mean(r)) is not None:
        return value
    return _abs(fn, r, derivative=False)


def _abs(fn: str, r: float, derivative: bool) -> float:
    """The midpoint of the core's enclosure of E |g(x)|, g = fn (``derivative``: fn'), `gauss_quad.act_abs_bound`,
    `checked` relative to itself; refused without the core."""
    from .gauss_quad import act_abs_bound
    _gaussian(fn)
    return midpoint(checked(f"{_name(fn, derivative)}: E |g(x)| at input RMS {r:g}",
                              *act_abs_bound(fn, r, derivative=derivative), 0))


def _derivative_moment(fn: str, p: int, r: float) -> float:
    """E[fn'(x)^p] for x ~ N(0, r^2): the closed form, else the midpoint of the core's enclosure (`_moment_bound`)."""
    forms = _forms(fn, derivative=True)
    if isinstance(forms, Piecewise):
        return forms.moment_at_rms(p, r)
    if forms is not None and (value := forms.moment(p, r * r)) is not None:
        return value
    return midpoint(_moment_bound(fn, p, r, derivative=True))


def act_derivative_rms(fn: str, input_rms: float = 1.0) -> float:
    """sqrt(E fn'(x)^2) for x ~ N(0, input_rms^2): the factor by which an activation's backward map (multiplication by
    fn'(x), independent of the incoming gradient) scales the RMS of a gradient; torch's fn'(0) at input RMS 0."""
    r = abs(input_rms)
    if r == 0:
        return abs(_gaussian(fn).derivative_at_zero)
    return math.sqrt(_derivative_moment(fn, 2, r))


@functools.lru_cache(maxsize=64)
def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At zero logits (a muP readout at init: the logit scale tends
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise a certified row moment."""
    from .softmax_moments import row_moments
    if classes == 1:
        return 0.0
    if logit_rms == 0:
        return (classes - 1) / classes ** 2
    return row_moments(classes, 0, logit_rms, 2).read({((2,), 0): 1, ((), 0): Fraction(classes - 2, classes ** 2)})


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    r = abs(input_rms)
    if r == 0:
        return abs(_gaussian(fn).derivative_at_zero)
    forms = _forms(fn, derivative=True)
    if forms is not None and (value := forms.abs_mean(r)) is not None:
        return value
    return _abs(fn, r, derivative=True)


def _kurtosis(fn: str, r: float, derivative: bool) -> float:
    """E g^4 / (E g^2)^2, g = fn (``derivative``: fn'), at x ~ N(0, r^2), r > 0: from closed forms in floats, else the
    midpoint of the quotient of the moments' enclosures, each `_moment_bound` at a quarter of `MOMENT_TOLERANCE` (the
    quotient's relative width is then below 1 - (1 - t/4)^3 < 3t/4); refused where E g^2 is not certified positive."""
    forms = _forms(fn, derivative)
    if forms is not None and None not in (m := [forms.moment(2, r * r), forms.moment(4, r * r)]):
        if not derivative and (c := exact_second_moment(fn)) is not None:
            m[0] = r * r * c
        if m[0] <= 0:
            raise DerivationError(f"{_name(fn, derivative)}: kurtosis undefined: E g(x)^2 = 0 at input RMS {r:g}")
        return m[1] / m[0] ** 2
    (lo2, hi2), (lo4, hi4) = (_moment_bound(fn, p, r, derivative, MOMENT_TOLERANCE / 4) for p in (2, 4))
    if lo2 <= 0:
        raise DerivationError(f"{_name(fn, derivative)}: kurtosis undefined: E g(x)^2 is not certified positive at "
                              f"input RMS {r:g}")
    return midpoint((lo4 / hi2 ** 2, hi4 / lo2 ** 2))


def act_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn(x)^4 / (E fn(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis of an activation's output (3 for the identity),
    `_kurtosis`; at input RMS 0 1 where fn(0) != 0, else the input's 3."""
    r = abs(input_rms)
    if r == 0:
        return 1.0 if float(_numpy(fn)(np.array(0.0))) else 3.0
    return _kurtosis(fn, r, derivative=False)


def act_derivative_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn'(x)^4 / (E fn'(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis factor a gradient picks up passing back through
    an activation (independent factors multiply kurtoses; relu's 0/1 mask has 2), `_kurtosis`; 1 at input RMS 0."""
    r = abs(input_rms)
    if r == 0:
        return 1.0
    return _kurtosis(fn, r, derivative=True)
