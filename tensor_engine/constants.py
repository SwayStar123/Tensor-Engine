"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np

from . import core
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions
from .closed_forms import INV_SQRT_2PI, Piecewise
from .errors import DerivationError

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


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2): |r| sqrt(c) for a decided second moment E fn(x)^2 = c r^2
    (`exact_second_moment`), else `act_moment`'s square root."""
    if (c := exact_second_moment(fn)) is not None:
        return abs(input_rms) * math.sqrt(c)
    return math.sqrt(act_moment(fn, 2, input_rms))


MOMENT_TOLERANCE = 1e-4     # relative width of certified Gaussian moments read by the engine


def _checked(what: str, low: Fraction, high: Fraction, unit,
             tolerance: float = MOMENT_TOLERANCE) -> tuple[Fraction, Fraction]:
    """[low, high], refused wider than ``tolerance`` of max(|low|, |high|, ``unit``)."""
    if high - low > tolerance * max(abs(low), abs(high), unit):
        raise DerivationError(f"{what} is certified only to [{float(low):.9g}, {float(high):.9g}], wider than "
                              f"{tolerance:g} relative")
    return low, high


def _name(fn: str, derivative: bool) -> str:
    return fn + "'" * derivative


def _midpoint(bounds: tuple[Fraction, Fraction]) -> float:
    return float((bounds[0] + bounds[1]) / 2)


def _moment_bound(fn: str, p: int, r: float, derivative: bool = False,
                  tolerance: float = MOMENT_TOLERANCE) -> tuple[Fraction, Fraction]:
    """The verified core's enclosure of E g(x)^p, x ~ N(0, r^2), g = fn (``derivative``: fn'), r > 0
    (`gauss_quad.act_moment_bound`; of the activation's program, not of its `program_excess`), `_checked` at
    ``tolerance``: relative for even p (a positive moment), else against `gauss_quad.moment_unit`^p (1 for fn'); refused
    beyond the core's range (input RMS above 2^12, or below 2^-32 where fn(0) = 0) and without the core."""
    from .gauss_quad import act_moment_bound, moment_unit
    _gaussian(fn)
    even = p % 2 == 0
    unit = 0 if even else 1 if derivative else moment_unit(fn, r) ** p
    bounds = act_moment_bound(fn, p, r, tolerance, size=0.0 if even else 1.0, derivative=derivative)
    return _checked(f"{_name(fn, derivative)}: E g(x)^{p} at input RMS {r:g}", *bounds, unit, tolerance)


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
    if forms is not None and (value := forms.moment(p, r * r)) is not None:
        return value
    return _midpoint(_moment_bound(fn, p, r))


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


def program_moments(what: str, b, slots, box, scale: float = 1.0) -> tuple[float, ...]:
    """The checked midpoints of a Gaussian program's expectations, relative to each moment itself."""
    from .gauss_quad import expectations
    bounds = expectations(b, slots, scale, tolerance=MOMENT_TOLERANCE, box=box)
    return tuple(_midpoint(_checked(f"{what} (slot {k})", *interval, 0))
                 for k, interval in zip(slots, bounds, strict=True))


def scalar_moments(label: str, f, input_rms: float, rho: float, program, points=()) -> tuple[float, float]:
    """RMS and correlation of a scalar map. Only a nondegenerate Gaussian pair needs the executor f and kink
    locations ``points`` for quadrature; one-dimensional expectations read the map's program."""
    from .gauss_quad import ODD, Program, parities, rms_range
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"{label}: rho must be in [-1, 1], got {rho}")
    r = abs(input_rms)
    if r == 0:
        value = abs(float(f(np.zeros(1))[0]))
        if value == 0:
            raise DerivationError(f"{label}: the correlation is undefined at zero input RMS")
        return value, 1.0

    b = Program()
    x = b.mul(b.param(0), b.var())
    y = program(b, x)
    box = (rms_range(r),)
    what = f"{label} at input RMS {r:g}"

    # Refine the second moment independently: its midpoint must not depend on rho.
    def moment(name, slot):
        value, = program_moments(f"{what}: {name}", b, [slot], box, r)
        return value

    ms = moment("second moment", b.sq(y))
    if ms == 0:
        raise DerivationError(f"{label}: the correlation is undefined: second moment zero")
    if rho == 0:
        odd = parities(tuple(b.instructions), (y,)) == (ODD,)
        mean = 0.0 if odd else moment("mean", y)
        corr = mean ** 2 / ms
    elif rho == -1:
        cross = b.mul(y, program(b, b.neg(x)))
        corr = moment("reflected product", cross) / ms
    elif rho == 1:
        corr = 1.0
    else:
        corr = _act_corr_value(label, f, r, rho, points, ms)
    if not -1 <= corr <= 1:
        raise DerivationError(f"{what}, rho {rho}: correlation {corr} outside [-1, 1] after normalising "
                              "by the certified second moment's midpoint")
    return math.sqrt(ms), corr


def _act_corr_value(label: str, g, r: float, rho: float, points: tuple[float, ...], norm: float,
                    operation: str = "act_corr") -> float:
    """Correlation of ``g(r Z)`` with ``g(r Z')``, Z' = rho Z + c W: for each outer node z the inner integral over
    w' = rho z + c W runs on panels around rho z of width min(c, 1 / r) split at g's kinks ``points`` (in g's
    input), so no panel straddles the kink line of the second factor; the outer panels resolve where it crosses one."""
    breaks = tuple(x / r for x in points)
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
    if forms is not None and (value := forms.abs_mean(r * r)) is not None:
        return value
    return _abs(fn, r, derivative=False)


def _abs(fn: str, r: float, derivative: bool) -> float:
    """The midpoint of the core's enclosure of E |g(x)|, g = fn (``derivative``: fn'), `gauss_quad.act_abs_bound`,
    `_checked` relative to itself; refused without the core."""
    from .gauss_quad import act_abs_bound
    _gaussian(fn)
    return _midpoint(_checked(f"{_name(fn, derivative)}: E |g(x)| at input RMS {r:g}",
                              *act_abs_bound(fn, r, derivative=derivative), 0))


def _derivative_moment(fn: str, p: int, r: float) -> float:
    """E[fn'(x)^p] for x ~ N(0, r^2): the closed form, else the midpoint of the core's enclosure (`_moment_bound`)."""
    forms = _forms(fn, derivative=True)
    if forms is not None and (value := forms.moment(p, r * r)) is not None:
        return value
    return _midpoint(_moment_bound(fn, p, r, derivative=True))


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
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 exactly
    (`softmax_moments.row_moments`, within its `TOLERANCE`)."""
    from .softmax_moments import row_moments
    if classes == 1:
        return 0.0
    if logit_rms == 0:
        return (classes - 1) / classes ** 2
    sum_p2 = classes * row_moments(classes, 0, logit_rms, 2).table[(2,), 0]
    return (sum_p2 - 2.0 / classes + 1.0) / classes


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    r = abs(input_rms)
    if r == 0:
        return abs(_gaussian(fn).derivative_at_zero)
    forms = _forms(fn, derivative=True)
    if forms is not None and (value := forms.abs_mean(r * r)) is not None:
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
    return _midpoint((lo4 / hi2 ** 2, hi4 / lo2 ** 2))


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
