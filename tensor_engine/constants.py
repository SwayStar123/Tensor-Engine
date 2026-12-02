"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy.integrate import quad

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions, resolve
from .assumptions import Stated
from .errors import DerivationError
from .gaussian_forms import certified_corr

# Gaussian expectations: composite Gauss-Legendre over panels that resolve the integrand's own length scale, not a fixed
# set of nodes in z. `GL_ORDER` nodes per panel of width `PANEL` (in units of the length scale of f), on [-TAIL, TAIL],
# panel boundaries also at the declared kinks.
GL_ORDER = 24
PANEL = 1.0
TAIL = 10.0
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(GL_ORDER)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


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


def _derivative(fn: str):
    """Autograd of the executable definition, including its choices at kinks."""
    import torch

    execute = resolve(_gaussian(fn).torch)

    def derivative(x):
        with torch.enable_grad():
            z = torch.tensor(np.asarray(x), dtype=torch.float64, requires_grad=True)
            y = execute(z)
            (dy,) = torch.autograd.grad(y.sum(), z)
        return dy.detach().numpy()

    return derivative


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
        w = 0.5 * (b - a) * _GL_WEIGHTS[None, :] * np.exp(-0.5 * z * z) * _INV_SQRT_2PI
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(f(z), dtype=float)
        total += float(np.sum(w * values))
    return total


def _panel_nodes(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = edges[:-1, None], edges[1:, None]
    z = 0.5 * (b - a) * _GL_NODES + 0.5 * (a + b)
    w = 0.5 * (b - a) * _GL_WEIGHTS * np.exp(-0.5 * z * z) * _INV_SQRT_2PI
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


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2). Exact for an exponential (its MGF) and for an activation that declares
    its second moment (`Activation.second_moment_claim`, e.g. relu: claims.ACT_RELU_FORWARD, E[relu(z)^2] = 1 / 2);
    the others by composite Gauss-Legendre quadrature at the activation's own length scale (`gaussian_mean`), with no
    certified error bound."""
    declared = _gaussian(fn)
    if declared.exponential_rate is not None:
        return math.exp((declared.exponential_rate * input_rms) ** 2)
    claim = declared.second_moment_claim
    if claim is not None:
        return input_rms * math.sqrt(float(getattr(claims, claim).value("second_moment")))
    return math.sqrt(act_moment(fn, 2, input_rms))


def act_moment(fn: str, p: int, input_rms: float = 1.0) -> float:
    """Gaussian moments from declared exponential structure or scale-aware quadrature; degenerate inputs are exact."""
    r = abs(input_rms)
    rate = _gaussian(fn).exponential_rate
    if rate is not None:
        return math.exp((p * rate * r) ** 2 / 2)
    f = _numpy(fn)
    if r == 0:
        return float(f(np.array(0.0))) ** p
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return gaussian_mean(lambda z: f(r * z) ** p, feature=1.0 / r, breaks=breaks)


KERNEL_ESTIMATE = Stated(
    "Gaussian kernel quadrature estimate",
    "an activation's correlation map (or its executable derivative's) without a declared closed form "
    "(`Activation.gaussian_form`), or whose certified Mehler enclosure does not close within its term budget, is read "
    "by quadrature of its two-dimensional Gaussian integral (`constants._act_corr_value`): an estimate (composite "
    "Gauss-Legendre, or SciPy's error estimates), not certified")


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho (`_correlation`)."""
    return _correlation(fn, input_rms, rho, False)[0]


def _correlation(fn: str, input_rms: float, rho: float, derivative: bool) -> tuple[float, bool]:
    """(C(rho), certified) of fn or (``derivative``) its executable derivative: closed forms (exp, a x + b |x|, zero
    input RMS) and certified Mehler enclosures of a declared form (`gaussian_forms.certified_corr`) are certified;
    else a quadrature estimate (`KERNEL_ESTIMATE`)."""
    if not -1 <= rho <= 1:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    declared, r = _gaussian(fn), abs(input_rms)
    rate = declared.exponential_rate
    if rate is not None:
        if derivative and rate == 0:
            raise DerivationError("the derivative of a constant exponential is zero")
        return math.exp((rate * r) ** 2 * (rho - 1)), True
    if r == 0:
        at_zero = declared.derivative_at_zero if derivative else float(_numpy(fn)(np.array(0.0)))
        if at_zero == 0:
            raise DerivationError(f"{fn}: the correlation is undefined at zero input RMS")
        return 1.0, True
    if rho == 1:
        return 1.0, True
    if declared.linear_halves is not None:
        return _halves_corr(declared.linear_halves, rho, derivative), True
    form = declared.gaussian_form
    if form is not None:
        value = certified_corr(form.derivative() if derivative else form, r, rho)
        if value is not None:
            return value, True
    if derivative:
        norm = act_derivative_rms(fn, r) ** 2
        if norm == 0:
            raise DerivationError(f"act_corr_map is undefined for {fn}: activation second moment is zero")
        return _remembered("derivative", fn, r, rho, lambda: _act_corr_value(
            fn, _derivative(fn), r, rho, declared.breakpoints, norm, "act_corr_map derivative")), False
    return _remembered("forward", fn, r, rho, lambda: scalar_moments(
        fn, _numpy(fn), r, rho, declared.breakpoints, act_rms(fn, r) ** 2)[1]), False


# (reading, activation, input RMS, rho, its declared breakpoints and value at zero, the quadrature's constants, the ids
# of the objects it reads) -> (value, those objects, kept alive so no other object takes their ids): a registry
# activation's repeated `act_corr` / `act_corr_map` reading is integrated once
_CORRELATIONS: dict = {}


def _remembered(reading: str, fn: str, input_rms: float, rho: float, compute):
    kept = (_numpy(fn), _gaussian(fn).torch, _GL_NODES, _GL_WEIGHTS, quad)
    declared = _gaussian(fn)
    key = (reading, fn, input_rms, rho, declared.breakpoints, declared.derivative_at_zero, GL_ORDER, PANEL, TAIL,
           _INV_SQRT_2PI, *map(id, kept))
    if key not in _CORRELATIONS:
        _CORRELATIONS[key] = compute(), kept
    return _CORRELATIONS[key][0]


def _halves_corr(slopes, rho: float, derivative: bool) -> float:
    """Arccosine kernel of a x + b |x|, or the arcsine kernel of a + b sign(x)."""
    negative, positive = slopes
    a, b = (positive + negative) / 2, (positive - negative) / 2
    if derivative:
        cross = a * a + b * b * 2 * math.asin(rho) / math.pi
    else:
        cross = a * a * rho + b * b * 2 * (math.sqrt((1 - rho) * (1 + rho)) + rho * math.asin(rho)) / math.pi
    return cross / (a * a + b * b)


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
        ms = gaussian_mean(lambda z: f(r * z) ** 2, feature=1.0 / r, breaks=tuple(x / r for x in points))
    if ms == 0:
        raise DerivationError(f"{label}: the correlation is undefined: second moment zero")
    return math.sqrt(ms), _act_corr_value(label, f, r, rho, points, ms)


def _act_corr_value(label: str, g, r: float, rho: float, points: tuple[float, ...], norm: float,
                    operation: str = "act_corr") -> float:
    """Correlation of ``g(r Z)`` using feature-scaled panels split at its kinks ``points`` (in g's input)."""
    breaks = tuple(x / r for x in points)
    mean = gaussian_mean(lambda z: g(r * z), feature=1.0 / r, breaks=breaks)
    if rho == 0:
        return mean ** 2 / norm
    if rho == 1:
        return 1.0
    if rho == -1:
        cross = gaussian_mean(lambda z: g(r * z) * g(-r * z), feature=1.0 / r, breaks=breaks)
        return cross / norm

    edges = _panel_edges(1.0 / r, breaks)
    node_count = (len(edges) - 1) * GL_ORDER
    conditional = math.sqrt(1.0 - rho * rho)
    if node_count > 20_000:
        return _scaled_corr(operation, label, points, g, r, rho, conditional, math.sqrt(norm))

    nodes, weights = _panel_nodes(edges)
    cross = 0.0
    tile = 1024
    for first in range(0, len(nodes), tile):
        z1 = nodes[first:first + tile, None]
        w1 = weights[first:first + tile, None]
        for second in range(0, len(nodes), tile):
            z2 = nodes[None, second:second + tile]
            values = g(r * z1) * g(r * (rho * z1 + conditional * z2))
            cross += float(np.sum(w1 * weights[None, second:second + tile] * values))
    return cross / norm


def _scaled_corr(operation: str, label: str, points, f, r: float, rho: float, conditional: float,
                 rms: float) -> float:
    """Integrate in activation coordinates, where every activation feature has O(1) width."""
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


class CorrelationMap:
    """rho -> `_correlation` of an activation (or its executable derivative), elementwise on arrays; ``estimated``:
    whether a value read so far was a quadrature estimate (`KERNEL_ESTIMATE`)."""

    def __init__(self, fn: str, input_rms: float, derivative: bool):
        self.fn, self.input_rms, self.derivative = fn, input_rms, derivative
        self.estimated = False
        self._cache: dict[float, tuple[float, bool]] = {}

    def scalar(self, rho: float) -> float:
        if rho not in self._cache:
            self._cache[rho] = _correlation(self.fn, self.input_rms, rho, self.derivative)
        value, certified = self._cache[rho]
        self.estimated |= not certified
        return value

    def __call__(self, rho):
        values = np.asarray(rho, dtype=float)
        if values.ndim == 0:
            return self.scalar(float(values))
        return np.array([self.scalar(float(value)) for value in values.flat]).reshape(values.shape)


def act_corr_map(fn: str, input_rms: float, derivative: bool = False) -> CorrelationMap:
    """Forward or executable-backward correlations (`CorrelationMap`)."""
    return CorrelationMap(fn, input_rms, derivative)


# ----- first-step coefficients (`step_constants`): the Gaussian expectations a backward pass and a step read -----------------

def act_abs(fn: str, input_rms: float = 1.0) -> float:
    """Gaussian absolute moments from declared identities, otherwise one-dimensional quadrature."""
    r = abs(input_rms)
    rate = _gaussian(fn).exponential_rate
    if rate is not None:
        return math.exp((rate * r) ** 2 / 2)
    claim = _gaussian(fn).abs_mean_claim
    if claim is not None:
        return r * math.sqrt(2 / math.pi) / float(getattr(claims, claim).value("absolute_mean_divisor"))
    if r == 0:
        return abs(float(_numpy(fn)(np.array(0.0))))
    f = _numpy(fn)
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return gaussian_mean(lambda z: np.abs(f(r * z)), feature=1.0 / r, breaks=breaks)


def _derivative_moment(fn: str, input_rms: float, power: int, absolute: bool = False):
    declared = _gaussian(fn)
    r = abs(input_rms)
    rate = declared.exponential_rate
    if rate is not None:
        factor = abs(rate) if absolute else rate
        return factor ** power * math.exp((power * rate * r) ** 2 / 2)
    if r == 0:
        value = declared.derivative_at_zero
        return abs(value) ** power if absolute else value ** power
    if declared.linear_halves is not None:
        return sum(abs(slope) ** power if absolute else slope ** power for slope in declared.linear_halves) / 2
    derivative = _derivative(fn)
    edges = sorted({-math.inf, math.inf, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0,
                    *[p / r for p in declared.breakpoints],
                    *[v / r for v in (-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32)]})

    def integrand(z):
        if math.exp(-z * z / 2) == 0:
            return 0.0
        value = float(derivative(r * z))
        value = abs(value) if absolute else value
        if value == 0:
            return 0.0
        magnitude = math.exp(power * math.log(abs(value)) - z * z / 2) * _INV_SQRT_2PI
        return -magnitude if value < 0 and power % 2 else magnitude

    parts = [quad(integrand, low, high, epsabs=1e-14, epsrel=1e-13, limit=500)
             for low, high in zip(edges, edges[1:])]
    value, estimate = math.fsum(v for v, _ in parts), math.fsum(e for _, e in parts)
    if estimate > 1e-11 * max(1, abs(value)):
        raise DerivationError(f"{fn}: derivative moment quadrature error estimate {estimate:g}")
    return value


def act_derivative_rms(fn: str, input_rms: float = 1.0) -> float:
    """sqrt E fn'(x)^2 of the executed derivative: closed forms (exp, a x + b |x|), else SciPy quadrature between the kinks
    (an error estimate, not a bound)."""
    rate = _gaussian(fn).exponential_rate
    if rate is not None:
        return abs(rate) * math.exp((rate * input_rms) ** 2)
    return math.sqrt(_derivative_moment(fn, input_rms, 2))


# A draw above this is not kept (a large vocabulary's would hold gigabytes): above ~400 classes at the default samples.
NORMALS_CACHE_BYTES = 64 << 20


def _draw(classes: int, samples: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((samples, classes))


@functools.lru_cache(maxsize=2)
def _kept(classes: int, samples: int) -> np.ndarray:
    z = _draw(classes, samples)
    z.flags.writeable = False
    return z


def _normals(classes: int, samples: int) -> np.ndarray:
    """The fixed-seed standard normals `cross_entropy_gradient_ms` scales: read-only and shared across logit_rms up to
    ``NORMALS_CACHE_BYTES``, else drawn afresh."""
    return (_kept if 8 * samples * classes <= NORMALS_CACHE_BYTES else _draw)(classes, samples)


@functools.lru_cache(maxsize=64)
def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0, samples: int = 20000) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At vanishing logits (a muP readout at init: the logit scale tends
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 by a
    fixed-seed Monte Carlo."""
    if classes == 1:
        return 0.0
    if logit_rms < 1e-6:
        return (classes - 1) / classes ** 2
    s = _normals(classes, samples) * logit_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return (float((p ** 2).sum(axis=1).mean()) - 2.0 / classes + 1.0) / classes


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    return _derivative_moment(fn, input_rms, 1, absolute=True)


def act_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn(x)^4 / (E fn(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis of an activation's output (3 for the identity)."""
    r = abs(input_rms)
    f = _numpy(fn)
    if r == 0:
        return 1.0 if float(f(np.array(0.0))) else 3.0
    m2 = act_moment(fn, 2, r)
    return act_moment(fn, 4, r) / m2 ** 2 if m2 > 0 else 3.0


def act_derivative_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn'(x)^4 / (E fn'(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis factor a gradient picks up passing back through
    an activation (independent factors multiply kurtoses; relu's 0/1 mask has 2)."""
    if input_rms == 0:
        return 1.0
    rate = _gaussian(fn).exponential_rate
    if rate is not None:
        return math.exp(4 * (rate * input_rms) ** 2)
    m2 = _derivative_moment(fn, input_rms, 2)
    return _derivative_moment(fn, input_rms, 4) / m2 ** 2 if m2 > 0 else 1.0
