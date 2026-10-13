"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import numpy_functions

# Gaussian expectations: composite Gauss-Legendre over panels that resolve the integrand's own length scale, not a fixed
# set of nodes in z. `GL_ORDER` nodes per panel of width `PANEL` (in units of the length scale of f), on [-TAIL, TAIL],
# panel boundaries also at the declared kinks.
GL_ORDER = 24
PANEL = 1.0
TAIL = 10.0
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(GL_ORDER)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


ACTIVATIONS = numpy_functions()      # name -> numpy function (`activations.ACTIVATIONS`)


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


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2). Exact for an activation that declares its second moment
    (`Activation.second_moment_claim`, e.g. relu: claims.ACT_RELU_FORWARD, E[relu(z)^2] = 1 / 2); the others by
    composite Gauss-Legendre quadrature at the activation's own length scale (O(1) in x, so 1 / input_rms in z):
    accurate at every input scale (`gaussian_mean`)."""
    claim = REGISTRY[fn].second_moment_claim
    if claim is not None:
        return input_rms * math.sqrt(float(getattr(claims, claim).value("second_moment")))
    r = abs(input_rms)
    if r == 0:
        return abs(float(ACTIVATIONS[fn](np.array(0.0))))
    f = ACTIVATIONS[fn]
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    return math.sqrt(gaussian_mean(lambda z: f(r * z) ** 2, feature=1.0 / r, breaks=breaks))


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho. Computed by feature-scale quadrature."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"act_corr rho must be in [-1, 1], got {rho}")
    r = abs(input_rms)
    f = ACTIVATIONS[fn]
    if r == 0:
        value = float(f(np.array(0.0)))
        if value == 0:
            raise ValueError(f"act_corr is undefined for {fn} at zero input RMS")
        return 1.0
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    norm = act_rms(fn, r) ** 2
    if norm == 0:
        raise ValueError(f"act_corr is undefined for {fn}: activation second moment is zero")
    return _act_corr_value(fn, f, r, rho, breaks, norm)


def _act_corr_value(fn: str, g, r: float, rho: float, breaks: tuple[float, ...], norm: float,
                    operation: str = "act_corr") -> float:
    """Correlation of ``g(r Z)`` using feature-scaled panels split at its kinks."""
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
        return _adaptive_corr(operation, fn, g, r, rho, conditional, breaks, math.sqrt(norm))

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


def _adaptive_corr(operation: str, fn, f, r: float, rho: float, conditional: float,
                   breaks: tuple[float, ...], rms: float) -> float:
    """Nested adaptive correlation, with activation values normalized before integration."""
    max_inner_error = 0.0

    # Split where a moving inner kink enters and leaves the truncated conditional domain. Without these points,
    # QUADPACK can overlook the narrow overlap when rho is close to -1.
    outer_points = set(breaks)
    if rho != 0:
        for point in breaks:
            outer_points.update((point - conditional * q) / rho for q in (-TAIL, TAIL))
    outer_points = sorted(point for point in outer_points if -TAIL < point < TAIL)

    def outer(z: float) -> float:
        nonlocal max_inner_error
        points = [(point - rho * z) / conditional for point in breaks]
        points = [point for point in points if -TAIL < point < TAIL]
        value, error = quad(
            lambda q: float(f(r * (rho * z + conditional * q))) / rms
            * math.exp(-0.5 * q * q) * _INV_SQRT_2PI,
            -TAIL,
            TAIL,
            points=points or None,
            epsabs=1e-10,
            epsrel=1e-8,
            limit=200,
        )
        max_inner_error = max(max_inner_error, error)
        return float(f(r * z)) / rms * value * math.exp(-0.5 * z * z) * _INV_SQRT_2PI

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            value, outer_error = quad(
                outer,
                -TAIL,
                TAIL,
                points=outer_points or None,
                epsabs=1e-10,
                epsrel=1e-8,
                limit=200,
            )
    except IntegrationWarning as warning:
        raise RuntimeError(
            f"{operation} quadrature failed for {fn}, input_rms={r}, rho={rho}: {warning}"
        ) from warning
    error = outer_error + max_inner_error
    if not math.isfinite(value) or value == 0.0 or error > 1e-6:
        raise RuntimeError(
            f"{operation} quadrature failed for {fn}, input_rms={r}, rho={rho}: "
            f"value={value:.3g}, estimated absolute error={error:.3g}"
        )
    return value


def _act_corr_derivative(fn: str, input_rms: float, rho: float) -> float:
    """Correlation of an activation's central-difference derivative."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"act_corr_map rho must be in [-1, 1], got {rho}")
    f = ACTIVATIONS[fn]
    r = abs(input_rms)
    h = 1e-5
    g = lambda x: (f(x + h) - f(x - h)) / (2 * h)
    if r == 0:
        value = REGISTRY[fn].derivative_at_zero
        if value == 0:
            raise ValueError(f"act_corr_map is undefined for {fn} at zero input RMS")
        return 1.0
    points = tuple(point + offset for point in REGISTRY[fn].breakpoints for offset in (-h, 0.0, h))
    breaks = tuple(point / r for point in points)
    norm = gaussian_mean(lambda z: g(r * z) ** 2, feature=1.0 / r, breaks=breaks)
    if norm == 0:
        raise ValueError(f"act_corr_map is undefined for {fn}: activation second moment is zero")
    return _act_corr_value(fn, g, r, rho, breaks, norm, "act_corr_map derivative")


def act_corr_map(fn: str, input_rms: float, derivative: bool = False):
    """The vectorised map rho -> E[g(x) g(y)] / E[g(x)^2] of an activation's output correlation (``derivative``: of its backward
    factor fn'(x)) from its inputs', by feature-scaled quadrature (Mehler's formula; h(1) = 1)."""
    correlate = _act_corr_derivative if derivative else act_corr
    cache = {}

    def scalar(rho: float) -> float:
        if rho not in cache:
            cache[rho] = correlate(fn, input_rms, rho)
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
    the next layer's weights reads (`step_constants`). Composite Gauss-Legendre as `act_rms`; silu and gelu equal
    E|x| / 2 = sqrt(ms / (2 pi)) exactly (claim `act_abs_mean`)."""
    r = abs(input_rms)
    if r == 0:
        return abs(float(ACTIVATIONS[fn](np.array(0.0))))
    f = ACTIVATIONS[fn]
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    return gaussian_mean(lambda z: np.abs(f(r * z)), feature=1.0 / r, breaks=breaks)


def act_derivative_rms(fn: str, input_rms: float = 1.0) -> float:
    """sqrt(E fn'(x)^2) for x ~ N(0, input_rms^2): the factor by which an activation's backward map (multiplication by
    fn'(x), independent of the incoming gradient) scales the RMS of a gradient. The derivative is the central difference of
    the executed function with step 1e-5 (error O(1e-10) relative), integrated as `act_rms`; relu's is exactly
    sqrt(1/2) (the Gaussian is symmetric)."""
    r = abs(input_rms)
    if r == 0:
        return abs(REGISTRY[fn].derivative_at_zero)
    f, h = ACTIVATIONS[fn], 1e-5
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    return math.sqrt(gaussian_mean(lambda z: ((f(r * z + h) - f(r * z - h)) / (2 * h)) ** 2,
                                   feature=1.0 / r, breaks=breaks))


def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0, samples: int = 20000) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At vanishing logits (a muP readout at init: the logit scale tends
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 by a
    fixed-seed Monte Carlo."""
    if classes == 1:
        return 0.0
    if logit_rms < 1e-6:
        return (classes - 1) / classes ** 2
    rng = np.random.default_rng(0)
    s = rng.standard_normal((samples, classes)) * logit_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return (float((p ** 2).sum(axis=1).mean()) - 2.0 / classes + 1.0) / classes


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    r = abs(input_rms)
    if r == 0:
        return abs(REGISTRY[fn].derivative_at_zero)
    f, h = ACTIVATIONS[fn], 1e-5
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    return gaussian_mean(lambda z: np.abs((f(r * z + h) - f(r * z - h)) / (2 * h)),
                         feature=1.0 / r, breaks=breaks)


def act_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn(x)^4 / (E fn(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis of an activation's output (3 for the identity)."""
    r = abs(input_rms)
    f = ACTIVATIONS[fn]
    if r == 0:
        return 1.0 if float(f(np.array(0.0))) else 3.0
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    m2 = gaussian_mean(lambda z: f(r * z) ** 2, feature=1.0 / r, breaks=breaks)
    return gaussian_mean(lambda z: f(r * z) ** 4, feature=1.0 / r, breaks=breaks) / m2 ** 2 if m2 > 0 else 3.0


def act_derivative_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn'(x)^4 / (E fn'(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis factor a gradient picks up passing back through
    an activation (independent factors multiply kurtoses; relu's 0/1 mask has 2)."""
    r = abs(input_rms)
    f, h = ACTIVATIONS[fn], 1e-5
    if r == 0:
        return 1.0
    d = lambda z: (f(r * z + h) - f(r * z - h)) / (2 * h)  # noqa: E731
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    m2 = gaussian_mean(lambda z: d(z) ** 2, feature=1.0 / r, breaks=breaks)
    return gaussian_mean(lambda z: d(z) ** 4, feature=1.0 / r, breaks=breaks) / m2 ** 2 if m2 > 0 else 1.0
