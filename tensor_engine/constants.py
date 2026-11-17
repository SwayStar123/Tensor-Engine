"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, quad_vec

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions, resolve
from .errors import DerivationError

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
    """Declared exact Gaussian moments precede scale-aware one-dimensional quadrature."""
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


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho, from declared kernels or one-dimensional Mehler coefficients."""
    declared = _gaussian(fn)
    if declared.exponential_rate is not None:
        if not -1 <= rho <= 1:
            raise ValueError(f"rho must be in [-1, 1], got {rho}")
        return math.exp((declared.exponential_rate * input_rms) ** 2 * (rho - 1))
    if declared.linear_halves is not None and input_rms != 0:
        return _halves_corr(declared.linear_halves, rho)
    return _remembered("act_corr", fn, input_rms, rho, lambda: scalar_moments(
        fn, _numpy(fn), input_rms, rho, _gaussian(fn).breakpoints, act_rms(fn, input_rms) ** 2)[1])


# (reading, activation, input RMS, rho, its declared breakpoints and value at zero, the quadrature's constants, the ids
# of the objects it reads) -> (value, those objects, kept alive so no other object takes their ids): a registry
# activation's repeated `act_corr` / `act_corr_map` reading is integrated once
_CORRELATIONS: dict = {}


def _remembered(reading: str, fn: str, input_rms: float, rho: float, compute):
    kept = (_numpy(fn), _gaussian(fn).torch, _GL_NODES, _GL_WEIGHTS, quad, quad_vec)
    declared = _gaussian(fn)
    key = (reading, fn, input_rms, rho, declared.breakpoints, declared.derivative_at_zero, GL_ORDER, PANEL, TAIL,
           _INV_SQRT_2PI, *map(id, kept))
    if key not in _CORRELATIONS:
        _CORRELATIONS[key] = compute(), kept
    return _CORRELATIONS[key][0]


def _halves_corr(slopes, rho: float, derivative: bool = False) -> float:
    """Arccosine kernel of a x + b |x|, or the arcsine kernel of a + b sign(x)."""
    if not -1 <= rho <= 1:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    negative, positive = slopes
    a, b = (positive + negative) / 2, (positive - negative) / 2
    if derivative:
        cross = a * a + b * b * 2 * math.asin(rho) / math.pi
    else:
        cross = a * a * rho + b * b * 2 * (math.sqrt(1 - rho * rho) + rho * math.asin(rho)) / math.pi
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
    return math.sqrt(ms), _act_corr_value(f, r, rho, points, ms)


def _act_corr_value(g, r: float, rho: float, points: tuple[float, ...], norm: float) -> float:
    """Endpoints use reflection; interior correlations use Mehler's expansion."""
    breaks = tuple(x / r for x in points)
    if rho == 0:
        mean = gaussian_mean(lambda z: g(r * z), feature=1.0 / r, breaks=breaks)
        return mean ** 2 / norm
    if rho == 1:
        return 1.0
    if rho == -1:
        cross = gaussian_mean(lambda z: g(r * z) * g(-r * z), feature=1.0 / r, breaks=breaks)
        return cross / norm

    return _hermite_corr(g, r, rho, points, norm)


def _hermite_corr(g, r: float, rho: float, points, norm: float) -> float:
    """Mehler series; Parseval bounds its tail by |rho|**N times the unresolved energy.

    Coefficient errors use SciPy's estimates and are propagated separately from the analytic tail bound.
    """
    tolerance = 2e-14
    quadrature_tolerance = 1e-11
    count = 16
    edges = sorted({-math.inf, math.inf, 0.0, *[p / r for p in points],
                    *[v / r for v in (-32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32)],
                    -8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0})
    while True:
        def integrand(z):
            basis = np.empty(count + 1)
            basis[0] = math.exp(-z * z / 2) * _INV_SQRT_2PI
            if basis[0] == 0:
                return np.zeros(count + 1)
            if count > 1:
                basis[1] = z * basis[0]
            for n in range(1, count - 1):
                basis[n + 1] = (z * basis[n] - math.sqrt(n) * basis[n - 1]) / math.sqrt(n + 1)
            value = float(g(r * z)) / math.sqrt(norm)
            basis[-1] = basis[0] * value * value
            basis[:-1] *= value
            return basis

        integrated = np.zeros(count + 1)
        error = 0.0
        for low, high in zip(edges, edges[1:]):
            part, estimate = quad_vec(integrand, low, high, epsabs=2e-16, epsrel=2e-15, norm="2", limit=10000)
            integrated += part
            error += estimate
        coefficients, normalization = integrated[:-1], integrated[-1]
        energy = float(coefficients @ coefficients)
        if not math.isfinite(energy) or not math.isfinite(error) or normalization <= error:
            raise DerivationError("Mehler coefficient quadrature produced a nonfinite value")
        energy_error = error * (2 * math.sqrt(energy) + error)
        coefficient_error = (energy_error + energy * error / normalization) / (normalization - error)
        tail = abs(rho) ** count * max(0.0, normalization - energy + energy_error + error) / (normalization - error)
        if coefficient_error > quadrature_tolerance:
            raise DerivationError(f"Mehler coefficient quadrature error {coefficient_error:g} exceeds {quadrature_tolerance:g}")
        if tail <= tolerance:
            return float(coefficients ** 2 @ np.power(rho, np.arange(count))) / normalization
        count *= 2


def _act_corr_derivative(fn: str, input_rms: float, rho: float) -> float:
    """Correlation of an activation's executable derivative."""
    return _remembered("act_corr_map derivative", fn, input_rms, rho,
                       lambda: _derivative_corr(fn, input_rms, rho))


def _derivative_corr(fn: str, input_rms: float, rho: float) -> float:
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"act_corr_map rho must be in [-1, 1], got {rho}")
    declared = _gaussian(fn)
    if declared.exponential_rate is not None:
        if declared.exponential_rate == 0:
            raise DerivationError("the derivative of a constant exponential is zero")
        return act_corr(fn, input_rms, rho)
    r = abs(input_rms)
    if r == 0:
        value = _gaussian(fn).derivative_at_zero
        if value == 0:
            raise DerivationError(f"act_corr_map is undefined for {fn} at zero input RMS")
        return 1.0
    if declared.linear_halves is not None:
        return _halves_corr(declared.linear_halves, rho, derivative=True)
    g = _derivative(fn)
    points = declared.breakpoints
    norm = act_derivative_rms(fn, r) ** 2
    if norm == 0:
        raise DerivationError(f"act_corr_map is undefined for {fn}: activation second moment is zero")
    return _act_corr_value(g, r, rho, points, norm)


def act_corr_map(fn: str, input_rms: float, derivative: bool = False):
    """Forward or executable-backward correlations from declared kernels or Mehler coefficients."""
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
    """Exact backward factors: declared Gaussian moments or quadrature between their kinks."""
    rate = _gaussian(fn).exponential_rate
    if rate is not None:
        return abs(rate) * math.exp((rate * input_rms) ** 2)
    return math.sqrt(_derivative_moment(fn, input_rms, 2))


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
