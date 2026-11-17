"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of
``silu(z)`` for a unit Gaussian ``z``. These values are derived from declared input laws, never fitted.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions
from .errors import DerivationError
from .softmax_moments import sum_p2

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
    """RMS of fn(x) for x ~ N(0, input_rms^2). Exact for an activation that declares its second moment
    (`Activation.second_moment_claim`, e.g. relu: claims.ACT_RELU_FORWARD, E[relu(z)^2] = 1 / 2); the others by
    composite Gauss-Legendre quadrature at the activation's own length scale (O(1) in x, so 1 / input_rms in z):
    accurate at every input scale (`gaussian_mean`)."""
    claim = _gaussian(fn).second_moment_claim
    if claim is not None:
        return input_rms * math.sqrt(float(getattr(claims, claim).value("second_moment")))
    return math.sqrt(act_moment(fn, 2, input_rms))


def act_moment(fn: str, p: int, input_rms: float = 1.0) -> float:
    """E[fn(x)^p] for x ~ N(0, input_rms^2) by composite Gauss-Legendre quadrature at the activation's own length scale
    (`gaussian_mean`); exactly fn(0)^p at input RMS 0."""
    r = abs(input_rms)
    f = _numpy(fn)
    if r == 0:
        return float(f(np.array(0.0))) ** p
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return gaussian_mean(lambda z: f(r * z) ** p, feature=1.0 / r, breaks=breaks)


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho. Computed by feature-scale quadrature."""
    return _remembered("act_corr", fn, input_rms, rho, lambda: scalar_moments(
        fn, _numpy(fn), input_rms, rho, _gaussian(fn).breakpoints, act_rms(fn, input_rms) ** 2)[1])


# (reading, activation, input RMS, rho, its declared breakpoints and value at zero, the quadrature's constants, the ids
# of the objects it reads) -> (value, those objects, kept alive so no other object takes their ids): a registry
# activation's repeated `act_corr` / derivative correlation reading is integrated once
_CORRELATIONS: dict = {}


def _remembered(reading: str, fn: str, input_rms: float, rho: float, compute):
    kept = (_numpy(fn), _GL_NODES, _GL_WEIGHTS, quad)
    declared = _gaussian(fn)
    key = (reading, fn, input_rms, rho, declared.breakpoints, declared.derivative_at_zero, GL_ORDER, PANEL, TAIL,
           _INV_SQRT_2PI, *map(id, kept))
    if key not in _CORRELATIONS:
        _CORRELATIONS[key] = compute(), kept
    return _CORRELATIONS[key][0]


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


def _act_corr_derivative(fn: str, input_rms: float, rho: float) -> float:
    """Correlation of an activation's central-difference derivative."""
    return _remembered("act derivative correlation", fn, input_rms, rho,
                       lambda: _derivative_corr(fn, input_rms, rho))


def _derivative_corr(fn: str, input_rms: float, rho: float) -> float:
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"act derivative correlation: rho must be in [-1, 1], got {rho}")
    f = _numpy(fn)
    r = abs(input_rms)
    h = 1e-5

    def g(x):
        return (f(x + h) - f(x - h)) / (2 * h)

    if r == 0:
        value = _gaussian(fn).derivative_at_zero
        if value == 0:
            raise DerivationError(f"the derivative correlation is undefined for {fn} at zero input RMS")
        return 1.0
    points = tuple(point + offset for point in _gaussian(fn).breakpoints for offset in (-h, 0.0, h))
    norm = gaussian_mean(lambda z: g(r * z) ** 2, feature=1.0 / r, breaks=tuple(point / r for point in points))
    if norm == 0:
        raise DerivationError(f"the derivative correlation is undefined for {fn}: its second moment is zero")
    return _act_corr_value(fn, g, r, rho, points, norm, "act derivative correlation")


# ----- E f(x) f(y) over many position pairs (`position_cov`): Mehler's series with a certified tail -------------------
HERMITE_ORDER = 256     # the most terms of the series a pair map sums
PAIR_RTOL = 1e-9        # each pair's certified bound, relative to sqrt(E f(x)^2 E f(y)^2)
DIRECT_PAIRS = 16       # distinct equal-power pairs integrated directly (`act_corr`'s quadrature) when this few
_NODE_BUDGET = 20_000   # the most quadrature nodes a series' coefficients read (`_act_corr_value`'s)
_PAIR_ROWS = 512        # rows of a pair map evaluated at once


def _hermite(f, points, power: float) -> tuple[np.ndarray, float] | None:
    """(c_0..c_N, E f(x)^2) for x ~ N(0, ``power``): c_n = E[f(x) h_n(x / sqrt(power))], h_n the orthonormal
    (probabilists') Hermite polynomials, by `gaussian_mean`'s panels; h_n e^{-z^2/4} by its stable recurrence. None past
    `_NODE_BUDGET` (f's features far below the input's scale)."""
    r = math.sqrt(power)
    c = np.zeros(HERMITE_ORDER + 1)
    if r == 0:
        c[0] = float(np.asarray(f(np.zeros(1)), dtype=float)[0])
        return c, c[0] ** 2
    edges = _panel_edges(1.0 / r, tuple(p / r for p in points))
    if (len(edges) - 1) * GL_ORDER > _NODE_BUDGET:
        return None
    z, w = _panel_nodes(edges)
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(f(r * z), dtype=float)
    lift = w * values * np.exp(0.25 * z * z)
    previous, psi = np.zeros_like(z), np.exp(-0.25 * z * z)
    for n in range(HERMITE_ORDER + 1):
        c[n] = lift @ psi
        previous, psi = psi, (z * psi - math.sqrt(n) * previous) / math.sqrt(n + 1)
    return c, float(w @ (values * values))


def gaussian_pairs(label: str, reading, left, right, cov) -> np.ndarray:
    """E f(x) f(y) for jointly Gaussian centred x, y of variances ``left`` (m,) and ``right`` (n,) and covariance ``cov``
    (m, n); ``reading`` is (f, its kinks, E f(x)^2 at a variance, the direct correlation (rms, r) -> E f f / E f^2)
    (`act_pairs`). Equal-power pairs are integrated directly when at most `DIRECT_PAIRS` distinct ones are; else Mehler's
    Sum_n c_n(left) c_n(right) r^n (r = cov / sqrt(left right)) to the least order whose tail bound |r|^(N+1)
    sqrt(tail tail) (tail = E f^2 - Sum c_n^2) is within `PAIR_RTOL`, the pairs left past `HERMITE_ORDER` directly when
    they are equal-power and that few. Any other pair is refused."""
    f, points, ms, direct = reading
    left, right, cov = (np.asarray(a, dtype=float) for a in (left, right, cov))
    denominator = np.sqrt(np.outer(left, right))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(denominator > 0, cov / denominator, 0.0)
    undefined = np.isnan(cov)            # an entry no pass defines (`PositionCov`) stays undefined
    r[undefined] = 0.0
    if np.abs(r).max(initial=0.0) > 1 + 1e-9:
        raise ValueError(f"{label}: not a covariance (correlation {np.abs(r).max():.6g})")
    r = np.clip(r, -1.0, 1.0)
    equal = left[:, None] == right[None, :]
    every = np.ones_like(r, dtype=bool)
    if equal.all() and _distinct(left, r, every) <= DIRECT_PAIRS:
        return np.where(undefined, np.nan, _direct(reading, left, r, every, np.zeros_like(r)))
    powers, index = np.unique(np.concatenate([left, right]), return_inverse=True)
    table = [_hermite(f, points, p) for p in powers]
    if None in table:
        raise DerivationError(f"{label}: an input variance past the Mehler series' node budget ({_NODE_BUDGET}), at "
                              f"more than {DIRECT_PAIRS} distinct equal-power pairs or unequal powers")
    c = np.array([t[0] for t in table])
    quadrature_ms = np.array([t[1] for t in table])
    # the tail past each order, with a rounding floor for the cancellation in E f^2 - Sum c^2
    tail = (np.maximum(quadrature_ms[:, None] - np.cumsum(c * c, axis=1), 0.0)
            + 64 * HERMITE_ORDER * np.finfo(float).eps * quadrature_ms[:, None])
    li, ri = index[:len(left)], index[len(left):]
    out = np.empty_like(r)
    open_ = np.zeros_like(r, dtype=bool)
    for start in range(0, len(left), _PAIR_ROWS):
        rows = slice(start, start + _PAIR_ROWS)
        out[rows], open_[rows] = _series(c, tail, quadrature_ms, li[rows], ri, r[rows])
    exact = equal & (r == 1.0)          # one variable: E f^2
    open_ &= ~exact
    if open_.any() and (not equal[open_].all() or _distinct(left, r, open_) > DIRECT_PAIRS):
        raise DerivationError(f"{label}: {int(open_.sum())} position pairs (largest |correlation| "
                              f"{np.abs(r[open_]).max():.6g}) are past the certified Mehler series of {HERMITE_ORDER} "
                              f"terms and the direct quadrature of at most {DIRECT_PAIRS} equal-power pairs")
    return np.where(undefined, np.nan, _direct(reading, left, r, open_ | exact, out))


def _distinct(power, r, where) -> int:
    """The distinct (power, correlation) pairs at ``where``."""
    return np.unique(np.stack([np.broadcast_to(power[:, None], r.shape)[where], r[where]]), axis=1).shape[1]


def _series(c, tail, ms, li, ri, r):
    """The series at rows ``li`` of pairs (li, ri) and whether each pair is left uncertified past `HERMITE_ORDER`."""
    scale = np.sqrt(np.outer(ms[li], ms[ri]))
    magnitude = np.abs(r)
    order = HERMITE_ORDER
    for n in (8, 16, 32, 64, 128, HERMITE_ORDER):
        bound = magnitude ** (n + 1) * np.sqrt(np.outer(tail[li, n], tail[ri, n]))
        if (bound <= PAIR_RTOL * scale).all():
            order = n
            break
    total = np.outer(c[li, order], c[ri, order])
    for n in range(order - 1, -1, -1):
        total = total * r + np.outer(c[li, n], c[ri, n])
    bound = magnitude ** (order + 1) * np.sqrt(np.outer(tail[li, order], tail[ri, order]))
    return total, bound > PAIR_RTOL * scale


def _direct(reading, power, r, where, out):
    """``out`` with the equal-power pairs at ``where`` integrated directly, once per distinct pair: E f^2 times the
    direct correlation (1 at r = 1)."""
    _, _, ms, direct = reading
    out = np.array(out, dtype=float)
    power = np.broadcast_to(power[:, None], r.shape)
    for p, rho in np.unique(np.stack([power[where], r[where]]), axis=1).T:
        at = where & (power == p) & (r == rho)
        out[at] = ms(p) * (1.0 if rho == 1.0 else direct(math.sqrt(p), float(rho)))
    return out


def act_pairs(fn: str, derivative: bool = False):
    """`gaussian_pairs`' reading of an activation (``derivative``: of its central-difference derivative): (f, its kinks,
    E f(x)^2 at an input variance, the direct correlation)."""
    f, kinks = _numpy(fn), _gaussian(fn).breakpoints
    if not derivative:
        return f, kinks, lambda power: act_rms(fn, math.sqrt(power)) ** 2, lambda r, rho: act_corr(fn, r, rho)
    h = 1e-5

    def g(x):
        return (f(x + h) - f(x - h)) / (2 * h)
    points = tuple(point + offset for point in kinks for offset in (-h, 0.0, h))
    return g, points, lambda power: act_derivative_rms(fn, math.sqrt(power)) ** 2, \
        lambda r, rho: _act_corr_derivative(fn, r, rho)


# ----- first-step coefficients (`step_constants`): the Gaussian expectations a backward pass and a step read -----------------

def act_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn(x)| for x ~ N(0, input_rms^2): the mean absolute value of an activation's output, which a sign step's gain on
    the next layer's weights reads (`step_constants`). Composite Gauss-Legendre as `act_rms`; silu and gelu equal
    E|x| / 2 = sqrt(ms / (2 pi)) exactly (claim `act_abs_mean`)."""
    r = abs(input_rms)
    if r == 0:
        return abs(float(_numpy(fn)(np.array(0.0))))
    f = _numpy(fn)
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return gaussian_mean(lambda z: np.abs(f(r * z)), feature=1.0 / r, breaks=breaks)


def act_derivative_rms(fn: str, input_rms: float = 1.0) -> float:
    """sqrt(E fn'(x)^2) for x ~ N(0, input_rms^2): the factor by which an activation's backward map (multiplication by
    fn'(x), independent of the incoming gradient) scales the RMS of a gradient. The derivative is the central difference of
    the executed function with step 1e-5 (error O(1e-10) relative), integrated as `act_rms`; relu's is exactly
    sqrt(1/2) (the Gaussian is symmetric)."""
    r = abs(input_rms)
    if r == 0:
        return abs(_gaussian(fn).derivative_at_zero)
    f, h = _numpy(fn), 1e-5
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return math.sqrt(gaussian_mean(lambda z: ((f(r * z + h) - f(r * z - h)) / (2 * h)) ** 2,
                                   feature=1.0 / r, breaks=breaks))


def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At zero logits (a zero-initialised readout) p is uniform and
    it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 is a certified quadrature
    (`softmax_moments.sum_p2`, within 1e-10 relative)."""
    if classes == 1:
        return 0.0
    if logit_rms == 0:
        return (classes - 1) / classes ** 2
    return (sum_p2(classes, logit_rms).value - 2.0 / classes + 1.0) / classes


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    r = abs(input_rms)
    if r == 0:
        return abs(_gaussian(fn).derivative_at_zero)
    f, h = _numpy(fn), 1e-5
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    return gaussian_mean(lambda z: np.abs((f(r * z + h) - f(r * z - h)) / (2 * h)),
                         feature=1.0 / r, breaks=breaks)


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
    r = abs(input_rms)
    f, h = _numpy(fn), 1e-5
    if r == 0:
        return 1.0
    d = lambda z: (f(r * z + h) - f(r * z - h)) / (2 * h)  # noqa: E731
    breaks = tuple(x / r for x in _gaussian(fn).breakpoints)
    m2 = gaussian_mean(lambda z: d(z) ** 2, feature=1.0 / r, breaks=breaks)
    return gaussian_mean(lambda z: d(z) ** 4, feature=1.0 / r, breaks=breaks) / m2 ** 2 if m2 > 0 else 1.0
