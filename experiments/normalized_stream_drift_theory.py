"""Heuristic width-limit (Z-dot) theory of the first sign step of the alpha-half normalised stream
(docs/research/normalized_stream.md, "α = ½ drift"): the first-order recursion and its closed forms (slope, ReLU-kink
coefficient, flip curvature, finite-width offsets), their depth-continuum limits, and an exact-in-lr particle evaluator
of the same rules that shares no code with the recursion. Nothing here runs the shipped model."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.special import erf, gammaln, ndtr
from scipy.stats import binom


def pre_norm_rms(s: float) -> float:
    """rho = RMS of the pre-normalisation sum (1 - s) h + s u for orthogonal unit-RMS h, u (the width limit)."""
    return math.sqrt((1 - s) ** 2 + s ** 2)


def _abs_product_moment(q):
    """E|X||Y| for standard jointly Gaussian X, Y with correlation q."""
    return (2 / np.pi) * (np.sqrt(1 - q * q) + q * np.arcsin(q))


_SIGN_SOURCE = 3 / np.sqrt(np.pi) * np.sqrt(2 / np.pi)   # E[G (1/sqrt(pi) + |Z - H|) sign G'] / E[G G']
_DENSITY0 = 1 / np.sqrt(2 * np.pi)                        # standard normal density at 0
_STEP_OVERLAP = np.sqrt(2 / np.pi)                        # E|H|: <sign h, h> / n in the W_a step


def _half_normal_rule(nodes: int = 96):
    """Nodes and weights for E[f(|Q|)], Q standard normal (Gauss-Legendre on [0, 12])."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    x = 6 * (x + 1)
    return x, 6 * w * 2 * _DENSITY0 * np.exp(-x ** 2 / 2)


_HALF_NODES, _HALF_WEIGHTS = _half_normal_rule()
_STEIN = np.sqrt(2) / np.pi                  # E[G sign G'] / (E[G G'] sqrt(pi)); E|Z - H| = 2 / sqrt(pi)


def _fresh_noise(variance, c, s: float):
    """A layer's fresh noise variance per lr^2 in the first-order recursion, from its input moments (variance, c)."""
    return variance + 2 * c ** 2 - 4 * _STEIN * c * s + 2 / np.pi * s ** 2


SCALES = ("branch", "stream", "step", "backward")


def _first_step_variances(depth: int, shifts=None, scales=None):
    """E dH_k^2 / lr^2 (k = 0..L) and the Z-dot coefficients c_k / lr of the first-order width-limit recursion.

    `shifts(l, variance_l, c_l)` returns layer l's additions given its input moments: to its coefficient on G_{l+1},
    to its fresh noise variance, and the relative change of its W_b sign-step amplitude (mean relu); default none.
    `scales` maps names in SCALES to per-layer factors (default 1) on the tangent's branch amplitude (1/RMS b), stream
    amplitude (1/RMS v) and step term (RMS of u - h), and on the gradient's branch amplitude,
    G_l ~ A G_{l+1} + backward_l B X_l."""
    scales = scales or {}
    if set(scales) - set(SCALES):
        raise ValueError(f"unknown scales {sorted(set(scales) - set(SCALES))}")
    branch, stream, step, backward = (np.asarray(scales.get(name, np.ones(depth)), dtype=float) for name in SCALES)
    s = depth ** -0.5
    rho = pre_norm_rms(s)
    a, b = (1 - s) / rho, s / rho
    mix = np.hypot(a, backward * b)
    a_back, b_back = a / mix, backward * b / mix               # G_l = a_back_l G_{l+1} + b_back_l X_l, unit variance
    b_above = np.r_[b_back[1:], b]              # X_{l+1}'s weight in G_{l+1} (c_L: as for a unit layer above)
    prefix = np.r_[1.0, np.cumprod(a_back)]
    sign_amp = s ** 2 / rho
    k = np.arange(depth)
    g, p, q, reach = (np.zeros(depth) for _ in range(4))   # per layer: G, W_b-sign, step-sign coefficients; transport
    c = np.zeros(depth + 1)
    variance = np.zeros(depth + 1)
    coherent = fresh = 0.0
    for i in range(depth):
        gamma_shift, noise_shift, sign_shift = shifts(i, variance[i], c[i]) if shifts else (0.0, 0.0, 0.0)
        gamma = c[i] - _STEIN * s + gamma_shift
        sign_branch = branch[i] * (1 + sign_shift)
        g[i] = stream[i] * branch[i] * b * gamma
        p[i], q[i] = stream[i] * sign_branch * sign_amp, stream[i] * step[i] * sign_amp
        noise = _fresh_noise(variance[i], c[i], s) + noise_shift
        fresh = (stream[i] * a) ** 2 * fresh + (stream[i] * branch[i] * b) ** 2 * noise
        lag = i - k[:i]
        r = prefix[i + 1] / prefix[k[:i] + 1]                  # E[G_{k+1} G_{i+1}]
        abs_dz = 2 * _abs_product_moment((a ** lag - a ** (lag - 1) * b) / 2)
        cross = (g[:i] * g[i] * r - (g[:i] * (p[i] + 2 * q[i]) + g[i] * (p[:i] + 2 * q[:i])) * _STEIN * r
                 + (p[:i] * p[i] / np.pi + 2 * (p[:i] * q[i] + q[:i] * p[i]) / np.pi + q[:i] * q[i] * abs_dz)
                 * (2 / np.pi) * np.arcsin(r))
        own = (g[i] ** 2 - 2 * g[i] * (p[i] + 2 * q[i]) * _STEIN + p[i] ** 2 / np.pi + 4 * p[i] * q[i] / np.pi
               + 2 * q[i] ** 2)
        coherent = (stream[i] * a) ** 2 * coherent + 2 * stream[i] * a * reach[:i] @ cross + own
        reach[:i] *= stream[i] * a
        reach[i] = 1.0
        variance[i + 1] = fresh + coherent
        c[i + 1] = stream[i] * (a * a_back[i] * b_above[i] / b_back[i] * c[i]
                                + b * b_above[i] * (branch[i] * gamma - _STEIN * s * (sign_branch + 2 * step[i])))
    return variance, c


def movement_slope_recursion(depth: int) -> np.ndarray:
    """Width-limit d RMS(h_k change) / d base_lr after the first (sign) Adam step, k = 0..L, for the alpha-half arm.

    Exact first-order Gaussian (Z-dot) calculus of the derivation in docs/research/normalized_stream.md, O(L^2).
    """
    return np.sqrt(_first_step_variances(depth)[0])


def _standardised(mean, var):
    """sd, phi(mean / sd) and erf(mean / (sd sqrt 2)) for N(mean, var); var = 0 is a point mass (phi 0, erf sign)."""
    sd = np.sqrt(var)
    positive = sd > 0
    theta = np.divide(mean, sd, out=np.zeros(np.broadcast(mean, sd).shape), where=positive)
    density = np.where(positive, _DENSITY0 * np.exp(-theta ** 2 / 2), 0.0)
    return sd, density, np.where(positive, erf(theta / np.sqrt(2)), np.sign(mean))


def _normal_abs_moment(mean, var, power: int):
    """E|mean + N(0, var)|**power for power 1 or 3; var may be 0."""
    sd, density, odd = _standardised(mean, var)
    if power == 1:
        return 2 * sd * density + mean * odd
    if power == 3:
        return 2 * sd * density * (2 * var + mean ** 2) + mean * (3 * var + mean ** 2) * odd
    raise ValueError("power must be 1 or 3")


def _relu_square_odd(mean, var):
    """E relu(mean + N)^2 - E relu(-mean + N)^2 for N ~ N(0, var); var may be 0."""
    sd, density, odd = _standardised(mean, var)
    return (mean ** 2 + var) * odd + 2 * mean * sd * density


def _kink_terms(variance: np.ndarray, c: np.ndarray, s: float):
    """Per layer, per unit lr: the |lr| coefficients of the ReLU-kink shifts of the G_{l+1} coefficient and of the
    fresh noise variance, from the first-order input variances E dH_l^2 / lr^2 and Z-dot coefficients c_l / lr.

    An active unit moves by lr D, D = N + sqrt(2) c Q - s sqrt(2/pi) sign Q (N ~ N(0, variance), Q standard normal);
    an inactive one by lr N. Units crossing zero lower the Stein coefficient E[relu(U') Q] by the smooth part
    sqrt(2) c P(U > 0 > U') and change the jump at Q = 0; their squares change E(relu(U') - relu(U))^2.
    """
    mean = np.sqrt(2) * c[:, None] * _HALF_NODES - s * _STEP_OVERLAP     # D given Q > 0; D is symmetric
    var = variance[:, None]
    abs_move = _normal_abs_moment(mean, var, 1) @ _HALF_WEIGHTS
    cube_move = _normal_abs_moment(mean, var, 3) @ _HALF_WEIGHTS
    gamma = (-c * abs_move * _DENSITY0
             + np.sqrt(2) * _relu_square_odd(s * _STEP_OVERLAP, variance) / (4 * np.pi))
    noise = 2 * _DENSITY0 * (_normal_abs_moment(0.0, variance, 3) / 6 - cube_move / 3)
    return gamma, noise


def movement_kink_coefficient(depth: int) -> np.ndarray:
    """k_l (l = 1..L) in m_l(lr) = lr slope_l (1 + k_l |lr| + O(lr^2)) for the first sign step, width limit.

    Heuristic Z-dot calculus, batch 1 (docs/research/normalized_stream.md, "Closed form (heuristic)"). Flipping the
    readout flips the step, so m^2 is even in lr and its |lr|^3 term comes only from the ReLU kinks (`_kink_terms`).
    The recursion is quadratic in its coefficients and linear in its noise, so its variance is a quadratic polynomial
    in the kink scale and the central difference below is the exact derivative. O(L^2).
    """
    variance, c = _first_step_variances(depth)
    gamma, noise = _kink_terms(variance[:-1], c[:-1], depth ** -0.5)
    up, down = (_first_step_variances(depth, lambda l, *_: (sign * gamma[l], sign * noise[l], 0.0))[0]
                for sign in (1, -1))
    return (up - down)[1:] / (4 * variance[1:])


FLIP_TERMS = ("kinked_inputs", "mean_relu")


def movement_flip_curvature(depth: int, step: float = 1e-3, terms: Iterable[str] = FLIP_TERMS) -> float:
    """The ReLU-flip part of j in m_L(lr) = |lr| slope_L (1 + k_L |lr| + j_L lr^2 + ...), width limit (heuristic Z-dot,
    batch 1): (P - k^2) / 2, P the lr^2 coefficient of m_L^2 / (lr slope_L)^2 with every layer's kink shifts
    (`_kink_terms`) taken at its kinked input moments and the active units' flips raising the W_b step's mean relu by
    lr^2 E D^2 / 4 (relative; E relu(U + w) - E[U + w; U > 0] = phi(0) w^2 / 2 for w < 0). The rest of j is the final
    normalisation's -(3/8) slope_L^2 and the flip-free remainder (docs/research/normalized_stream.md). `terms` drops
    "kinked_inputs" (kink shifts at the first-order input moments instead) or "mean_relu", for ablations. Central
    differences in lr with `step`; their error is O(step^2)."""
    terms = set(terms)
    if terms - set(FLIP_TERMS):
        raise ValueError(f"unknown terms {sorted(terms - set(FLIP_TERMS))}")
    s = depth ** -0.5
    e = s * _STEP_OVERLAP
    first_order = _first_step_variances(depth)

    def kinked(lr):
        def shifts(layer, variance, c):
            if "kinked_inputs" not in terms:
                variance, c = first_order[0][layer], first_order[1][layer]
            gamma, noise = _kink_terms(np.array([variance]), np.array([c]), s)
            move = variance + 2 * c * c + e * e - 4 * c * e / np.sqrt(np.pi)          # E D^2
            return lr * gamma[0], lr * noise[0], lr * lr * move / 4 * ("mean_relu" in terms)
        return _first_step_variances(depth, shifts)[0][-1]

    base, up, down = kinked(0.0), kinked(step), kinked(-step)
    k = (up - down) / (4 * step * base)
    return float(((up + down - 2 * base) / (2 * step * step * base) - k * k) / 2)


def branch_factor_inverse_moments(width: int | None) -> dict[str, tuple[float, float]]:
    """n (E F^-1/2 - 1) and n (E F^-1 - 1) for the factors of 2 RMS(b)^2 = X Y: X = 2 chi2_K / n with K ~ Bin(n, 1/2)
    active units and Y = chi2_n / n; exact at `width` (K >= 3, the rest has probability below 2^-n n^2), leading order
    if None."""
    if width is None:
        return {"X": (15 / 8, 5.0), "Y": (3 / 4, 2.0)}
    active = np.arange(3, width + 1)
    weights = binom.pmf(active, width, 0.5)
    weights /= weights.sum()

    def inverse(dof, power):          # E[chi2_dof^-power]
        return np.exp(gammaln(dof / 2 - power) - gammaln(dof / 2)) / 2 ** power

    x = weights @ inverse(active, 0.5) * (width / 2) ** 0.5, weights @ inverse(active, 1.0) * width / 2
    y = inverse(width, 0.5) * width ** 0.5, inverse(width, 1.0) * width
    return {"X": (width * (x[0] - 1), width * (x[1] - 1)), "Y": (width * (y[0] - 1), width * (y[1] - 1))}


def _branch_factor_moments(width: int | None, factor: str = "XY") -> tuple[float, float, float]:
    """n E[a - a'], n E[(a - 1)^2 - (a' - 1)^2] and n E[(a - a')(a - 1)] for the branch factor a = (X Y)^-1/2 when the
    named factors ("XY", "X" or "Y") are replaced by 1, leaving a' (1, Y^-1/2 or X^-1/2)."""
    if factor not in ("XY", "X", "Y"):
        raise ValueError(f"unknown factor {factor!r}")
    moments = branch_factor_inverse_moments(width)
    eps = 0.0 if width is None else 1 / width
    if factor == "XY":
        (x1, x2), (y1, y2) = moments["X"], moments["Y"]
        square = x2 + y2 + x2 * y2 * eps - 2 * (x1 + y1 + x1 * y1 * eps)
        return x1 + y1 + x1 * y1 * eps, square, square
    (r1, r2), (k1, k2) = moments[factor], moments["Y" if factor == "X" else "X"]    # replaced, kept
    return ((1 + k1 * eps) * r1, r2 + k2 * r2 * eps - 2 * r1 - 2 * k1 * r1 * eps,
            r2 - 2 * r1 + eps * (k2 * r2 - k1 * r1 - k2 * r1))


def finite_width_offsets(depth: int, width: int | None = None, step: float = 1e-3,
                         factor: str = "XY") -> dict[str, float]:
    """Layer-local delta method (heuristic Z-dot, batch 1) for the O(1/n) offset of E m_L^2 at lr -> 0: n times the
    drop of E m_L^2 / m_inf^2 when ``linear_movement`` replaces one finite-n RMS by its width limit: the branch RMS in
    the tangent ("branch_tangent") or the gradient ("branch_gradient"), the stream RMS in the tangent ("stream_tangent";
    in the gradient it rescales every lower gradient and drops nothing).

    Per layer, 1/(sqrt 2 RMS b) = (X Y)^-1/2, X = 2 |relu a|^2 / n (variance 5/n), Y = |b|^2 / (n RMS(relu a)^2)
    (2/n): mean 1 + 21/(8n), variance 7/(4n), one variable in the tangent and the gradient. Through the mask, X
    covaries with every mask-weighted average E[M f], relatively 1/n for f free of U and 3/n for the mean relu, so the
    variable covaries with the log amplitudes of the fresh noise, the G coefficient, the W_b sign step and the
    gradient's |M Q| by -1/4, -1/2, -3/2, -1/4 over n. rho / RMS v = (1 + 2 s (1 - s) cos(h, u) / rho^2)^-1/2 with
    E cos^2 = 1/n covaries with the step term's RMS sqrt(1 - cos). `width`: the branch factor's moments exact at that
    width (`_branch_factor_moments`), the rest at leading order. `factor` "X" or "Y" replaces only that factor of the
    branch RMS (``linear_movement``'s "branch_rms_relu" / "branch_rms_wb"); the mask covariances go with X. Central
    differences with `step`."""
    s = depth ** -0.5
    rho2 = (1 - s) ** 2 + s ** 2
    tilt = 4 * s * s * (1 - s) ** 2 / rho2 ** 2           # n E x^2, rho / RMS v = (1 + x)^-1/2

    def variance(layer, **moves):
        def shifts(l, variance_l, c_l):
            if l != layer:
                return 0.0, 0.0, 0.0
            noise = _fresh_noise(variance_l, c_l, s)
            return (moves.get("gamma", 0.0) * (c_l - _STEIN * s), ((1 + moves.get("noise", 0.0)) ** 2 - 1) * noise,
                    moves.get("sign", 0.0))
        scales = {name: 1 + moves.get(name, 0.0) * (np.arange(depth) == layer) for name in SCALES}
        return _first_step_variances(depth, shifts, scales)[0][-1]

    def derivative(layer, x, y=None):
        if y is None:
            return (variance(layer, **{x: step}) - variance(layer, **{x: -step})) / (2 * step)
        if x == y:
            return (variance(layer, **{x: step}) + variance(layer, **{x: -step}) - 2 * variance(layer)) / step ** 2
        return sum(i * j * variance(layer, **{x: i * step, y: j * step}) for i in (1, -1) for j in (1, -1)) / (
            4 * step * step)

    mean, square, cross = _branch_factor_moments(width, factor)
    masked = factor != "Y"
    covariances = {"noise": -1 / 4, "gamma": -1 / 2, "sign": -3 / 2}
    drops = dict.fromkeys(("branch_tangent", "branch_gradient", "stream_tangent"), 0.0)
    for layer in range(depth):
        both = derivative(layer, "branch", "backward")
        for name, own in (("branch_tangent", "branch"), ("branch_gradient", "backward")):
            drops[name] += (mean * derivative(layer, own) + square * derivative(layer, own, own) / 2 + cross * both
                            + masked * (sum(c * derivative(layer, own, x) for x, c in covariances.items())
                                        - (derivative(layer, own, "backward")
                                           + (own == "backward") * derivative(layer, own)) / 4))
        drops["stream_tangent"] += (3 / 8 * tilt * derivative(layer, "stream")
                                    + tilt / 8 * derivative(layer, "stream", "stream")
                                    + s * (1 - s) / (2 * rho2) * derivative(layer, "stream", "step"))
    base = _first_step_variances(depth)[0][-1]
    return {name: float(value / base) for name, value in drops.items()}


DEPTH_CORRECTIONS = ("amplitude", "zdot", "fresh", "overlap", "abs_correlation")


def _continuum_coherent(t, source, x, weights, decay=0.5, amplitude=1.0, abs_scale=1.0) -> float:
    """coh(t): the depth-continuum coherent second moment for the G source `source` (Gauss-Legendre on [0, 1])."""
    u = t * x[:, None]
    w = u * x[None, :]
    r = np.exp(-(u - w) * decay)
    kernel = (source(u) * source(w) * r - (source(u) + source(w)) * amplitude * _SIGN_SOURCE * r
              + amplitude ** 2 * (5 / np.pi + 2 * _abs_product_moment(r * abs_scale / 2)) * (2 / np.pi) * np.arcsin(r))
    integrand = np.exp(-(2 * t - u - w) * decay) * kernel * t * t * x[:, None]
    return 2 * weights @ integrand @ weights


def _legendre_nodes(nodes: int):
    x, weights = np.polynomial.legendre.leggauss(nodes)
    return (x + 1) / 2, weights / 2


def _first_order_source(u, amplitude=1.0, zdot=0.0):
    """The continuum G source per s: -(sqrt(2)/pi)(1 + 4u), with the amplitude and Z-dot shares of its s-correction."""
    return -(np.sqrt(2) / np.pi) * amplitude * (1 + 4 * u * (1 + 2 * zdot))


def movement_slope_depth_limit(s: float = 0.0, nodes: int = 64, corrections=DEPTH_CORRECTIONS) -> float:
    """Depth-continuum d m / d base_lr of ``movement_slope_recursion`` with the named coefficient corrections expanded
    to first order in s = L^-1/2: s = 0 gives m_inf, the s-derivative at 0 the L^-1/2 coefficient (or, with one
    correction named, its share)."""
    unknown = set(corrections) - set(DEPTH_CORRECTIONS)
    if unknown:
        raise ValueError(f"unknown corrections {sorted(unknown)}")
    shift = {name: s if name in corrections else 0.0 for name in DEPTH_CORRECTIONS}
    x, weights = _legendre_nodes(nodes)
    amplitude = 1 + shift["amplitude"]

    def coherent(t):
        return _continuum_coherent(t, lambda u: _first_order_source(u, amplitude, shift["zdot"]), x, weights,
                                   0.5 + shift["overlap"], amplitude, 1 - shift["abs_correlation"])

    coherent_profile = np.array([coherent(t) for t in x])
    return float(np.sqrt(coherent(1.0) + (1 + 2 * shift["fresh"]) * weights @ coherent_profile))


def movement_kink_depth_limit(nodes: int = 64) -> float:
    """Depth limit of ``movement_kink_coefficient(L)[-1]`` from the continuum: with m(t) the first-order profile, the
    kinks shift the G source by (sqrt(2)/pi^2)(m(t)(1+4t) + int_0^t m(u)(1+4u) du) and add -(2/(3 pi)) m(t)^3 to the
    fresh-noise rate."""
    x, weights = _legendre_nodes(nodes)
    coherent = np.array([_continuum_coherent(t, _first_order_source, x, weights) for t in x])
    fit = np.polynomial.Legendre.fit
    fresh = fit(x, coherent, nodes - 1, domain=[0, 1]).integ(lbnd=0)
    profile = np.sqrt(coherent + fresh(x))
    slope = fit(x, profile, nodes - 1, domain=[0, 1])
    drive = fit(x, profile * (1 + 4 * x), nodes - 1, domain=[0, 1]).integ(lbnd=0)

    def shift(u):
        return (np.sqrt(2) / np.pi ** 2) * (slope(u) * (1 + 4 * u) + drive(u))

    def coherent_change(t):   # the coherent moment is quadratic in the source: exact central difference
        up = _continuum_coherent(t, lambda u: _first_order_source(u) + shift(u), x, weights)
        down = _continuum_coherent(t, lambda u: _first_order_source(u) - shift(u), x, weights)
        return (up - down) / 2

    change = coherent_change(1.0) + weights @ [coherent_change(t) for t in x] - (2 / (3 * np.pi)) * weights @ profile ** 3
    second_moment = _continuum_coherent(1.0, _first_order_source, x, weights) + weights @ coherent
    return float(change / (2 * second_moment))


_RULE_NODES, _RULE_WEIGHTS = _legendre_nodes(64)


def _legendre_rule(lo, hi):
    """Gauss-Legendre nodes and weights on [lo, hi] (arrays, broadcast), shape (..., 64)."""
    lo, hi = np.asarray(lo, dtype=float)[..., None], np.asarray(hi, dtype=float)[..., None]
    return lo + (hi - lo) * _RULE_NODES, (hi - lo) * _RULE_WEIGHTS


def _active_change_moments(mu, u, tau, flips: bool):
    """E dr, E dr^2 over xi for an active unit (u > 0), dr = relu(mu + tau xi) - u, or mu + tau xi - u without flips;
    written without cancellation, as dr is O(lr)."""
    gap = mu - u
    if not flips:
        return gap, gap * gap + tau * tau
    if tau == 0:
        change = np.maximum(mu, 0) - u
        return change, change * change
    t = mu / tau
    cdf, pdf = ndtr(t), _DENSITY0 * np.exp(-t * t / 2)
    return (gap + tau * (pdf - t * ndtr(-t)),
            gap * gap * cdf + 2 * gap * tau * pdf + tau * tau * (cdf - t * pdf) + u * u * ndtr(-t))


def _sign_step_layer_integrals(rho, tau, c, e, flips: bool) -> np.ndarray:
    """E dr^2, E[dr relu U], E[r' Q], E[1[U>0] r'] for the moved pre-activation a' = rho U + tau xi + 1[U>0] d(Q),
    d = sqrt(2) c Q - e sign Q (U, xi, Q independent standard normals), r' = relu a' (or 1[U>0] a' without flips) and
    dr = r' - relu U; by quadrature, split where an active unit's mean crosses zero."""
    q, q_weights = _legendre_rule(0.0, 10.0)
    q = np.r_[q, -q]
    q_weights = np.r_[q_weights, q_weights] * _DENSITY0 * np.exp(-q * q / 2)
    shift = np.sqrt(2) * c * q - e * np.sign(q)
    totals = np.array([0.0, 0.0, 0.0, _DENSITY0])             # E[1[U>0] relu U] = phi(0)
    ends = [np.zeros_like(q), np.full_like(q, 10.0)]
    if flips:
        cross, width = -shift / rho, 12 * tau / rho
        ends = np.sort(np.clip(np.stack([ends[0], cross - width, cross, cross + width, ends[1]]), 0, 10), axis=0)
    for lo, hi in zip(ends[:-1], ends[1:]):
        u, weights = _legendre_rule(lo, hi)
        first, second = _active_change_moments(rho * u + shift[:, None], u, tau, flips)
        weights = weights * _DENSITY0 * np.exp(-u * u / 2) * q_weights[:, None]
        totals += [np.sum(weights * second), np.sum(weights * first * u), np.sum(weights * first * q[:, None]),
                   np.sum(weights * first)]
    if flips and tau > 0:            # inactive units switched on (U < 0): they add only to E dr^2
        u, weights = _legendre_rule(-min(12 * tau / rho, 10.0), 0.0)
        t = rho * u / tau
        second = (rho * rho * u * u + tau * tau) * ndtr(t) + rho * u * tau * _DENSITY0 * np.exp(-t * t / 2)
        totals[0] += np.sum(weights * _DENSITY0 * np.exp(-u * u / 2) * second)
    return totals


def width_limit_sign_step(depth: int, lrs: Sequence[float], particles: int, seed: int,
                          flips: bool = True) -> np.ndarray:
    """E m_L^2 after the first sign step at each base lr (lrs[0] must be 0), width limit under the heuristic Z-dot
    rules, exact in lr; shares no code with the recursion. Per coordinate the law is linear in independent Gaussians
    (H_0; per layer Z_l, the fresh xi_l, the backward Y_l with G_{l+1} = A G_l + B Y_l, X_l = B G_l - A Y_l) with
    scalar coefficients and the step's signs; the coefficients follow from layer integrals over (U_l, Q_l, the fresh
    part of W_a h_l'), done by quadrature, so the ReLU flips add no sampling noise. The Gaussians are `particles`
    samples, eightfold antithetic (forward, backward and fresh variables flipped), so odd moments vanish exactly; the
    normalisations use the sample. ``flips=False`` keeps the init ReLU masks after the step."""
    lrs = np.asarray(lrs, dtype=float)
    if lrs[0] != 0:
        raise ValueError("lrs[0] must be 0 (the init path)")
    rng = np.random.default_rng(seed)
    signs = np.array(np.meshgrid([1, -1], [1, -1], [1, -1], indexing="ij")).reshape(3, 8)
    s = depth ** -0.5
    rho = pre_norm_rms(s)
    a, b = (1 - s) / rho, s / rho

    def draw(group):                  # 0: forward, 1: backward, 2: fresh
        x = rng.standard_normal(particles // 8)
        return np.concatenate([sign * x for sign in signs[group]])

    def normalised(x):
        return x / np.sqrt(np.mean(x * x, axis=0))

    h = normalised(draw(0))[:, None] * np.ones(len(lrs))
    g = draw(1)
    for _ in range(depth):
        y, z, xi = draw(1), draw(0), draw(2)
        x, g = b * g - a * y, a * g + b * y
        start = h[:, :1]
        overlap = np.mean(h * start, axis=0)
        spread = np.sqrt(np.mean((h - overlap * start) ** 2, axis=0))       # the fresh part of W_a h'
        zdot = np.mean((h - start) * x[:, None], axis=0)                    # E[h' X]; E[h X] = 0
        step = s * lrs * np.mean(np.sign(start) * h, axis=0)                # the W_a step's <sign h, h'> / n
        square, cross, stein, mean_relu = np.array([
            _sign_step_layer_integrals(overlap[i], spread[i], zdot[i], step[i], flips) for i in range(len(lrs))]).T
        branch = (np.sqrt(2) * (0.5 + cross) * z[:, None] + np.sqrt(square - 2 * cross * cross) * xi[:, None]
                  + stein * g[:, None] - s * lrs * mean_relu * np.sign(g)[:, None])
        u = normalised(branch)
        sign_step = np.sign((u[:, :1] - start) * g[:, None])
        h = normalised(h + s * (1 - s * lrs * sign_step) * (u - h))
    return np.mean((h - h[:, :1]) ** 2, axis=0)


def width_limit_lr_coefficients(depth: int, particles: int, seed: int, step: float = 1e-3,
                                points: int = 6) -> dict[str, float]:
    """slope, k, j, j_flip and j_x of m_L = |lr| slope (1 + k |lr| + j lr^2 + ...) from ``width_limit_sign_step`` with
    and without flips on one particle sample: E m^2 / lr^2 interpolated at lr = step, ..., points * step. j_x = j
    without flips + (3/8) slope^2 with the sample's own slope."""
    lrs = step * np.arange(points + 1)

    def coefficients(flips):
        values = width_limit_sign_step(depth, lrs, particles, seed, flips)[1:] / lrs[1:] ** 2
        c0, c1, c2 = np.polynomial.polynomial.polyfit(lrs[1:], values, points - 1)[:3]
        return np.sqrt(c0), c1 / (2 * c0), (c2 / c0 - (c1 / (2 * c0)) ** 2) / 2
    slope, k, j = coefficients(True)
    _, _, j_free = coefficients(False)
    return {"slope": float(slope), "k": float(k), "j": float(j), "j_flip": float(j - j_free),
            "j_x": float(j_free + 3 / 8 * slope ** 2)}
