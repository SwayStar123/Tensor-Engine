"""O(1) constants of unit scaling, computed from the assumed input distribution (never fitted).

The exponent engine says how scales grow; unit scaling also needs the constants, e.g. the RMS of
silu(z) for a unit Gaussian z, so that every tensor can be made exactly unit at init. Assumptions,
stated so a mismatch can be traced: pre-activations are Gaussian; the two inputs of a product are
independent; attention scores at init are i.i.d. Gaussian across keys and values are independent
across positions (causal attention: query t averages over t + 1 keys; unmasked: over all of them).

Correlation across positions: tensors are summarised by (RMS, rho), rho = E<v_t, v_s> / E|v|^2 for
positions t != s (uncentred cosine). Nonlinearities with a non-zero mean create it, attention's
overlapping averages create it, sums mix it; see `act_corr` and `attend_out`.

u-muP fits its attention and gated-SiLU constants empirically; here they are integrals.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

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


def gaussian_mean(f, feature: float = 1.0, breaks=(), error: bool = False):
    """E[f(z)] for z ~ N(0, 1), by composite Gauss-Legendre quadrature that is accurate at every scale of f.

    ``feature``: the length scale, in z, on which f varies (a kink or a transition of width 1/r in z has feature 1/r;
    e.g. f(z) = phi(r z)^2 for an activation phi with O(1) features has feature 1/r). The panels have width
    PANEL min(1, feature), so a kink or transition is always resolved, whatever the scale. ``breaks``: locations of
    kinks of f (they become panel boundaries; a kink at 0 always is one).

    Error bound (stated; tested against high-precision references in tests/test_constants.py). (1) Truncation to
    [-TAIL, TAIL]: P(|z| > 10) = 1.5e-23, so for |f(z)| <= C (1 + |z|)^q (the activations' squares: q <= 2) the omitted
    part is below 1e-20 C. (2) Each panel of half-width a (in the units of f's length scale) integrates a function
    analytic with distance d to its nearest complex singularity with GL_ORDER = 24 nodes to the Bernstein-ellipse bound
    (64/15) M rho^(-2 GL_ORDER) a / (rho^2 - 1), rho = d/a + sqrt((d/a)^2 + 1), M the maximum of the integrand on the
    ellipse: with a <= 1/2 and d >= pi/2 (tanh, sigmoid, silu; the entire functions gelu and sin have none)
    rho >= 6.4, so rho^-48 < 1e-38 and the quadrature error is far below the double-precision rounding of the sum
    (~1e-16 relative). (3) Nothing is assumed about f beyond this: ``error=True`` also returns the a-posteriori estimate
    |Q(h) - Q(h/2)|, the difference with the rule on panels of half the width (an estimate, not a bound).
    The 120-node Gauss-Hermite rule this replaces has no such guarantee: its nodes are ~0.6 apart in z at the
    centre and ~3 / sqrt(120) at most, so a feature of width 1/r < 0.3 is under-resolved (r >~ 4; finding in
    tests/test_claims_act_lower.py).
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


@lru_cache(maxsize=None)
def _mean_sum_p2(keys: int, score_rms: float, samples: int = 20000) -> float:
    """E[sum_k p_k^2] for p = softmax of `keys` i.i.d. N(0, score_rms^2) scores: a fixed-seed numerical
    integral (Monte Carlo); exact for keys = 1."""
    if keys == 1:
        return 1.0
    rng = np.random.default_rng(0)
    s = rng.standard_normal((samples, keys)) * score_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float((p ** 2).sum(axis=1).mean())


# 2-D expectations use a dense trapezoid grid: kinks (relu) defeat Gauss-Hermite in 2-D
_N2 = np.linspace(-8.0, 8.0, 801)
_W2 = np.exp(-_N2 ** 2 / 2)
_W2 = _W2 / _W2.sum()


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho (2-D quadrature)."""
    f = ACTIVATIONS[fn]
    z1, z2 = np.meshgrid(_N2, _N2, indexing="ij")
    w = np.outer(_W2, _W2)
    x = input_rms * z1
    y = input_rms * (rho * z1 + math.sqrt(max(0.0, 1 - rho * rho)) * z2)
    return float((w * f(x) * f(y)).sum() / (w * f(x) ** 2).sum())


@lru_cache(maxsize=None)
def attend_moments(seq_len: int, score_rms: float, mask: str = "causal") -> tuple[np.ndarray, np.ndarray]:
    """(S_t, M_tt') for attention with i.i.d. scores, S_t = E[sum_k p_tk^2] and M_tt' = E[sum_k p_tk p_t'k]
    (different queries' scores are independent). ``mask="causal"``: query t sees itself and t earlier keys,
    so S_t is over t + 1 keys and M_tt' = 1 / (max(t, t') + 1) (they share min(t, t') + 1 keys, each
    weighted 1/(t+1) on average). ``mask="none"``: every query sees all seq_len keys, so S_t is over
    seq_len keys for every t and M_tt' = 1 / seq_len. Any other ``mask`` is a key restriction a primitive noted (a
    hashable object with ``moments(seq_len, score_rms)``, e.g. `primitives.keymask.Visibility`), which gives them."""
    if not isinstance(mask, str):
        return mask.moments(seq_len, score_rms)
    t = np.arange(seq_len)
    if mask == "none":
        S = np.full(seq_len, _mean_sum_p2(seq_len, score_rms))
        return S, np.full((seq_len, seq_len), 1.0 / seq_len)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    S = np.array([_mean_sum_p2(k + 1, score_rms) for k in range(seq_len)])
    return S, 1.0 / (np.maximum(t[:, None], t[None, :]) + 1)


@lru_cache(maxsize=None)
def _act_corr_grid(fn: str, input_rms: float, derivative: bool) -> np.ndarray:
    """h(rho) = E[g(x) g(y)] / E[g(x)^2] on a grid of 41 correlations in [-1, 1], g = fn or its derivative (central difference)."""
    f = ACTIVATIONS[fn]
    g = (lambda x: (f(x + 1e-5) - f(x - 1e-5)) / 2e-5) if derivative else f
    z1, z2 = np.meshgrid(_N2, _N2, indexing="ij")
    w = np.outer(_W2, _W2)
    x = input_rms * z1
    gx = g(x)
    norm = (w * gx ** 2).sum()
    out = []
    for rho in np.linspace(-1.0, 1.0, 41):
        y = input_rms * (rho * z1 + math.sqrt(max(0.0, 1 - rho * rho)) * z2)
        out.append((w * gx * g(y)).sum() / norm if norm > 0 else 0.0)
    return np.array(out)


def act_corr_map(fn: str, input_rms: float, derivative: bool = False):
    """The vectorised map rho -> E[g(x) g(y)] / E[g(x)^2] of an activation's output correlation (``derivative``: of its backward
    factor fn'(x)) from its inputs' (Mehler's formula, by 2-D quadrature on a grid of correlations, interpolated; h(1) = 1)."""
    grid = _act_corr_grid(fn, round(input_rms, 3), derivative)
    return lambda rho: np.interp(rho, np.linspace(-1.0, 1.0, 41), grid)


def _attend_rows(seq_len: int, score_rms: float, mask: str):
    """Per query row: the allowed keys (boolean), E p^2 of one weight and E p p' of two distinct weights. By exchangeability of
    the i.i.d. scores E p = 1 / k, E p^2 = S / k and E p p' = (1 - S) / (k (k - 1)) with S = E Sum p^2 over the k allowed keys."""
    if not isinstance(mask, str):
        raise NotImplementedError("attention correlations for a key restriction other than causal / none")
    S, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    rows = []
    for t in range(seq_len):
        allowed = np.arange(seq_len) <= t if mask == "causal" else np.ones(seq_len, dtype=bool)
        k = int(allowed.sum())
        rows.append((allowed, S[t] / k, (1.0 - S[t]) / (k * (k - 1)) if k > 1 else 0.0, k))
    return rows


def attend_output_correlation(seq_len: int, score_rms: float, value_corr: np.ndarray, mask: str = "causal") -> np.ndarray:
    """The correlation matrix (unit diagonal) of attention's outputs at the positions of one sequence, for values whose
    correlation across positions is ``value_corr``: cov(o_t, o_t') = Sum_ss' E[p_ts p_t's'] C_ss' (different queries' scores
    independent: E p_ts p_t's' = 1 / (k_t k_t')), the diagonal with the row's own second moments."""
    rows = _attend_rows(seq_len, score_rms, mask)
    pbar = np.array([a / k for a, _, _, k in rows], dtype=float)
    cov = pbar @ value_corr @ pbar.T
    for t, (allowed, e2, e11, k) in enumerate(rows):
        c = value_corr[np.ix_(allowed, allowed)]
        cov[t, t] = e2 * np.trace(c) + e11 * (c.sum() - np.trace(c))
    d = np.sqrt(np.diag(cov))
    return cov / d[:, None] / d[None, :]


def attend_value_covariance(seq_len: int, score_rms: float, query_corr: np.ndarray, mask: str = "causal") -> np.ndarray:
    """The covariance matrix (over keys) of the gradient that attention passes to its values, dv_s = Sum_t p_ts g_t, for
    query gradients g_t of unit energy and correlation ``query_corr`` across positions: cov(dv_s, dv_s') =
    Sum_tt' E[p_ts p_t's'] G_tt' (its diagonal averages to the position-averaged Sum_t p_ts^2 of `attend_moments`)."""
    rows = _attend_rows(seq_len, score_rms, mask)
    pbar = np.array([a / k for a, _, _, k in rows], dtype=float)
    off = query_corr - np.diag(np.diag(query_corr))
    cov = pbar.T @ off @ pbar
    for t, (allowed, e2, e11, k) in enumerate(rows):
        block = np.outer(allowed, allowed).astype(float)
        cov += (e2 - e11) * np.diag(allowed.astype(float)) * query_corr[t, t] + e11 * block * query_corr[t, t]
    return cov


def attend_overlap(seq_len: int, score_rms: float, mask: str = "causal") -> float:
    """The mean correlation of two queries' weight rows over the keys, E Sum_s p_ts p_t's / sqrt(E Sum p_ts^2 E Sum p_t's^2)
    over distinct pairs: how much two positions' Jacobians through the same attention share."""
    S, M = attend_moments(seq_len, round(score_rms, 3), mask)
    cos = M / np.sqrt(S[:, None] * S[None, :])
    t = len(S)
    return float((cos.sum() - np.trace(cos)) / (t * (t - 1))) if t > 1 else 0.0


def attend_out(seq_len: int, score_rms: float, value_rms: float, value_rho: float,
               mask: str = "causal") -> tuple[float, float]:
    """(RMS, rho) of attention's output (``mask``: see `attend_moments`) for values with RMS value_rms and
    cross-position correlation value_rho. Per query E|o_t|^2 = r^2 P_t, P_t = (1 - rho) S_t + rho; per pair
    E<o_t, o_t'> = r^2 [(1 - rho) M_tt' + rho]. RMS is over all positions; rho is the mean per-pair
    cosine (what a per-position norm downstream sees), not a ratio of averages: with a causal mask early
    queries average few keys and have much larger norms."""
    S, M = attend_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * S + value_rho
    cross = (1 - value_rho) * M + value_rho
    cos = cross / np.sqrt(power[:, None] * power[None, :])
    n = len(S)
    rho = float((cos.sum() - np.trace(cos)) / (n * (n - 1))) if n > 1 else 1.0
    return value_rms * math.sqrt(float(power.mean())), rho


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
        f, h = ACTIVATIONS[fn], 1e-5
        return abs(float((f(h) - f(-h)) / (2 * h)))
    f, h = ACTIVATIONS[fn], 1e-5
    breaks = tuple(x / r for x in REGISTRY[fn].breakpoints)
    return math.sqrt(gaussian_mean(lambda z: ((f(r * z + h) - f(r * z - h)) / (2 * h)) ** 2,
                                   feature=1.0 / r, breaks=breaks))


def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0, samples: int = 20000) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At vanishing logits (a muP readout at init: the logit scale tends
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 by a
    fixed-seed Monte Carlo (like `attend_moments`)."""
    if classes == 1:
        return 0.0
    if logit_rms < 1e-6:
        return (classes - 1) / classes ** 2
    rng = np.random.default_rng(0)
    s = rng.standard_normal((samples, classes)) * logit_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return (float((p ** 2).sum(axis=1).mean()) - 2.0 / classes + 1.0) / classes


@lru_cache(maxsize=None)
def _softmax_draws(keys: int, score_rms: float, samples: int = 20000) -> np.ndarray:
    """``samples`` fixed-seed draws of p = softmax of ``keys`` i.i.d. N(0, score_rms^2) scores (rows)."""
    s = np.random.default_rng(0).standard_normal((samples, keys)) * score_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _causal_mean(per_row, seq_len: int, mask: str) -> float:
    """Average over the query rows t of a softmax of ``mask`` ('causal': row t has t + 1 keys; 'none': every row has all
    ``seq_len`` keys, as `attend_moments`) of ``per_row(keys)``."""
    if mask == "none":
        return per_row(seq_len)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    return float(np.mean([per_row(k + 1) for k in range(seq_len)]))


def softmax_forward_energy(seq_len: int, score_rms: float, mask: str = "causal") -> float:
    """Position-averaged E sum_k p_tk^2 over the query rows t of a softmax with i.i.d. Gaussian scores: attention's forward
    weight energy (fixed-seed Monte Carlo; exact for one key and at vanishing scores, where p is uniform)."""
    score_rms = round(score_rms, 3)

    def row(keys: int) -> float:
        if keys == 1:
            return 1.0
        if score_rms < 1e-6:
            return 1.0 / keys
        return float((_softmax_draws(keys, score_rms) ** 2).sum(axis=1).mean())
    return _causal_mean(row, seq_len, mask)


def softmax_backward_energy(seq_len: int, score_rms: float, row_energy, mask: str = "causal") -> float:
    """Position-averaged E sum_k dS_tk^2 / sigma_p^2 for weight gradients of mean square sigma_p^2 per entry: the row's score-gradient
    energy ``row_energy(p)`` (claim `softmax_backward_second_moment`: exact for fixed p, the claim's formula on the last axis)
    averaged over i.i.d. Gaussian scores by a fixed-seed Monte Carlo; exact for one key and at vanishing scores (p uniform)."""
    score_rms = round(score_rms, 3)

    def row(keys: int) -> float:
        if keys == 1:
            return 0.0
        if score_rms < 1e-6:
            return float(row_energy(np.full(keys, 1.0 / keys)))
        return float(row_energy(_softmax_draws(keys, score_rms)).mean())
    return _causal_mean(row, seq_len, mask)


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| for x ~ N(0, input_rms^2) (the mean absolute value of an activation's backward factor, as
    `act_derivative_rms`): the mean |.| of a gradient passed through it is its mean |.| times this (independent factors)."""
    r = abs(input_rms)
    if r == 0:
        f, h = ACTIVATIONS[fn], 1e-5
        return abs(float((f(h) - f(-h)) / (2 * h)))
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


def attend_across(seq_len: int, score_rms: float, value_rho: float, mask: str = "causal") -> float:
    """The correlation of the attention outputs at two positions of two DIFFERENT sequences, averaged over the positions: the
    weights of each sum to 1, so the shared part of the values (their correlation ``value_rho`` between the sequences) is kept
    while the independent part shrinks with each query's weight energy S_t: E<o_t, o'_t'> = rho r^2 and E|o_t|^2 =
    r^2 ((1 - rho) S_t + rho), so the cosine is rho / sqrt(power_t power_t')."""
    S, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * S + value_rho
    cos = value_rho / np.sqrt(power[:, None] * power[None, :])
    return float(cos.mean())
