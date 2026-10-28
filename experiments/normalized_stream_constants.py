"""Explicit constants of the normalised-stream init transport bound (docs/research/hdepth_one_step.md, "Init suffix
bound" item 3 and "Stream ε > 0" (P)): branch moments by quadrature over their exact reduction, then the closed-form
per-block bounds. Nothing here is fitted or measured."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _chi2_log_grid(k: int, low: float, points: int):
    """Trapezoid nodes and weights for E f(X), X ~ chi^2_k, in t = log X."""
    t = np.linspace(low, math.log(k + 60 * math.sqrt(k) + 100), points)
    weights = np.exp(stats.chi2.logpdf(np.exp(t), k) + t) * (t[1] - t[0])
    weights[[0, -1]] /= 2
    return np.exp(t), weights


def branch_derivative_moments(width: int, eps: float) -> dict[str, float]:
    """Moments of the branch at init by quadrature over the exact reduction to k ~ Bin(n, 1/2) active units,
    R = |relu(W_a h)|^2 ~ chi^2_k and V ~ chi^2_n, with s^2 = RV/n^2 + eps and g = Db e:
    E[|g|^2 | k, R, V] = (k-1)(n-1)/(n^2 s^2) + eps^2 (V+k-1)/(n^2 s^6).

    ``square`` is E|g|^2 (``window`` and ``two`` its k = 1 and k = 2 parts), ``first`` bounds E|g| (conditional
    Jensen), ``operator`` bounds E||Db P_h||^2 (Gordon's bound on the active Gaussian blocks; ``operator_window`` its
    k = 1 part) and ``defect`` is E(1 - |b|^2/n)."""
    n = width
    variance, variance_weights = _chi2_log_grid(n, math.log(n) - 14, 800)
    result = dict.fromkeys(("square", "first", "operator", "window", "operator_window", "two"), 0.0)
    result["defect"] = 2.0 ** -n
    for k in range(1, n + 1):
        probability = math.comb(n, k) / 2 ** n
        if probability < 1e-18:
            continue
        radius, radius_weights = _chi2_log_grid(k, -75, 6000)
        weights = np.outer(radius_weights, variance_weights) * probability
        s2 = np.outer(radius, variance) / n ** 2 + eps
        tail = eps ** 2 * (variance[None, :] + k - 1) / (n ** 2 * s2 ** 3)
        square = (k - 1) * (n - 1) / (n ** 2 * s2) + tail
        gordon_out = ((math.sqrt(n) + math.sqrt(k - 1)) ** 2 + 1) / n if k > 1 else 0.0
        gordon_in = ((math.sqrt(k) + math.sqrt(n - 1)) ** 2 + 1) / n
        parts = {"square": square, "first": np.sqrt(square), "defect": eps / s2,
                 "operator": 2 * gordon_out * gordon_in / s2 + 4 * n * gordon_in * tail}
        for key, value in parts.items():
            result[key] += float((weights * value).sum())
        if k == 1:
            result["window"], result["operator_window"] = result["square"], result["operator"]
        if k == 2:
            result["two"] = result["square"] - result["window"]
    return result


def truncated_moments(moments: dict[str, float], width: int, eps: float) -> tuple[dict[str, float], float]:
    """Moments conditional on the block avoiding the k = 1 window {one active unit, its pre-activation < eps^(1/4)},
    and the window's probability. On it E[|g|^2; k = 1] <= n 2^-n eps^(1/2) n^4 E V^-2 (s^2 >= RV/n^2), n > 4."""
    n = width
    probability = math.sqrt(2 / math.pi) * eps ** 0.25 * n / 2 ** n
    tail = n / 2 ** n * math.sqrt(eps) * n ** 4 / ((n - 2) * (n - 4))
    operator_tail = 4 * n * ((1 + math.sqrt(n - 1)) ** 2 + 1) / n * tail
    kept = {**moments, "square": moments["square"] - moments["window"] + tail, "window": tail,
            "operator": moments["operator"] - moments["operator_window"] + operator_tail,
            "operator_window": operator_tail}
    return {key: value / (1 - probability) for key, value in kept.items()}, probability


def frame_function_bounds(cp: float) -> tuple[float, ...]:
    """Bounds, over |rho| <= beta <= 1, q <= 1 and c' <= cp, on f0 = N'^-1/2 (N' = 1 + 2c' rho + c'^2 beta^2 >=
    (1 - c')^2), its first two c'-derivatives, |C'|, |C''| for C = cos θ = (1 + c' rho) f0, and |S'| for
    S = sin θ = c' q f0."""
    f0 = 1 / (1 - cp)
    f1 = (1 + cp) / (1 - cp) ** 3
    f2 = 1 / (1 - cp) ** 3 + 3 * (1 + cp) ** 2 / (1 - cp) ** 5
    return f0, f1, f2, f0 + (1 + cp) * f1, 2 * f1 + (1 + cp) * f2, f0 + cp * f1


def per_block_bounds(width: int, cp: float, moments: dict[str, float]) -> dict[str, float]:
    """mu_2 <= 1 + c'^2 M2 + c'^3 M3 and lambda >= 1 - c'^2 Lambda2 - c'^3 Lambda3 for c' <= cp, with
    |d lambda / d c'| <= c' slope and |lambda(c', eps') - lambda(c', eps)| <= c'^2 log-scale bound eta * scale when
    the branch eps changes by a factor at most (1 - eta)^-2 (``scale`` multiplies eta)."""
    n, g1, g2 = width, moments["first"], moments["square"]
    f0, f1, f2, c1, c2, s1 = frame_function_bounds(cp)
    kink = f2 + 2 * f1 * c1 + f0 * c2
    cosine = c1 * f0 + cp ** 2 * f0 ** 2 * f1
    sine = s1 * f0 + cp * f0 * f1
    return {
        "M2": g2 - (1 - moments["defect"]) + 4 * math.sqrt(g2 / n) + 4 / n,
        "M3": 2 * (g1 + 1) + (2 + cp) * (g2 + 1) + (2 + cp) ** 2 / (1 - cp) ** 2 * (2 * (g1 + 1) + cp * (g2 + 1)),
        "Lambda2": 0.5 + math.sqrt(g2 / n) + 1 / (n - 1) + math.sqrt(g2 / (n - 1)),
        "Lambda3": (g1 / 2 + 3 / 8 * (2 + cp) ** 2 * g1 / (1 - cp) ** 5 + 1.5 * (2 + cp) * (1 + g1) / (1 - cp) ** 5
                    + g1 / (1 - cp) ** 3 + (1 + cp) * (2 + g1) / (1 - cp) ** 5),
        "slope": kink + g1 * (f0 + f1 + cp * f0 ** 3 + cosine + f0 ** 2 + sine),
        "scale": kink + g1 * (3.2 * f0 + f1 + 3.2 * cp * f0 ** 3 + cosine + 3.2 * f0 ** 2 + sine),
    }


def init_suffix_bound(width: int, depth: int, moments: dict[str, float]) -> float:
    """Bound on E sup_(l<m) ||T_(m<-l)||^2 at stream eps = 0: the smaller of Doob's 16 (n-1) mu_2^L max(1, lambda^-2L)
    and the interval sum (n-1) sum_(l<m) mu_2^(m-l)."""
    c = depth ** -0.5
    cp = c / (1 - c)
    bounds = per_block_bounds(width, cp, moments)
    growth = max(0.0, depth * cp ** 2 * (bounds["M2"] + cp * bounds["M3"]))
    shrink = cp ** 2 * (bounds["Lambda2"] + cp * bounds["Lambda3"])
    logs = [math.log((width - 1) * depth * (depth + 1) / 2) + growth]
    if shrink < 1:
        logs.append(math.log(16 * (width - 1)) + growth + 2 * depth * shrink / (1 - shrink))
    return math.exp(min(min(logs), 700.0)) if min(logs) < 700 else math.inf


def stream_eps_bounds(width: int, depth: int, eps: float, moments: dict[str, float]) -> dict[str, float]:
    """The per-block bounds (P) of the stream eps > 0 theorem on r in [1 - eta, 1], eta = 64 eps, and the quantities
    its conditions use: ``mu`` = sup_r mu_2(r), ``lambda`` a lower bound on lambda(1), ``drift`` = sup_r
    |lambda(r) - lambda(1)|, ``N2`` = E sup_r ||Psi||^2, ``D2`` = E sup_r ||d_r Psi||^2, ``B0`` = sqrt(n - 1)
    sup_a mu^(a/2) lambda^-a, ``merge`` = l sqrt(N2) (l = 40 eps), ``budget`` = L drift B0 and ``tail`` = the bound
    4 eta^2 (1 + 2 B0)^2 L D2 / (1 - merge)^2 on P(G^c)."""
    n, eta = width, 64 * eps
    c = depth ** -0.5
    cp = c / (1 - c)
    step = c / ((1 - c) * (1 - eta) + c)
    gp = step / (1 - step)
    widened = {**moments, **{key: moments[key] / (1 - eta) ** 4 for key in ("square", "operator")},
               **{key: moments[key] / (1 - eta) ** 2 for key in ("first", "defect")}}
    wide, base = per_block_bounds(n, gp, widened), per_block_bounds(n, cp, moments)
    mu = 1 + gp ** 2 * max(0.0, wide["M2"] + gp * wide["M3"])
    lam = 1 - cp ** 2 * (base["Lambda2"] + cp * base["Lambda3"])
    drift = (gp - cp) * gp * wide["slope"] + eta * gp ** 2 * wide["scale"]
    norm = 1 - 2 * step
    operator = widened["operator"]
    n2 = 2 * (1 + step ** 2 * operator) / norm ** 2
    flat = c / (1 - eta) ** 2 / norm
    tilt = 2 / (1 - eta) * step / norm
    alpha0 = flat * (1 + 6 / norm) + tilt * 1.5 / norm
    alpha1 = flat * (1 + 6 * step / norm) + tilt * 1.5 * (1 + step / norm)
    d2 = 2 * alpha0 ** 2 + 2 * alpha1 ** 2 * operator
    log_b0 = 0.5 * math.log(n - 1) + max(0.0, depth * (0.5 * math.log(mu) - math.log(lam))) if lam > 0 else math.inf
    b0 = math.exp(log_b0) if log_b0 < 700 else math.inf
    merge = 40 * eps * math.sqrt(n2)
    return {"mu": mu, "lambda": lam, "drift": drift, "N2": n2, "D2": d2, "B0": b0, "merge": merge,
            "budget": depth * drift * b0,
            "tail": 4 * eta ** 2 * (1 + 2 * b0) ** 2 * depth * d2 / (1 - merge) ** 2 if merge < 1 else math.inf}
