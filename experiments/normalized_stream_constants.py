"""Explicit constants of the normalised-stream init transport bound (docs/research/hdepth_one_step.md, "Init suffix
bound" item 3 and "Stream ε > 0" (P)): branch moments by quadrature over their exact reduction, then the closed-form
per-block bounds. Nothing here is fitted or measured; ``python -m experiments.normalized_stream_constants`` prints the
doc's tables."""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy import stats

SHIPPED_EPS = 1e-12
SKIPPED = 1e-18         # k >= 3 terms below this probability are bounded, not integrated


def _chi2_log_grid(k: int, low: float, points: int):
    """Trapezoid nodes and weights for E f(X), X ~ chi^2_k, in t = log X."""
    t = np.linspace(low, math.log(k + 60 * math.sqrt(k) + 100), points)
    weights = np.exp(stats.chi2.logpdf(np.exp(t), k) + t) * (t[1] - t[0])
    weights[[0, -1]] /= 2
    return np.exp(t), weights


def _gordon(rows: int, columns: int, width: int) -> float:
    """E||G||^2 <= ((sqrt rows + sqrt columns)^2 + 1)/n for a Gaussian rows x columns block with N(0, 1/n) entries
    (Gordon's mean plus the Gaussian Poincare variance 1/n)."""
    return ((math.sqrt(rows) + math.sqrt(columns)) ** 2 + 1) / width if rows and columns else 0.0


def _skipped_bound(width: int, k: int) -> dict[str, float]:
    """Bounds on the conditional moments given k >= 3 active units, any eps: E[1/s^2 | k] <= n^2/((k-2)(n-2)) and the
    eps-terms are <= (V+k-1)/(RV) since eps <= s^2."""
    n = width
    inverse = n ** 2 / ((k - 2) * (n - 2))
    tail = (1 + (k - 1) / (n - 2)) / (k - 2)
    square = (k - 1) * (n - 1) / n ** 2 * inverse + tail
    return {"square": square, "first": math.sqrt(square), "defect": 1.0,
            "operator": 2 * _gordon(n, k - 1, n) * _gordon(k, n - 1, n) * inverse
            + 4 * n * _gordon(k, n - 1, n) * tail}


def branch_derivative_moments(width: int, eps: float, points: tuple[int, int] = (6000, 800)) -> dict[str, float]:
    """Moments of the branch at init by quadrature over the exact reduction to k ~ Bin(n, 1/2) active units,
    R = |relu(W_a h)|^2 ~ chi^2_k and V ~ chi^2_n, with s^2 = RV/n^2 + eps and g = Db e:
    E[|g|^2 | k, R, V] = (k-1)(n-1)/(n^2 s^2) + eps^2 (V+k-1)/(n^2 s^6).

    ``square`` is E|g|^2 (``window`` and ``two`` its k = 1 and k = 2 parts), ``first`` bounds E|g| (conditional
    Jensen), ``operator`` bounds E||Db P_h||^2 (Gordon's bound on the active Gaussian blocks; ``operator_window`` its
    k = 1 part) and ``defect`` is E(1 - |b|^2/n). Terms with k >= 3 and probability below ``SKIPPED`` enter through
    ``_skipped_bound``; ``points`` sets the (R, V) grids (refinement check)."""
    n = width
    variance, variance_weights = _chi2_log_grid(n, math.log(n) - 14, points[1])
    result = dict.fromkeys(("square", "first", "operator", "window", "operator_window", "two"), 0.0)
    result["defect"] = 2.0 ** -n
    for k in range(1, n + 1):
        probability = math.comb(n, k) / 2 ** n
        if k >= 3 and probability < SKIPPED:
            for key, value in _skipped_bound(n, k).items():
                result[key] += probability * value
            continue
        radius, radius_weights = _chi2_log_grid(k, -75, points[0])
        weights = np.outer(radius_weights, variance_weights) * probability
        s2 = np.outer(radius, variance) / n ** 2 + eps
        tail = eps ** 2 * (variance[None, :] + k - 1) / (n ** 2 * s2 ** 3)
        square = (k - 1) * (n - 1) / (n ** 2 * s2) + tail
        gordon_in = _gordon(k, n - 1, n)
        parts = {"square": square, "first": np.sqrt(square), "defect": eps / s2,
                 "operator": 2 * _gordon(n, k - 1, n) * gordon_in / s2 + 4 * n * gordon_in * tail}
        for key, value in parts.items():
            result[key] += float((weights * value).sum())
        if k == 1:
            result["window"], result["operator_window"] = result["square"], result["operator"]
        if k == 2:
            result["two"] = result["square"] - result["window"]
    return result


def truncated_moments(moments: dict[str, float], width: int, eps: float) -> tuple[dict[str, float], float]:
    """Moments conditional on the block avoiding the k = 1 window {one active unit, its pre-activation < eps^(1/4)},
    and the window's probability. Off it E[|g|^2; k = 1] <= n 2^-n eps^(1/2) n^4 E V^-2 (s^2 >= RV/n^2), n > 4."""
    n = width
    probability = math.sqrt(2 / math.pi) * eps ** 0.25 * n / 2 ** n
    tail = n / 2 ** n * math.sqrt(eps) * n ** 4 / ((n - 2) * (n - 4))
    operator_tail = 4 * n * _gordon(1, n - 1, n) * tail
    kept = {**moments, "square": moments["square"] - moments["window"] + tail, "window": tail,
            "operator": moments["operator"] - moments["operator_window"] + operator_tail,
            "operator_window": operator_tail}
    return {key: value / (1 - probability) for key, value in kept.items()}, probability


def widened(moments: dict[str, float], factor: float) -> dict[str, float]:
    """Moments at a branch eps' in [eps, factor eps]: 1/s^2 falls in eps and eps'^2/s'^6 <= (eps'/eps)^2 eps^2/s^6."""
    return {**moments, **{key: moments[key] * factor ** 2 for key in ("square", "operator")},
            **{key: moments[key] * factor for key in ("first", "defect")}}


def frame_function_bounds(cp: float) -> tuple[float, ...]:
    """Bounds, over |rho| <= beta <= 1, q <= 1 and c' <= cp, on f0 = N'^-1/2 (N' = 1 + 2c' rho + c'^2 beta^2 >=
    (1 - c')^2), its first two c'-derivatives, |C'|, |C''| for C = cos θ = (1 + c' rho) f0, and |S'| for
    S = sin θ = c' q f0."""
    f0 = 1 / (1 - cp)
    f1 = (1 + cp) / (1 - cp) ** 3
    f2 = 1 / (1 - cp) ** 3 + 3 * (1 + cp) ** 2 / (1 - cp) ** 5
    return f0, f1, f2, f0 + (1 + cp) * f1, 2 * f1 + (1 + cp) * f2, f0 + cp * f1


def per_block_bounds(width: int, cp: float, moments: dict[str, float], eta: float = 0.0) -> dict[str, float]:
    """For c' <= cp (items 3.3-3.4, n >= 4): mu_2 <= 1 + c'^2 (M2 + c' M3 + c'^2 M4) and
    lambda >= 1 - c'^2 (Lambda2 + c'^2 Lambda4), from the exact even parts in c' (the W_b flip) and the left-Haar
    averages over W_b -> Q W_b; |d lambda/d c'| <= c' slope, and |lambda(c', eps') - lambda(c', eps)| <=
    eta c'^2 scale for a branch eps' in [eps, eps (1-eta)^-2]."""
    if width < 4:
        raise ValueError("the per-block bounds need width >= 4")
    n, g1, g2, beta2 = width, moments["first"], moments["square"], 1 - moments["defect"]
    f0, f1, f2, c1, c2, s1 = frame_function_bounds(cp)
    kink = f2 + 2 * f1 * c1 + f0 * c2
    cosine = c1 * f0 + cp ** 2 * f0 ** 2 * f1
    sine = s1 * f0 + cp * f0 * f1
    # a, <d, g>, <h, g>/sqrt(n) move by at most shift eta |g| when the branch eps grows by (1 - eta)^-2.
    shift = 1 + ((1 - eta) ** -2 - 1) / (eta * (1 - eta)) if eta > 0 else 3.0      # 3 is its eta -> 0 limit
    square = cp ** 2 * (2 + cp ** 2) / (1 - cp ** 2) ** 2       # >= |1 - D|/D, D = N'(c') N'(-c')
    return {
        "M2": g2 * (1 - 1 / n) - beta2 * (1 - 3 / n),
        "M3": (g2 + beta2) * (4 + 6 * cp + 4 * cp ** 2 + cp ** 3) / (n * (1 + cp) ** 4),   # (1 - (1+c')^-4)/c'
        "M4": 1 + cp ** 2 + square * (3 * (g2 + 1) + 4 * (2 + cp ** 2) * (1 + g1)),
        "Lambda2": 0.5 - 1 / n,
        "Lambda4": 15 / (4 * n) + (8 + 2 * cp ** 2) / (n * (n - 1) * (1 - cp ** 2) ** 2),
        "slope": kink + g1 * (f0 + f1 + cp * f0 ** 3 + cosine + f0 ** 2 + sine),
        "scale": kink + g1 * (shift * f0 + f1 + shift * cp * f0 ** 3 + cosine + shift * f0 ** 2 + sine),
    }


def _growth_shrink(width: int, cp: float, moments: dict[str, float]) -> tuple[float, float]:
    """(c'^2 (M2 + c' M3 + c'^2 M4), c'^2 (Lambda2 + c'^2 Lambda4)): mu_2 <= 1 + growth and lambda >= 1 - shrink."""
    bounds = per_block_bounds(width, cp, moments)
    return (cp ** 2 * (bounds["M2"] + cp * bounds["M3"] + cp ** 2 * bounds["M4"]),
            cp ** 2 * (bounds["Lambda2"] + cp ** 2 * bounds["Lambda4"]))


def operator_variance(width: int, cp: float, moments: dict[str, float]) -> float:
    """Bound on E||Ã - lambda I||^2 at c' <= cp (item 3.7): ||Ã - I|| <= c'(a0 + X/(1-c')), X = ||Db P_h||,
    and |1 - lambda| <= max(shrink, growth/2) (lambda >= 1 - shrink; lambda <= sqrt(mu_2) <= 1 + growth/2)."""
    growth, shrink = _growth_shrink(width, cp, moments)
    a0 = math.pi / 2 / (1 - cp) ** 2 + 1 / (1 - cp)
    return cp ** 2 * (4 * a0 ** 2 + 4 * moments["operator"] / (1 - cp) ** 2) + 2 * max(shrink, growth / 2) ** 2


def width_factor(width: int, variance: float) -> float:
    """min(n - 1, min_(p >= 2) e^((p-1) v) (n-1)^(2/p)): the factor on m_0^2 prod m_j^2 in E||Y_L...Y_1||^2 from
    Frobenius or from the product bound (Huang et al. 2003.05437, Theorems 5.1 and 7.4 with q = 2) at relative
    variance v."""
    log_d = math.log(width - 1)
    power = max(2.0, math.sqrt(2 * log_d / variance))
    return math.exp(min(log_d, (power - 1) * variance + 2 * log_d / power))


def init_suffix_bound(width: int, depth: int, moments: dict[str, float]) -> float:
    """Bound on E sup_(l<m) ||T_(m<-l)||^2 at stream eps = 0: the smaller of Doob's
    16 width_factor mu_2^L max(1, lambda^-2L) (relative variance L operator_variance/mu_2) and the interval sum
    (n-1) sum_(l<m) mu_2^(m-l)."""
    c = depth ** -0.5
    cp = c / (1 - c)
    growth, shrink = _growth_shrink(width, cp, moments)
    exponent = depth * max(0.0, growth)
    factor = width_factor(width, depth * operator_variance(width, cp, moments) / (1 + max(0.0, growth)))
    logs = [math.log((width - 1) * depth * (depth + 1) / 2) + exponent]
    if shrink < 1:
        logs.append(math.log(16 * factor) + exponent + 2 * depth * shrink / (1 - shrink))
    return math.exp(min(logs)) if min(logs) < 700 else math.inf


def operator_constant(width: int, depth: int, moments: dict[str, float]) -> float:
    """kappa of P_op, E||Ã - lambda I||^2 <= kappa c^2 lambda^2, with lambda >= 1 - shrink."""
    c = depth ** -0.5
    cp = c / (1 - c)
    lam = 1 - _growth_shrink(width, cp, moments)[1]
    return operator_variance(width, cp, moments) / (c * lam) ** 2 if lam > 0 else math.inf


def stream_eps_bounds(width: int, depth: int, eps: float, moments: dict[str, float]) -> dict[str, float]:
    """The per-block bounds (P) of the stream eps > 0 theorem and its conditions, for start radius r_0 in [1/2, 1]
    and later radii in [1 - eta, 1] (eta = 64 eps, l = 40 eps): ``mu`` = sup_r mu_2(r), ``mu0`` = sup_(r_0) mu_2,
    ``lambda`` and ``lambda0`` lower bounds on lambda(1) and lambda(r_0), ``drift`` = sup_r |lambda(r) - lambda(1)|,
    ``N2`` = E sup_r ||Psi||^2, ``D2`` = E sup_r ||d_r Psi||^2, ``width`` = width_factor at the chain's relative
    variance, ``B0`` = sqrt(width) max(1, (sqrt(mu)/lambda)^L) max(1, sqrt(mu0)/lambda0)/lambda, ``merge`` =
    l sqrt(N2), ``budget`` = L drift B0 (<= 1/4 gives Lambda >= (3/4) lambda^a), ``tail``, the bound
    4 eta^2 (1 + 2 B0)^2 L D2 / (1 - merge)^2 on P(G^c), and ``C2`` = 256 C_Lambda^2 width mu0 mu^(L-1) with
    C_Lambda = (16/9) max(1, 1/lambda0) max(1, lambda^-(L-1)), the bound on E[sup ||T||^2; G]."""
    n, eta, ell = width, 64 * eps, 40 * eps
    c = depth ** -0.5
    cp = c / (1 - c)
    step = c / ((1 - c) * (1 - eta) + c)
    gp = step / (1 - step)
    wide, start = widened(moments, (1 - eta) ** -2), widened(moments, 4.0)     # r_0 >= 1/2: step <= 2c/(1+c)
    bounds = per_block_bounds(n, gp, wide, eta)
    mu = 1 + max(0.0, _growth_shrink(n, gp, wide)[0])
    mu0 = 1 + max(0.0, _growth_shrink(n, 2 * cp, start)[0])
    lam = 1 - _growth_shrink(n, cp, moments)[1]
    lam0 = 1 - _growth_shrink(n, 2 * cp, start)[1]
    drift = (gp - cp) * gp * bounds["slope"] + eta * gp ** 2 * bounds["scale"]
    norm = 1 - 2 * step
    operator = wide["operator"]
    n2 = 2 * (1 + step ** 2 * operator) / norm ** 2
    flat = c / (1 - eta) ** 2 / norm
    tilt = 2 / (1 - eta) * step / norm
    alpha0 = flat * (1 + 6 / norm) + tilt * 1.5 / norm
    alpha1 = flat * (1 + 6 * step / norm) + tilt * 1.5 * (1 + step / norm)
    d2 = 2 * alpha0 ** 2 + 2 * alpha1 ** 2 * operator
    factor = width_factor(n, operator_variance(n, 2 * cp, start) / mu0
                          + (depth - 1) * operator_variance(n, gp, wide) / mu)
    if min(lam, lam0) <= 0:
        b0 = c2 = math.inf
    else:
        log_b0 = (0.5 * math.log(factor) + max(0.0, depth * (0.5 * math.log(mu) - math.log(lam)))
                  + math.log(max(1 / lam, math.sqrt(mu0) / (lam * lam0))))
        log_c2 = (math.log(256 * (16 / 9) ** 2 * factor * mu0) + 2 * max(0.0, -math.log(lam0))
                  + (depth - 1) * (math.log(mu) + 2 * max(0.0, -math.log(lam))))
        b0, c2 = (math.exp(value) if value < 700 else math.inf for value in (log_b0, log_c2))
    merge = ell * math.sqrt(n2)
    return {"mu": mu, "mu0": mu0, "lambda": lam, "lambda0": lam0, "drift": drift, "N2": n2, "D2": d2,
            "width": factor, "B0": b0, "merge": merge, "budget": depth * drift * b0, "C2": c2,
            "tail": 4 * eta ** 2 * (1 + 2 * b0) ** 2 * depth * d2 / (1 - merge) ** 2 if merge < 1 else math.inf}


DENSE_SUFFIX = 100000      # init_suffix_bound is evaluated at every L up to here; Doob's form bounds the rest
DENSE_STREAM = 2000        # stream conditions are evaluated at every L up to here; stream_eps_tail bounds the rest


def suffix_scan(width: int, moments: dict[str, float]) -> dict[str, float]:
    """K_inf = 16 width_factor e^(M2 + 2 Lambda2) at c' -> 0 (L operator_variance -> 4 (pi/2 + 1)^2 + 4 H_2),
    L0 = first L >= 16 with init_suffix_bound <= 2 K_inf, and the sup of init_suffix_bound over L >= 16. Every
    L <= DENSE_SUFFIX is evaluated; beyond it the Doob form with n - 1 for width_factor is non-increasing in L
    (L c'^2 = (1-c)^-2 and every per-block bound fall as c falls), so its value at DENSE_SUFFIX bounds the rest."""
    bounds = per_block_bounds(width, 0.0, moments)
    variance = 4 * (math.pi / 2 + 1) ** 2 + 4 * moments["operator"]
    limit = 16 * width_factor(width, variance) * math.exp(bounds["M2"] + 2 * bounds["Lambda2"])
    values = [(depth, init_suffix_bound(width, depth, moments)) for depth in range(16, DENSE_SUFFIX + 1)]
    c = DENSE_SUFFIX ** -0.5
    growth, shrink = _growth_shrink(width, c / (1 - c), moments)
    beyond = 16 * (width - 1) * math.exp(DENSE_SUFFIX * (max(0.0, growth) + 2 * shrink / (1 - shrink)))
    return {"K_inf": limit, "L0": next(depth for depth, value in values if value <= 2 * limit),
            "sup": max(beyond, *(value for _, value in values))}


def stream_eps_tail(width: int, start: int, eps: float, moments: dict[str, float]) -> dict[str, float]:
    """Bounds on ``stream_eps_bounds``' lambda, lambda0 (lower), merge, budget, tail and C2 (upper) valid for every
    L >= ``start``, with n - 1 for its width factor. Each per-block bound grows with c' and c falls with L; with
    step <= c/(1-eta), gamma' <= c/(1-eta-c), L (gamma' - c') gamma' <= eta/((1-eta-c)^2 (1-c)),
    L gamma'^2 <= (1-eta-c)^-2 and L c'^2 = (1-c)^-2, every L-weighted factor is non-increasing in L, so its value
    at ``start`` bounds the rest."""
    n, eta, ell = width, 64 * eps, 40 * eps
    c = start ** -0.5
    cp = c / (1 - c)
    step = c / (1 - eta)
    gp = c / (1 - eta - c)
    wide = widened(moments, (1 - eta) ** -2)
    bounds = per_block_bounds(n, gp, wide, eta)
    growth = max(0.0, _growth_shrink(n, gp, wide)[0]) / gp ** 2 / (1 - eta - c) ** 2         # >= L growth
    shrink = _growth_shrink(n, cp, moments)[1]
    lam = 1 - shrink
    lam0_growth, lam0_shrink = _growth_shrink(n, 2 * cp, widened(moments, 4.0))
    lam0, mu0 = 1 - lam0_shrink, 1 + max(0.0, lam0_growth)
    drift = (eta / ((1 - eta - c) ** 2 * (1 - c)) * bounds["slope"]
             + eta / (1 - eta - c) ** 2 * bounds["scale"])                                     # >= L drift
    norm = 1 - 2 * step
    operator = wide["operator"]
    n2 = 2 * (1 + step ** 2 * operator) / norm ** 2
    flat = 1 / (1 - eta) ** 2 / norm
    tilt = 2 / (1 - eta) ** 2 / norm
    alpha0 = flat * (1 + 6 / norm) + tilt * 1.5 / norm                                         # >= sqrt(L) alpha0
    alpha1 = flat * (1 + 6 * step / norm) + tilt * 1.5 * (1 + step / norm)
    d2 = 2 * alpha0 ** 2 + 2 * alpha1 ** 2 * operator                                         # >= L D2
    if min(lam, lam0) <= 0:
        return {"lambda": lam, "lambda0": lam0, "merge": math.inf, "budget": math.inf, "tail": math.inf,
                "C2": math.inf}
    contraction = shrink / (cp ** 2 * (1 - c) ** 2 * (1 - shrink))                           # >= L log(1/lambda)
    log_b0 = 0.5 * math.log(n - 1) + growth / 2 + contraction + math.log(max(1.0, math.sqrt(mu0) / lam0) / lam)
    log_c2 = (math.log(256 * (16 / 9) ** 2 * (n - 1) * mu0) + 2 * max(0.0, -math.log(lam0)) + growth
              + 2 * contraction)
    b0, c2 = (math.exp(value) if value < 700 else math.inf for value in (log_b0, log_c2))
    merge = ell * math.sqrt(n2)
    return {"lambda": lam, "lambda0": lam0, "merge": merge, "budget": drift * b0, "C2": c2,
            "tail": 4 * eta ** 2 * (1 + 2 * b0) ** 2 * d2 / (1 - merge) ** 2 if merge < 1 else math.inf}


def _holds(bounds: dict[str, float]) -> bool:
    return bounds["lambda"] > 0 and bounds["lambda0"] > 0 and bounds["merge"] <= 0.5 and bounds["budget"] <= 0.25


def _holds_from(width: int, floor: int, eps: float, moments: dict[str, float]) -> bool:
    """Every condition at every L >= ``floor``: exactly up to DENSE_STREAM, by ``stream_eps_tail`` beyond."""
    return (all(_holds(stream_eps_bounds(width, depth, eps, moments)) for depth in range(floor, DENSE_STREAM + 1))
            and _holds(stream_eps_tail(width, max(floor, DENSE_STREAM + 1), eps, moments)))


def stream_eps_scan(width: int, moments: dict[str, float], eps: float = SHIPPED_EPS,
                    floors: tuple[int, ...] = (256,)) -> dict[str, float]:
    """L_* = first L from which every condition holds at ``eps`` for all larger L, the sup P(G^c) and C2 bounds
    over L >= L_* and over each floor, and eps_0 over L >= L_* and each floor: the largest eps <= 1e-3 with every
    condition holding on that range (bisection in log eps; the conditions are monotone in eps)."""
    if not _holds(stream_eps_tail(width, DENSE_STREAM + 1, eps, moments)):
        return {"L_star": math.inf}
    holds = [_holds(stream_eps_bounds(width, depth, eps, moments)) for depth in range(16, DENSE_STREAM + 1)]
    failing = [depth for depth, ok in zip(range(16, DENSE_STREAM + 1), holds, strict=True) if not ok]
    start = failing[-1] + 1 if failing else 16
    result = {"L_star": start}
    for floor in (start, *floors):
        floor = max(floor, start)
        low, high = math.log(eps), math.log(1e-3)
        if _holds_from(width, floor, 1e-3, moments):
            low = high
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if _holds_from(width, floor, math.exp(middle), moments) else (low, middle)
        name = "star" if floor == start else floor
        result[f"eps0_{name}"] = math.exp(low)
        beyond = stream_eps_tail(width, DENSE_STREAM + 1, eps, moments)
        dense = [stream_eps_bounds(width, depth, eps, moments) for depth in range(floor, DENSE_STREAM + 1)]
        for key in ("tail", "C2"):
            result[f"{key}_{name}"] = max(beyond[key], *(bounds[key] for bounds in dense))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--eps", type=float, default=SHIPPED_EPS)
    parser.add_argument("--operator-depths", type=int, nargs="+", default=[64, 256, 10 ** 9])
    args = parser.parse_args()
    print("width variant square window first operator M2 Lambda2 M3(1/3) M4(1/3) Lambda4(1/3) K_inf L0 sup L_star "
          "eps0_star eps0_256 tail_star tail_256 C2_star C2_256 kappa(" + ",".join(map(str, args.operator_depths))
          + ") window_probability")
    for width in args.widths:
        moments = branch_derivative_moments(width, args.eps)
        truncated, probability = truncated_moments(moments, width, args.eps)
        for variant, values in (("full", moments), ("truncated", truncated)):
            bounds = per_block_bounds(width, 1 / 3, values)      # c' = 1/3 is L = 16, the largest c'
            suffix = suffix_scan(width, values)
            stream = stream_eps_scan(width, values, args.eps)
            fields = [values["square"], values["window"], values["first"], values["operator"]]
            fields += [bounds[key] for key in ("M2", "Lambda2", "M3", "M4", "Lambda4")]
            fields += [suffix["K_inf"], suffix["L0"], suffix["sup"], stream["L_star"]]
            fields += [stream.get(key, math.nan)
                       for key in ("eps0_star", "eps0_256", "tail_star", "tail_256", "C2_star", "C2_256")]
            fields += [operator_constant(width, depth, values) for depth in args.operator_depths]
            print(width, variant, " ".join(f"{value:.4g}" for value in fields),
                  f"{probability:.3g}" if variant == "truncated" else "-", flush=True)


if __name__ == "__main__":
    main()
