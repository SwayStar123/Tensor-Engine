"""Explicit constants of the normalised-stream init transport bound (docs/research/normalized_stream.md, "Per-block
moments" (item 3) and "Stream ε > 0" (P)): branch moments as numerical upper bounds (float64 Riemann sums, no interval
arithmetic) over their reduction to chi^2 laws, then the closed-form per-block bounds. Nothing here is fitted or
measured; ``python -m experiments.normalized_stream_constants`` prints the doc's values."""
from __future__ import annotations

import argparse
import functools
import math

import numpy as np
from scipy import stats

SHIPPED_EPS = 1e-12
SKIPPED = 1e-18         # k >= 3 terms below this probability are bounded, not integrated
SPHERE_CELLS = 1000


@functools.cache
def _chi2_cells(k: int, low: float, points: int, quantiles: int) -> tuple[np.ndarray, ...]:
    """A partition of [0, inf) for X ~ chi^2_k: cell edges (log-spaced from e^low plus ``quantiles`` equal-mass
    points), their masses P(cell) (scipy, float64) and partial means E[X; cell] = k P_(k+2)(cell). Read-only: shared by
    every width and by the lower and upper sums."""
    log_spaced = np.exp(np.linspace(low, math.log(k + 60 * math.sqrt(k) + 100), points))
    inner = np.unique(np.concatenate([log_spaced, stats.chi2.ppf(np.arange(1, quantiles) / quantiles, k)]))
    left, right = np.concatenate([[0.0], inner]), np.concatenate([inner, [np.inf]])

    def masses(dof):                # cdf differences below the median, sf differences above (no cancellation)
        below = np.diff(np.concatenate([[0.0], stats.chi2.cdf(inner, dof), [1.0]]))
        above = -np.diff(np.concatenate([[1.0], stats.chi2.sf(inner, dof), [0.0]]))
        return np.maximum(np.where(left < stats.chi2.median(dof), below, above), 0.0)

    cells = left, right, masses(k), k * masses(k + 2)
    for cell in cells:
        cell.setflags(write=False)
    return cells


def _gordon(rows: int, columns: int, width: int) -> float:
    """E||G||^2 <= ((sqrt rows + sqrt columns)^2 + 1)/n for a Gaussian rows x columns block with N(0, 1/n) entries
    (Gordon's mean plus the Gaussian Poincare variance 1/n)."""
    return ((math.sqrt(rows) + math.sqrt(columns)) ** 2 + 1) / width if rows and columns else 0.0


def _product_operator(width: int, k: int) -> float:
    """E||G1 G2||^2 for independent G1 (n x (k-1)) and G2 ((k-1) x (n-1)), N(0, 1/n) entries. Given G2,
    Sudakov-Fernique gives E||G1 G2|| <= ||G2|| + ||G2||_F/sqrt(n) (Chevet with a sphere factor) and Poincare adds
    ||G2||^2/n; then Cauchy-Schwarz over G2 with Gordon's E||G2||^2 and E||G2||_F^2 = (k-1)(n-1)/n."""
    n = width
    inner = _gordon(k - 1, n - 1, n)
    return (math.sqrt(inner) + math.sqrt((k - 1) * (n - 1)) / n) ** 2 + inner / n


def _skipped_bound(width: int, k: int) -> dict[str, float]:
    """Bounds on the conditional moments given k >= 3 active units, any eps: E[1/s^2 | k] <= n^2/((k-2)(n-2)), and
    since eps <= s^2 the eps^2-parts are <= (V+k-1)/(RV) (``square_tail``) and (n-1)/R (``operator_tail``)."""
    n = width
    inverse = n ** 2 / ((k - 2) * (n - 2))
    tail = (1 + (k - 1) / (n - 2)) / (k - 2)
    square = (k - 1) * (n - 1) / n ** 2 * inverse + tail
    return {"square": square, "square_tail": tail, "first": math.sqrt(square), "defect": 1.0,
            "operator_main": _product_operator(n, k) * inverse, "operator_tail": (n - 1) / (k - 2)}


def branch_derivative_moments(width: int, eps: float, points: tuple[int, int, int, int] = (2000, 1000, 100, 600),
                               lower: bool = False) -> dict[str, float]:
    """Moments of the branch at init, bounded by Riemann sums over the reduction to k ~ Bin(n, 1/2) active
    units, R = |relu(W_a h)|^2 ~ chi^2_k and V ~ chi^2_n, with s^2 = RV/n^2 + eps and g = Db e:
    E[|g|^2 | k, R, V] = (k-1)(n-1)/(n^2 s^2) + eps^2 (V+k-1)/(n^2 s^6).

    ``square`` is E|g|^2 (``square_tail`` its eps^2 part, ``window`` and ``two`` its k = 1 and k = 2 parts), ``first``
    bounds E|g| (conditional Jensen) and ``defect`` is E(1 - |b|^2/n). ``operator`` = H_2 bounds E||Db P_h||^2: with
    x = relu(W_a h), Db P_h = s^-1 M W_b D W_a P_h, ||M|| <= 1, splits into the product of the independent Gaussian
    blocks W_b P_x and P_x W_a P_h (``operator_main``, ``_product_operator``/s^2) and the rank-one part along
    u = W_b x (``operator_tail``, E[. | k, R, V] = eps^2 (n-1) V/(n^2 s^6)), joined by Minkowski;
    ``operator_window`` is the k = 1 part of ``operator_tail``. Terms with k >= 3 and probability below ``SKIPPED``
    enter through ``_skipped_bound``.

    Every integrand is a decreasing function of (R, V) times 1 or V, so its value at each cell's left edges times
    the cell's mass (or partial mean) bounds it on the cell; the cells cover [0, inf)^2 (the first ones at 0,
    where s^2 = eps), so the sums are numerical upper bounds (float64) with no truncation. ``lower`` evaluates at
    the right edges instead: lower bounds on every key but ``first``, to show the gap. ``points`` = (log-spaced
    and equal-mass edges for R, the same for V)."""
    n = width
    v_left, v_right, v_mass, v_mean = _chi2_cells(n, math.log(n) - 20, points[2], points[3])
    v_edge = v_right if lower else v_left
    result = dict.fromkeys(("square", "square_tail", "first", "operator_main", "operator_tail", "window",
                            "operator_window", "two"), 0.0)
    result["defect"] = 2.0 ** -n
    for k in range(1, n + 1):
        probability = math.comb(n, k) / 2 ** n
        if k >= 3 and probability < SKIPPED:
            for key, value in _skipped_bound(n, k).items():
                result[key] += probability * value
            continue
        r_left, r_right, r_mass, _ = _chi2_cells(k, math.log(eps) - 10, points[0], points[1])
        s2 = np.outer(r_right if lower else r_left, v_edge) / n ** 2 + eps
        cube = eps ** 2 / (n ** 2 * s2 ** 3)
        flat = (k - 1) * (n - 1) / (n ** 2 * s2) + (k - 1) * cube        # the parts free of V, and those times V
        terms = {"square": (flat, cube), "square_tail": ((k - 1) * cube, cube), "defect": (eps / s2, 0.0),
                 "operator_main": (_product_operator(n, k) / s2, 0.0), "operator_tail": (0.0, (n - 1) * cube)}
        for key, (free, linear) in terms.items():
            result[key] += probability * float((r_mass @ (free * v_mass + linear * v_mean[None, :])).sum())
        # sqrt(a + bV) <= sqrt(a) + sqrt(b) sqrt(V), and E[sqrt(V); cell] <= sqrt(P(cell) E[V; cell]).
        root = np.sqrt(flat) * v_mass + np.sqrt(cube) * np.sqrt(v_mass * v_mean)[None, :]
        result["first"] += probability * float((r_mass @ root).sum())
        if k == 1:
            result["window"], result["operator_window"] = result["square"], result["operator_tail"]
        if k == 2:
            result["two"] = result["square"] - result["window"]
    return widened(result, 1.0)


def truncated_moments(moments: dict[str, float], width: int, eps: float) -> tuple[dict[str, float], float]:
    """Moments conditional on the block avoiding the k = 1 window {one active unit, its pre-activation < eps^(1/4)},
    and the window's probability. Off it E[|g|^2; k = 1] <= n 2^-n eps^(1/2) n^4 E V^-2 (s^2 >= RV/n^2), n > 4, and
    the operator's k = 1 part is (n-1) times that (it is all rank-one: ``operator_window`` = (n-1) ``window``)."""
    n = width
    probability = math.sqrt(2 / math.pi) * eps ** 0.25 * n / 2 ** n
    tail = n / 2 ** n * math.sqrt(eps) * n ** 4 / ((n - 2) * (n - 4))
    swap = {"square": tail - moments["window"], "square_tail": tail - moments["window"],
            "operator_tail": (n - 1) * tail - moments["operator_window"]}
    kept = {**moments, **{key: moments[key] + value for key, value in swap.items()}, "window": tail,
            "operator_window": (n - 1) * tail}
    return widened({key: value / (1 - probability) for key, value in kept.items()}, 1.0), probability


def widened(moments: dict[str, float], factor: float) -> dict[str, float]:
    """Moments at a branch eps' in [eps, factor eps]: 1/s^2 falls in eps and eps'^2/s'^6 <= factor^2 eps^2/s^6, so
    only the eps^2 parts grow (by factor^2); sqrt(a + f^2 b) <= sqrt(a + b) + (f-1) sqrt(b) for ``first``, and
    ``operator`` = (sqrt(main) + sqrt(tail))^2 (Minkowski)."""
    tails = {key: moments[key] * factor ** 2 for key in ("square_tail", "operator_tail", "window", "operator_window")}
    result = {**moments, **tails, "square": moments["square"] + tails["square_tail"] - moments["square_tail"],
              "first": moments["first"] + (factor - 1) * math.sqrt(moments["square_tail"]),
              "defect": moments["defect"] * factor}
    result["operator"] = (math.sqrt(result["operator_main"]) + math.sqrt(result["operator_tail"])) ** 2
    return result


def frame_function_bounds(cp: float, rho):
    """Bounds, over |rho| <= ``rho`` (any array), beta <= 1, q <= 1 and c' <= cp, on f = N'^-1/2
    (N' = 1 + 2c' rho + c'^2 beta^2 >= (1 - c' |rho|)^2), |f - 1|/c', |f'|, |f''|, |C'|, |C''| for
    C = cos θ = (1 + c' rho) f, and |S'| for S = sin θ = c' q f. |f - 1| <= c' max(|rho| f0, |rho| + c'/2) from
    f <= f0 and f >= 1 - (N' - 1)/2."""
    f0 = 1 / (1 - cp * rho)
    f1 = (rho + cp) * f0 ** 3
    f2 = f0 ** 3 + 3 * (rho + cp) ** 2 * f0 ** 5
    c1 = rho * f0 + (1 + cp * rho) * f1
    return f0, np.maximum(rho * f0, rho + cp / 2), f1, f2, c1, 2 * rho * f1 + (1 + cp * rho) * f2, f0 + cp * f1


def per_block_bounds(width: int, cp: float, moments: dict[str, float]) -> dict[str, float]:
    """For c' <= cp (items 3.3-3.4, n >= 4): mu_2 <= 1 + c'^2 (M2 + c' M3 + c'^2 M4) and
    lambda >= 1 - c'^2 (Lambda2 + c'^2 Lambda4), from the exact even parts in c' (the W_b flip) and the left-Haar
    averages over W_b -> Q W_b."""
    if width < 4:
        raise ValueError("the per-block bounds need width >= 4")
    n, g1, g2, beta2 = width, moments["first"], moments["square"], 1 - moments["defect"]
    square = cp ** 2 * (2 + cp ** 2) / (1 - cp ** 2) ** 2       # >= |1 - D|/D, D = N'(c') N'(-c')
    return {
        "M2": g2 * (1 - 1 / n) - beta2 * (1 - 3 / n),
        "M3": (g2 + beta2) * (4 + 6 * cp + 4 * cp ** 2 + cp ** 3) / (n * (1 + cp) ** 4),   # (1 - (1+c')^-4)/c'
        "M4": 1 + cp ** 2 + square * (3 * (g2 + 1) + 4 * (2 + cp ** 2) * (1 + g1)),
        "Lambda2": 0.5 - 1 / n,
        "Lambda4": 15 / (4 * n) + (8 + 2 * cp ** 2) / (n * (n - 1) * (1 - cp ** 2) ** 2),
    }


def drift_terms(cp: float, rho):
    """Per-sample bounds at c' <= cp and |rho| <= ``rho``, with lambda - 1 = E(T_1 + ... + T_4) (item (P)):
    sup |T_1' + ... + T_4'| <= c' (kink + gradient |g|), and the coefficients of a, <d,g>, <h,g>/sqrt(n) in
    T_2 + T_3 + T_4 sum to at most c'^2 ``coefficient``."""
    f0, fm, f1, f2, c1, c2, s1 = frame_function_bounds(cp, rho)
    kink = f2 + 2 * f1 * c1 + f0 * c2                                       # |T_1''| <= |(fC)''|
    gradient = (fm + f1) + (cp * f0 ** 3 + c1 * f0 + cp ** 2 * f0 ** 2 * f1) + (f0 ** 2 + s1 * f0 + cp * f0 * f1)
    return kink, gradient, fm + cp * f0 ** 3 + f0 ** 2


def drift_bounds(width: int, cp: float, moments: dict[str, float], eta: float) -> dict[str, float]:
    """For c' <= cp: |d lambda/d c'| <= c' slope, and |lambda(c', eps') - lambda(c', eps)| <= eta c'^2 scale for a
    branch eps' in [eps, eps (1-eta)^-2] (item (P)): ``drift_terms`` averaged over |rho| <= |u| (the masses of
    `_sphere_cells`, independent of |g|, so E[gradient |g|] <= E[gradient] G1)."""
    right, mass = _sphere_cells(width)
    kink, gradient, coefficient = (float(mass @ term) for term in drift_terms(cp, right))
    # a, <d,g>, <h,g>/sqrt(n) of g'/kappa - g are <= ((1-eta)^-2 - 1)|g| when the branch eps grows by (1 - eta)^-2.
    shift = ((1 - eta) ** -2 - 1) / eta if eta > 0 else 2.0             # 2 is its eta -> 0 limit
    slope = kink + moments["first"] * gradient
    return {"slope": slope, "scale": slope + shift * moments["first"] * coefficient}


def _growth_shrink(width: int, cp: float, moments: dict[str, float]) -> tuple[float, float]:
    """(c'^2 (M2 + c' M3 + c'^2 M4), c'^2 (Lambda2 + c'^2 Lambda4)): mu_2 <= 1 + growth and lambda >= 1 - shrink."""
    bounds = per_block_bounds(width, cp, moments)
    return (cp ** 2 * (bounds["M2"] + cp * bounds["M3"] + cp ** 2 * bounds["M4"]),
            cp ** 2 * (bounds["Lambda2"] + cp ** 2 * bounds["Lambda4"]))


@functools.cache
def _sphere_cells(width: int) -> tuple[np.ndarray, np.ndarray]:
    """Right edges and masses (scipy, float64) of a partition of [0, 1] for |u| (u^2 ~ Beta(1/2, (n-1)/2)): uniform plus
    equal-mass edges."""
    law = stats.beta(0.5, (width - 1) / 2)
    edges = np.unique(np.concatenate([np.linspace(0, 1, SPHERE_CELLS + 1),
                                      np.sqrt(law.ppf(np.arange(1, SPHERE_CELLS) / SPHERE_CELLS))]))
    return edges[1:], np.maximum(np.diff(law.cdf(edges ** 2)), 0.0)


def sphere_mean(width: int, function) -> float:
    """Upper bound on E f(|u|) for f increasing on [0, 1] (taking arrays) and u a coordinate of a uniform unit vector
    in R^n: f at each cell's right edge times its mass (float64). Under W_b -> Q W_b, rho = <h, b>/n = beta u with u
    independent of every rotation-invariant scalar (beta, |g|, ||Db P_h||), so a bound increasing in |rho|
    averages over this law."""
    right, mass = _sphere_cells(width)
    return float(mass @ function(right))


def operator_variance(width: int, cp: float, moments: dict[str, float]) -> float:
    """Bound on E||Ã - lambda I||^2 at c' <= cp (item 3.7), by Minkowski over
    Ã - lambda I = P(R^T - I)P/sqrt(N') + (1/sqrt(N') - 1)P + (1 - lambda)P + c' R^T P Db P/sqrt(N'), with
    N' >= (1 - c'|rho|)^2 and |rho| <= |u| (``sphere_mean``): ||P(R^T - I)P|| = 1 - cos θ <= sin^2 θ <= c'^2/N',
    |N' - 1| <= c'(2|u| + c'), |1 - lambda| <= max(shrink, growth/2) (lambda >= 1 - shrink;
    lambda <= sqrt(mu_2) <= 1 + growth/2) and E||Db P_h||^2 <= H_2, independent of u."""
    growth, shrink = _growth_shrink(width, cp, moments)
    rotation = cp ** 2 * math.sqrt(sphere_mean(width, lambda r: (1 - cp * r) ** -6))
    radial = cp * math.sqrt(sphere_mean(width, lambda r: ((2 * r + cp) / ((1 - cp * r) * (2 - cp * r))) ** 2))
    branch = cp * math.sqrt(moments["operator"] * sphere_mean(width, lambda r: (1 - cp * r) ** -2))
    return (rotation + radial + max(shrink, growth / 2) + branch) ** 2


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
    return _capped_exp(min(logs))


def operator_constant(width: int, depth: int, moments: dict[str, float]) -> float:
    """kappa of P_op, E||Ã - lambda I||^2 <= kappa c^2 lambda^2, with lambda >= 1 - shrink."""
    c = depth ** -0.5
    cp = c / (1 - c)
    lam = 1 - _growth_shrink(width, cp, moments)[1]
    return operator_variance(width, cp, moments) / (c * lam) ** 2 if lam > 0 else math.inf


def _capped_exp(log: float) -> float:
    return math.exp(log) if log < 700 else math.inf


def _start_block(width: int, cp: float, eps: float, moments: dict[str, float]):
    """The first block at start radius r_0 >= 1 - sqrt(eps): its step ratio, widened moments, mu0 and lambda0."""
    gp0, start = cp / (1 - math.sqrt(eps)), widened(moments, (1 - math.sqrt(eps)) ** -2)
    growth0, shrink0 = _growth_shrink(width, gp0, start)
    return gp0, start, 1 + max(0.0, growth0), 1 - shrink0


def _psi_moments(step: float, flat: float, tilt: float, operator: float) -> tuple[float, float]:
    """(N2, D2) from ||Psi|| <= (1 + step X)/norm (Minkowski) and ||d_r Psi|| <= alpha0 + alpha1 X, X^2 <=
    ``operator`` in mean, norm = 1 - 2 step; ``flat`` and ``tilt`` are the radius derivative's two terms times norm."""
    norm = 1 - 2 * step
    flat, tilt = flat / norm, tilt / norm
    alpha0 = flat * (1 + 6 / norm) + tilt * 1.5 / norm
    alpha1 = flat * (1 + 6 * step / norm) + tilt * 1.5 * (1 + step / norm)
    return (1 + step * math.sqrt(operator)) ** 2 / norm ** 2, (alpha0 + alpha1 * math.sqrt(operator)) ** 2


def stream_eps_bounds(width: int, depth: int, eps: float, moments: dict[str, float]) -> dict[str, float]:
    """The per-block bounds (P) of the stream eps > 0 theorem and its conditions, for start radius r_0 in [1 -
    sqrt(eps), 1] (``embedding_probability``) and later radii in [1 - eta, 1] (eta = 64 eps, l = 40 eps): ``mu`` =
    sup_r mu_2(r), ``mu0`` = sup_(r_0) mu_2, ``lambda`` and ``lambda0`` lower bounds on lambda(1) and lambda(r_0),
    ``drift`` = sup_r |lambda(r) - lambda(1)|, ``N2`` = E sup_r ||Psi||^2, ``D2`` = E sup_r ||d_r Psi||^2, ``width``
    = width_factor at the chain's relative variance, ``B0`` = sqrt(width) max(1, (sqrt(mu)/lambda)^L) max(1,
    sqrt(mu0)/lambda0)/lambda, ``merge`` = l sqrt(N2), ``budget`` = L drift B0 (<= 1/4 gives Lambda >= (3/4)
    lambda^a), ``tail``, the bound 4 eta^2 (1 + 2 B0)^2 L D2 / (1 - merge)^2 on P(G^c), and ``C2`` = 256 C_Lambda^2
    width mu0 mu^(L-1) with C_Lambda = (16/9) max(1, 1/lambda0) max(1, lambda^-(L-1)), the bound on E[sup ||T||^2;
    G]."""
    n, eta, ell = width, 64 * eps, 40 * eps
    c = depth ** -0.5
    cp = c / (1 - c)
    step = c / ((1 - c) * (1 - eta) + c)
    gp = cp / (1 - eta)                                          # step/(1 - step) at r = 1 - eta
    wide = widened(moments, (1 - eta) ** -2)
    bounds = drift_bounds(n, gp, wide, eta)
    mu = 1 + max(0.0, _growth_shrink(n, gp, wide)[0])
    gp0, start, mu0, lam0 = _start_block(n, cp, eps, moments)
    lam = 1 - _growth_shrink(n, cp, moments)[1]
    drift = (gp - cp) * gp * bounds["slope"] + eta * gp ** 2 * bounds["scale"]
    n2, d2 = _psi_moments(step, c / (1 - eta) ** 2, 2 / (1 - eta) * step, wide["operator"])
    factor = width_factor(n, operator_variance(n, gp0, start) / mu0
                          + (depth - 1) * operator_variance(n, gp, wide) / mu)
    if min(lam, lam0) <= 0:
        b0 = c2 = math.inf
    else:
        log_b0 = (0.5 * math.log(factor) + max(0.0, depth * (0.5 * math.log(mu) - math.log(lam)))
                  + math.log(max(1 / lam, math.sqrt(mu0) / (lam * lam0))))
        log_c2 = (math.log(256 * (16 / 9) ** 2 * factor * mu0) + 2 * max(0.0, -math.log(lam0))
                  + (depth - 1) * (math.log(mu) + 2 * max(0.0, -math.log(lam))))
        b0, c2 = _capped_exp(log_b0), _capped_exp(log_c2)
    merge = ell * math.sqrt(n2)
    return {"mu": mu, "mu0": mu0, "lambda": lam, "lambda0": lam0, "drift": drift, "N2": n2, "D2": d2,
            "width": factor, "B0": b0, "merge": merge, "budget": depth * drift * b0, "C2": c2,
            "tail": 4 * eta ** 2 * (1 + 2 * b0) ** 2 * depth * d2 / (1 - merge) ** 2 if merge < 1 else math.inf}


def embedding_probability(width: int, eps: float, scale: float = 1.0) -> float:
    """P(r_0 < 1 - sqrt(eps)) for the renormalised one-sample Gaussian embedding, r_0^2 = m/(m + eps) with
    m = scale^2 chi^2_n/n: m < eps (1-eta_0)^2/(eta_0 (2-eta_0)), eta_0 = sqrt(eps); O(eps^(n/4))."""
    eta0 = math.sqrt(eps)
    return float(stats.chi2.cdf(width * eps * (1 - eta0) ** 2 / (eta0 * (2 - eta0)) / scale ** 2, width))


DENSE_SUFFIX = 100000      # init_suffix_bound is evaluated at every L up to here; Doob's form bounds the rest
DENSE_STREAM = 2000        # stream conditions are evaluated at every L up to here; stream_eps_tail bounds the rest


def suffix_scan(width: int, moments: dict[str, float]) -> dict[str, float]:
    """K_inf = 16 width_factor e^(M2 + 2 Lambda2) at c' -> 0 (L operator_variance -> (n^-1/2 + sqrt H_2)^2, E u^2 =
    1/n), L0 = first L >= 16 with init_suffix_bound <= 2 K_inf, and the sup of init_suffix_bound over L >= 16. Every
    L <= DENSE_SUFFIX is evaluated; beyond it the Doob form with n - 1 for width_factor is non-increasing in L (L
    c'^2 = (1-c)^-2 and every per-block bound fall as c falls), so its value at DENSE_SUFFIX bounds the rest."""
    bounds = per_block_bounds(width, 0.0, moments)
    variance = (width ** -0.5 + math.sqrt(moments["operator"])) ** 2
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
    bounds = drift_bounds(n, gp, wide, eta)
    growth = max(0.0, _growth_shrink(n, gp, wide)[0]) / gp ** 2 / (1 - eta - c) ** 2         # >= L growth
    shrink = _growth_shrink(n, cp, moments)[1]
    lam = 1 - shrink
    *_, mu0, lam0 = _start_block(n, cp, eps, moments)
    drift = (eta / ((1 - eta - c) ** 2 * (1 - c)) * bounds["slope"]
             + eta / (1 - eta - c) ** 2 * bounds["scale"])                                     # >= L drift
    n2, d2 = _psi_moments(step, 1 / (1 - eta) ** 2, 2 / (1 - eta) ** 2, wide["operator"])      # d2 >= L D2
    if min(lam, lam0) <= 0:
        return {"lambda": lam, "lambda0": lam0, "merge": math.inf, "budget": math.inf, "tail": math.inf,
                "C2": math.inf}
    contraction = shrink / (cp ** 2 * (1 - c) ** 2 * (1 - shrink))                           # >= L log(1/lambda)
    log_b0 = 0.5 * math.log(n - 1) + growth / 2 + contraction + math.log(max(1.0, math.sqrt(mu0) / lam0) / lam)
    log_c2 = (math.log(256 * (16 / 9) ** 2 * (n - 1) * mu0) + 2 * max(0.0, -math.log(lam0)) + growth
              + 2 * contraction)
    b0, c2 = _capped_exp(log_b0), _capped_exp(log_c2)
    merge = ell * math.sqrt(n2)
    return {"lambda": lam, "lambda0": lam0, "merge": merge, "budget": drift * b0, "C2": c2,
            "tail": 4 * eta ** 2 * (1 + 2 * b0) ** 2 * d2 / (1 - merge) ** 2 if merge < 1 else math.inf}


def _holds(bounds: dict[str, float]) -> bool:
    return bounds["lambda"] > 0 and bounds["lambda0"] > 0 and bounds["merge"] <= 0.5 and bounds["budget"] <= 0.25


def _holds_from(width: int, floor: int, eps: float, moments: dict[str, float]) -> bool:
    """Every condition at every L >= ``floor``: evaluated up to DENSE_STREAM, by ``stream_eps_tail`` beyond."""
    return (all(_holds(stream_eps_bounds(width, depth, eps, moments)) for depth in range(floor, DENSE_STREAM + 1))
            and _holds(stream_eps_tail(width, max(floor, DENSE_STREAM + 1), eps, moments)))


def stream_eps_scan(width: int, moments: dict[str, float], eps: float = SHIPPED_EPS,
                    floors: tuple[int, ...] = (256,)) -> dict[str, float]:
    """L_* = first L from which every condition holds at ``eps`` for all larger L, the sup P(G^c) and C2 bounds
    over L >= L_* and over each floor, and eps_0 over L >= L_* and each floor: the largest eps <= 1e-3 with every
    condition holding on that range (bisection in log eps; the conditions are monotone in eps)."""
    beyond = stream_eps_tail(width, DENSE_STREAM + 1, eps, moments)
    if not _holds(beyond):
        return {"L_star": math.inf}
    dense = {depth: stream_eps_bounds(width, depth, eps, moments) for depth in range(16, DENSE_STREAM + 1)}
    failing = [depth for depth, bounds in dense.items() if not _holds(bounds)]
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
        for key in ("tail", "C2"):
            result[f"{key}_{name}"] = max(beyond[key], *(dense[depth][key] for depth in range(floor, DENSE_STREAM + 1)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--eps", type=float, default=SHIPPED_EPS)
    parser.add_argument("--operator-depths", type=int, nargs="+", default=[16, 64, 256, 10 ** 9])
    args = parser.parse_args()
    print("width variant square window first operator M2 Lambda2 M3(1/3) M4(1/3) Lambda4(1/3) K_inf L0 sup L_star "
          "eps0_star eps0_256 tail_star tail_256 C2_star C2_256 kappa(L) variance/c'^2(L) for L = "
          + ",".join(map(str, args.operator_depths)) + "; window_probability embedding_probability")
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
            fields += [operator_variance(width, 1 / (depth ** 0.5 - 1), values) * (depth ** 0.5 - 1) ** 2
                       for depth in args.operator_depths]
            print(width, variant, " ".join(f"{value:.4g}" for value in fields),
                  f"{probability:.3g}" if variant == "truncated" else "-",
                  f"{embedding_probability(width, args.eps):.3g}", flush=True)


if __name__ == "__main__":
    main()
