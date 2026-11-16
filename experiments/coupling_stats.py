"""Statistics of per-seed vectors correlated across widths (coupled designs): contrast variances, seed counts and
simulated rejection rates. Gate 1a.1's low-side t is linear per seed given the seed-mean
weights, so exact at any covariance to second order in those weights (gate 2.1's per-seed t is approximate:
`verdicts.drift_interval`); gate 1a.1's lack-of-fit test holds its
level at any covariance itself (`coord.low_side`)."""

from functools import cache
import math

import numpy as np

from experiments import verdicts
from experiments.release import seeds
from experiments.release.seeds import smallest


def covariance(values):
    """(Σ, its correlation matrix): the across-seed covariance (ddof 1) of ``values`` (seeds × widths)."""
    sigma = np.cov(np.asarray(values, dtype=float), rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(sigma))
    return sigma, sigma / np.outer(sd, sd)


def variances(sigma, columns):
    """cᵀΣc for each contrast column c of ``columns`` (widths × contrasts); a design's variance-reduction factor is the
    independent design's over the coupled one's."""
    columns = np.asarray(columns, dtype=float)
    return np.einsum("ik,ij,jk->k", columns, np.asarray(sigma, dtype=float), columns)


def difference_contrasts(widths):
    """The successive differences e_{i+1} − e_i over ``widths`` widths, as columns (of log RMS: the per-step slopes)."""
    return np.diff(np.eye(widths), axis=0).T


def slope_contrast(ratios):
    """The OLS slope over log ``ratios`` as a column (of log RMS: gate 1a.1's measured slope)."""
    x = np.log(np.asarray(ratios, dtype=float))
    x = x - x.mean()
    return (x / (x @ x))[:, None]


def t_count(a, spread, level):
    """The smallest seed count ≥ 2 at which the low-side t reaches the planner's POWER (`seeds.power`), ``spread`` the
    per-seed sd of a under the design."""
    if not (a > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: a {a}, spread {spread}")
    return smallest(lambda n: seeds.power(a, spread, n, level) >= seeds.POWER, 2)


def estimate(power, target, reps, start, cap=math.inf):
    """A seed count from a simulated ``power`` (over ``reps`` draws): {"n": `seeds.smallest`'s crossing of ``target``,
    which assumes a monotone power, "band": [the crossings of target ∓ 2 se] (None where not reached by ``cap``),
    "monotone": whether the power misses ``target`` on n − 2..n − 1 and reaches it on n..n + 2 (within [start, cap]),
    "se": √(P(1 − P) / reps) at P = ``target``}; None where ``target`` is not reached by ``cap``."""
    se = math.sqrt(target * (1 - target) / reps)
    if not target + 2 * se < 1:
        raise ValueError(f"{reps} draws are too few to band a crossing of {target}")
    rate = cache(power)
    n = smallest(lambda k: rate(k) >= target, start, cap)
    if n is None:
        return None
    low, high = (smallest(lambda k: rate(k) >= t, start, cap) for t in (target - 2 * se, target + 2 * se))
    near = range(max(start, n - 2), int(min(cap, n + 2)) + 1)
    return {"n": n, "band": [low, high], "monotone": all((rate(k) >= target) == (k >= n) for k in near), "se": se}


def drift_count(tolerance, spread, level):
    """The smallest seed count ≥ 2 at which `verdicts.drift_tost` reaches verdicts.POWER at true slope 0, ``spread``
    the per-seed slope's sd (`verdicts.equivalence_power`)."""
    if not (tolerance > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: tolerance {tolerance}, spread {spread}")
    return smallest(lambda n: verdicts.equivalence_power(tolerance, spread, n, level) >= verdicts.POWER, 2)


def _rates(hits, reps):
    return {name: (h / reps, math.sqrt(h / reps * (1 - h / reps) / reps)) for name, h in hits.items()}


def drift_rates(sigma, axis, offsets, slope, tolerance, n, level, reps, rng):
    """{"per_seed": `verdicts.drift_tost`'s (rate of declaring the optimum fixed, Monte Carlo se)} over ``reps`` draws of
    ``n`` seeds' vertices ``slope`` x + ε, ε ~ N(0, ``sigma``): the level at slope ±``tolerance``."""
    axis = np.asarray(axis, dtype=float)
    hits = {"per_seed": 0}
    for _ in range(reps):
        vertices = slope * axis + rng.multivariate_normal(np.zeros(len(axis)), sigma, size=n)
        hits["per_seed"] += verdicts.drift_tost(axis, vertices, offsets, tolerance, level)["fixed"]
    return _rates(hits, reps)


def nested_prediction(variances, widths):
    """The exact-empirical-mean nested model's covariance from the independent design's per-width ``variances``:
    √(v_j v_l) √(n_min / n_max), i.e. s² / max(n_j, n_l) at v_j = s² / n_j (P28 eq. 12–13). A reference model to
    compare measured contrasts against, not a derivation for trained observables (P28 Thm 6: it can fail)."""
    v = np.asarray(variances, dtype=float)
    n = np.asarray(widths, dtype=float)
    return np.sqrt(np.outer(v, v) * np.minimum.outer(n, n) / np.maximum.outer(n, n))


def control_adjust(values, controls, pilot):
    """(Z, B): Z = Y − β_j·C_j per coordinate j on the seeds after the first ``pilot`` (P28 Thm 9), ``controls``
    (seeds × k × r) with mean exactly 0, β_j the least-squares fit of the pilot's centred Y_j on its uncentred controls
    (their mean is known). Given the pilot, the rows of Z are iid with Y's mean and covariance (22)."""
    y = np.asarray(values, dtype=float)
    c = np.asarray(controls, dtype=float)
    if not c.shape[2] < pilot < len(y):
        raise ValueError(f"a pilot of {pilot} seeds cannot fit {c.shape[2]} controls and leave evaluation seeds")
    centred = y[:pilot] - y[:pilot].mean(axis=0)
    b = np.stack([np.linalg.lstsq(c[:pilot, j], centred[:, j], rcond=None)[0] for j in range(y.shape[1])])
    return y[pilot:] - np.einsum("sjr,jr->sj", c[pilot:], b), b


def derivative_drift(D, K, z, tolerance, level=verdicts.LEVEL):
    """Gate 2.1's TOST on U_s = −Σ_j w_j D_sj / κ_j (P28 eq. 66), w the OLS slope weights over ``z`` (Σw = 0, Σwz = 1)
    and κ_j the seed-mean K_j plugged in: U is a fixed linear functional, so exact (`verdicts.interval`, n − 1 df), only
    given κ, and E U = τ only at κ̂ = κ. ``variance`` is v_τ; the seed count is `drift_count` at its square root, the
    exact-t form of N ≥ v_τ (z_{1−α} + z_{1−β/2})² / τ², adapted from (67) to TOST at a true slope 0."""
    D, K = np.asarray(D, dtype=float), np.asarray(K, dtype=float)
    kappa = K.mean(axis=0)
    if not (kappa > 0).all():
        raise ValueError(f"a seed-mean curvature is not positive: {kappa}")
    zc = np.asarray(z, dtype=float) - np.mean(z)
    u = -D @ (zc / (zc @ zc) / kappa)
    low, high = verdicts.interval(u, level)
    return {"slope": float(u.mean()), "variance": float(u.var(ddof=1)), "bounds": [low, high],
            "fixed": -tolerance < low and high < tolerance}
