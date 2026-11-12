"""Gate 1a.1's power rule: each model's seed count from its pilot run (`coord.py --pilot`), for `coord.py --count`. The
count records the pilot's device: one from a CPU pilot serves a CPU check only (coord refuses it for the gate)."""

import argparse
from fractions import Fraction
from functools import cache
import itertools
import json
import math
from pathlib import Path
import numpy as np
from mpmath import iv
from scipy import integrate, stats
from scipy.optimize import brentq
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine.validate import t_isf, t_ppf

from .coord import (DECAY, POWER, SLOPE_TOLERANCE, TOLERANCE, _family, _fraction, _interval,
                    beta_grid, certified_threshold, check_family, cone_generators, cross_section, exact_hotelling,
                    lack_of_fit_fails, n_row_tests, on_gpu, polar_support, recorded_polar, rows_pilot_seeds, slope_check, test_level,
                    two_cone_distance)

CAP = 1 << 24    # `seed_count`'s search cap (a guard against a search running away): a larger count is none
# `candidates`' shift of a functional past its certified support, relative to its terms' size: room for the gate's
# re-certification (`coord.recorded_polar`, to `coord.SUPPORT_TOLERANCE`); BUDGET: the support search's slack
POLAR_MARGIN = 1e-8
BUDGET = 1e-6
# PROTOCOL 1a.1: the count is an upper confidence bound at this level on the count the true effects need (`seed_count`)
CONFIDENCE = 0.95
HOTELLING_SLACK = Fraction(1, 10 ** 9)    # the shipped critical value's margin over `coord.exact_hotelling`'s enclosure
# `critical`: scipy's F quantile raised by this, past the shipped critical value (`check_critical`)
CRITICAL_SLACK = 1e-6
NCT_SCIPY = 1000.0    # |nc| up to which scipy's noncentral t matches `nct_cdf`'s quadrature to 1e-10 (df 1..1e5)


def nct_cdf(t, df, nc):
    """P(T ≤ t), T noncentral t_df(nc) = (Z + nc) / S, S² ~ χ²_df / df: scipy's within NCT_SCIPY, else (or where scipy
    gives no number) one quadrature over Z of the χ² tail S's side of (Z + nc) / t."""
    if abs(nc) <= NCT_SCIPY:
        found = float(stats.nct.cdf(t, df, nc))
        if math.isfinite(found):
            return found
    if t == 0:
        return float(stats.norm.cdf(-nc))
    if t > 0:    # Z + nc ≤ t S: always where Z + nc ≤ 0, else S ≥ (Z + nc) / t
        low = max(-nc, -40.0)
        tail = integrate.quad(lambda z: stats.norm.pdf(z) * stats.chi2.sf(df * ((z + nc) / t) ** 2, df), low, 40,
                              limit=500, epsabs=1e-15, epsrel=1e-12)[0] if low < 40 else 0.0
        return float(stats.norm.cdf(-nc)) + tail
    high = min(-nc, 40.0)    # t < 0: Z + nc ≤ 0 and S ≤ (Z + nc) / t
    return integrate.quad(lambda z: stats.norm.pdf(z) * stats.chi2.cdf(df * ((z + nc) / t) ** 2, df), -40, high,
                          limit=500, epsabs=1e-15, epsrel=1e-12)[0] if high > -40 else 0.0


def nct_lower(t, df, gamma):
    """The exact (1 − ``gamma``) lower confidence bound on the noncentrality of an observed noncentral t_df ``t``: the
    nc at which P(T ≥ t) = gamma (P(T ≤ t) falls continuously in nc)."""
    def excess(nc):
        return nct_cdf(t, df, nc) - (1 - gamma)

    width, low = 1 + abs(t), t
    while excess(low) <= 0:
        low, width = low - width, 2 * width
    width, high = 1 + abs(t), t
    while excess(high) >= 0:
        high, width = high + width, 2 * width
    return brentq(excess, low, high, xtol=1e-12 * (1 + abs(t)), rtol=1e-12)


def ncf_sf(f, p, m, nc):
    """P(F > f), F noncentral F(p, m, nc): scipy's (verified against a χ² mixture), its quadrature over the
    denominator's χ²_m where scipy's is not finite."""
    found = float(stats.f.sf(f, p, m) if nc == 0 else stats.ncf.sf(f, p, m, nc))
    if math.isfinite(found):
        return found
    return integrate.quad(lambda u: stats.ncx2.sf(f * p * stats.chi2.ppf(u, m) / m, p, nc), 0, 1, limit=500)[0]


def ncf_lower(f, p, m, gamma):
    """The exact (1 − ``gamma``) lower confidence bound on the noncentrality (≥ 0) of an observed noncentral F(p, m)
    ``f``: the nc at which P(F ≥ f) = gamma, 0 where even nc = 0 gives at least gamma."""
    def excess(nc):
        return ncf_sf(f, p, m, nc) - gamma

    if excess(0.0) >= 0:
        return 0.0
    high = max(1.0, p * f)
    while excess(high) <= 0:
        high *= 2
    return brentq(excess, 0.0, high, xtol=1e-12 * high, rtol=1e-12)


def power(a, spread, seeds, level):
    """The probability that the low-side t-test passes: the noncentral t's tail at the standardized effect a /
    ``spread`` (exact for Gaussian seeds: each seed's a is a fixed linear map of its y, `coord.low_side`)."""
    df = seeds - 1
    return 1 - nct_cdf(t_isf(level, df), df, math.sqrt(seeds) * a / spread)


def critical(level, p, seeds):
    """The powers' critical value of the gate's Hotelling T² as F(p, seeds − p) at ``level``: scipy's quantile times
    (1 + CRITICAL_SLACK), cheap beside `coord.certified_threshold`; `check_critical` checks it at a count."""
    return float(stats.f.isf(level, p, seeds - p)) * (1 + CRITICAL_SLACK)


def check_critical(level, p, seeds):
    """Raise unless `critical` is at least the shipped critical value: `coord.certified_threshold` (as F) times (1 +
    HOTELLING_SLACK), the slack of `coord.exact_hotelling`'s tight enclosure (a singular or loose one, which only
    rejects less, is not covered). A power at `critical` is then at most the shipped test's."""
    shipped = certified_threshold(level, p, seeds) * Fraction(seeds - p, p * (seeds - 1)) * (1 + HOTELLING_SLACK)
    if Fraction(critical(level, p, seeds)) < shipped:
        raise ValueError(f"scipy's F({p}, {seeds - p}) quantile at {level} is below the certified threshold")


def hotelling_power(lam, p, seeds, level):
    """The probability that an exact law's lack-of-fit test (`coord.lack_of_fit`) rejects at ``seeds`` seeds and
    ``level``, λ = ``lam`` = μᵀΣ⁻¹μ per seed of its p coordinates: Hotelling's T² (n − p) / (p (n − 1)) is a
    noncentral F(p, n − p, n λ) for Gaussian seeds, past `critical` (a lower bound where `check_critical` holds)."""
    return ncf_sf(critical(level, p, seeds), p, seeds - p, seeds * lam)


def directional_power(gaps, seeds, level):
    """A lower bound on the probability that a mix's shipped lack-of-fit test (`coord.lack_of_fit` with the count's
    two recorded functionals c) rejects at ``seeds`` seeds and ``level``: it rejects where both one-sided t's of c·y
    exceed √q (q `coord.certified_threshold` at p = 1; here `critical`, at least q where `check_critical` holds), each
    a noncentral t_{n − 1}(√n gap) for Gaussian seeds (``gaps``: per seed, E c·y / sd c·y; p37 (32)), so the power is
    at least 1 − Σ P(t ≤ √q) over the two sides."""
    root = math.nextafter(math.sqrt(critical(level, 1, seeds)), math.inf)
    return max(0.0, 1 - sum(nct_cdf(root, seeds - 1, math.sqrt(seeds) * g) for g in gaps))


def decay_factor(fit, decay=DECAY):
    """d = r^(−decay power) per width: the decay model's gate row is d ⊙ y per seed (mean d ⊙ E y, covariance
    diag(d) Σ_y diag(d)) of the pilot's."""
    return np.asarray(fit["ratios"], dtype=float) ** (-decay * fit["power"])


def decayed(fit, decay=DECAY):
    """(K's numerical generators, None for K = {0}; μ; Σ_z; M) of ``fit``'s law curve under the decay model
    (`decay_factor`), in the gate's coordinates Z = Mᵀy (M ``fit["map"]``, fixed by design): μ = Mᵀ(d ⊙ curve), Σ_z =
    Mᵀ D Σ_y D M, Σ_y the seeds' covariance of y (``sigma``, of y / v at v = r^lead)."""
    d = decay_factor(fit, decay)
    mapping = np.asarray(fit["map"], dtype=float)
    scaled = mapping * (d * np.asarray(fit["ratios"], dtype=float) ** float(Fraction(fit["exponents"][0])))[:, None]
    generators = cone_generators(fit, mapping) if "mix" in fit else None
    return (generators, mapping.T @ (d * np.asarray(fit["curve"], dtype=float)),
            scaled.T @ np.asarray(fit["sigma"], dtype=float) @ scaled, mapping)


def decay_power(found, seeds, level):
    """An exact law's `hotelling_power` at its `decayed` row ``found`` (λ = μᵀΣ_z⁻¹μ)."""
    generators, mu, cov, _ = found
    if generators is not None:
        raise ValueError("a mix's decay power is its directional bound (`directional_power`), not Hotelling's")
    return hotelling_power(float(mu @ np.linalg.solve(cov, mu)), len(mu), seeds, level)


def in_null(found):
    """Whether the decayed mean μ of ``found`` (`decayed`) lies in its test's null set K ∪ −K (the numerical cone's,
    inside K), decided in the identity metric within rounding: d² ≤ (W eps)² (1 + |μ|²)."""
    generators, mu, _, mapping = found
    distance = two_cone_distance(mu, np.eye(len(mu)), generators)
    return bool(distance <= (len(mapping) * np.finfo(float).eps) ** 2 * (1 + mu @ mu))


def candidates(fit):
    """A mixed ``fit``'s candidate weights w in Z = Mᵀy, data-free (family and map only), exact (Fractions): (K's,
    −K's, inner). K's: the numerical cone's polar extreme rays (−high, 1), (low, −1), each shifted on the amplitude
    column past its certified `polar_support` plus POLAR_MARGIN, so c = M w is negative on every atom (power). −K's:
    their negatives and the amplitude e₀ (positive on every atom; interior to −K's polar cone, where the extreme rays
    are weak). Inner: minus the normals (−h, 1), (l, −1) of an inner wedge of K, its slopes [l, h] inside the
    certified slopes of the two edge atoms (`_edge_slopes`): both positive on a mean only inside K (unpowered)."""
    return _candidates(json.dumps([fit["map"], fit["mix"], fit["ratios"]]))


@cache
def _candidates(key):
    """`candidates` on its fields as JSON (cached: every pilot of one design shares them)."""
    mapping, mix, ratios = json.loads(key)
    fit = {"map": mapping, "mix": mix, "ratios": ratios}
    low, high = cross_section(cone_generators(fit, mapping))
    gate = [[Fraction(x) for x in row] for row in mapping]
    lead = float(Fraction(mix["lead"]))
    found = []
    for edge in ((-high, 1.0), (low, -1.0)):
        w = [Fraction(float(x)) for x in edge]
        c = [sum(m * x for m, x in zip(row, w)) for row in gate]
        terms = sum(abs(float(x)) * (r / ratios[-1]) ** lead for x, r in zip(c, ratios))
        shift = max(polar_support(c, fit, BUDGET * terms, math.inf)[0], 0) + Fraction(POLAR_MARGIN * terms)
        found.append((w[0] - shift / gate[-1][0], *w[1:]))
    amplitude = (Fraction(1), *(Fraction(0) for _ in gate[0][1:]))
    inner_low, inner_high = _edge_slopes(fit, gate)
    inner = ((inner_high, Fraction(-1)), (-inner_low, Fraction(1)))
    return tuple(found), (*(tuple(-x for x in w) for w in found), amplitude), inner


def _edge_slopes(fit, gate):
    """(l, h): exact slopes with [l, h] inside the cross-section of the cone of the two atoms whose numerical slopes
    are the extremes (`coord.family_atoms`, in Z = ``gate``ᵀ y): each atom's slope enclosed in interval arithmetic
    (its betas the grid's, never past the family's certified bounds), l the low atom's upper end, h the high's lower."""
    check_family(fit)
    _, atoms = _family(fit)
    keys = [(atom, point * np.array([bound for _, bound in factors], dtype=float))
            for atom, factors in zip(fit["mix"]["atoms"], atoms) for point in beta_grid(len(factors))]
    slopes = cone_generators(fit, fit["map"])[1]
    rate = _interval(Fraction(fit["mix"]["rate"]))
    lead = _interval(Fraction(fit["mix"]["lead"]))
    logs = [iv.log(_interval(Fraction(r))) for r in fit["ratios"]]

    def slope(key):
        atom, betas = key
        bounds = [min(Fraction(float(beta)), _fraction(iv.exp(rate * iv.log(_interval(Fraction(ratio))))._mpi_[0]))
                  for (_, ratio), beta in zip(atom, betas)]
        f = [iv.exp(lead * log + sum((_interval(Fraction(exponent)) * iv.log(1 + _interval(beta) * iv.exp(-rate * log))
                                      for (exponent, _), beta in zip(atom, bounds)), iv.mpf(0))) for log in logs]
        z = [sum((_interval(row[j]) * x for row, x in zip(gate, f)), iv.mpf(0)) for j in range(2)]
        return (z[1] / z[0])._mpi_

    low, high = slope(keys[int(np.argmin(slopes))]), slope(keys[int(np.argmax(slopes))])
    return _fraction(low[1]), _fraction(high[0])


def vectors(fit, side):
    """The functionals c = M w on y of the weights ``side``: exact from M's recorded floats, then floats."""
    mapping = [[Fraction(m) for m in row] for row in fit["map"]]
    return np.array([[float(sum(m * Fraction(x) for m, x in zip(row, w))) for row in mapping] for w in side])


def candidate_gaps(fit, mean, cov):
    """(`candidates`, per side each candidate's standardized gap c·mean / √(cᵀ cov c)); None where one has no spread."""
    sides = candidates(fit)
    gaps = []
    for side in sides:
        c = vectors(fit, side)
        sd = np.sqrt(np.einsum("ij,jk,ik->i", c, cov, c))
        if not (sd > 0).all():
            return None
        gaps.append(c @ mean / sd)
    return sides, gaps


def gap_bounds(deltas, seeds, gamma):
    """The exact one-sided (1 − ``gamma``) lower confidence bound on each standardized mean of ``deltas`` (observed at
    ``seeds`` seeds: √n δ̂ is a noncentral t_{n − 1}(√n δ))."""
    root = math.sqrt(seeds)
    return [nct_lower(root * g, seeds - 1, gamma) / root for g in deltas]


def chosen(sides, lowers):
    """(gaps, functionals): per side (`candidates`' K and −K weights, ``sides``) the candidate of the largest lower
    bound (``lowers``, per side)."""
    best = [max(range(len(lower)), key=lower.__getitem__) for lower in lowers]
    return [lower[j] for lower, j in zip(lowers, best)], [list(side[j]) for side, j in zip(sides, best)]


def record(fit, functionals):
    """The gate's record of a mixed ``fit`` (`coord.low_side`'s ``recorded``): its map and the chosen functionals'
    exact weights."""
    return {"map": fit["map"], "functionals": [[str(x) for x in w] for w in functionals]}


def decay_statistics(fit):
    """The decay test's standardized statistics under the decay model (`decay_factor`: the gate's row is d ⊙ y per
    seed), with the seeds' covariance and the seeds' mean (a ``planned`` fit, `at_pilot`: the fitted law curve × d).
    An exact law: (p, λ̂), λ̂ = x̄ᵀS⁻¹x̄ of x_s = Bᵀ diag(d) y_s; from the seeds' mean, `coord.exact_hotelling`'s
    certified lower bound on an exact annihilator B divided by n (conservative); planned, in floats on M. A mix:
    `candidate_gaps`. A str where they are degenerate."""
    ys = np.asarray(fit["samples"], dtype=float) * decay_factor(fit)
    cov = np.atleast_2d(np.cov(ys, rowvar=False, ddof=1))
    mean = decay_factor(fit) * np.asarray(fit["curve"], dtype=float) if fit.get("planned") else ys.mean(axis=0)
    if "mix" in fit:
        found = candidate_gaps(fit, mean, cov)
        return found or "a candidate functional's decayed values do not vary over the seeds"
    mapping = np.asarray(fit["map"], dtype=float)
    spread = mapping.T @ cov @ mapping
    p = len(spread)
    if np.linalg.eigvalsh(spread)[0] <= p * np.finfo(float).eps * np.trace(spread):
        return "the decayed row's lack-of-fit coordinates do not vary over the seeds"
    if fit.get("planned"):
        centre = mapping.T @ mean
        return p, float(centre @ np.linalg.solve(spread, centre))
    bound = exact_hotelling({**fit, "samples": ys.tolist()})
    if bound is None:
        return "the decayed row's lack-of-fit coordinates' certified covariance is singular"
    return p, float(bound) / len(ys)


def decay_bound(fit, gamma):
    """(the decay test's plug-in at its (1 − ``gamma``) region end, None, None) or (None, why it is unresolved, the
    pilot size whose estimates would resolve it or None); the estimates where ``gamma`` is None. Every gate statistic
    is a pilot one's of x_s, linear in d ⊙ y_s (`decay_statistics`), so the pilot bounds it exactly in law (Gaussian
    seeds; the inversions are floats, not certified). An exact law: λ's lower bound inverting the noncentral F of the
    pilot's Hotelling T² (`ncf_lower`); unresolved at 0. A mix: each candidate's gap bounded below at `mix_share`
    (`candidates`' three groups; Bonferroni). Powered where K's and −K's best bounds (`chosen`) are positive; unpowered
    where both inner normals' bounds are positive (the decayed mean then lies in an inner wedge of K, so K holds it);
    else unresolved (the signs, and the pilot size resolving them, from the central t)."""
    n = fit["df"] + 1
    found = decay_statistics(fit)
    if isinstance(found, str):
        return None, found, None
    if "mix" not in fit:
        p, lam = found
        if gamma is None:
            return {"lambda": lam, "p": p, "estimate": lam, "unpowered": False}, None, None

        def statistic(k):
            return (k - p) / (p * (k - 1)) * k * lam      # Hotelling's T² as F, read at k seeds

        bound = ncf_lower(statistic(n), p, n - p, gamma) / n
        if bound > 0:
            return {"lambda": bound, "p": p, "estimate": lam, "unpowered": False}, None, None
        return (None, f"the decayed row's noncentrality's lower bound is 0 (λ̂ {lam:.3g} per seed)",
                smallest(lambda k: statistic(k) > stats.f.isf(gamma, p, k - p), n, CAP))
    sides, deltas = found
    power_sides, inner = sides[:2], deltas[2]
    if gamma is None:
        gaps, functionals = chosen(power_sides, deltas[:2])
        if min(inner) >= 0 or min(gaps) > 0:
            unpowered = bool(min(inner) >= 0)
            return ({"gaps": None if unpowered else gaps, "functionals": functionals, "unpowered": unpowered,
                     "estimate": None if unpowered else min(gaps) ** 2,
                     "unpowered_reason": _unpowered_reason("gaps", inner, "≥ 0") if unpowered else None},
                    None, None)
        return None, f"its decayed row is undetectable along the candidates (gaps {_listed(deltas[0])} per seed)", None
    share = mix_share(sides, gamma)

    def resolves(k):    # each bound's sign at k seeds, from the central t: lower > 0 ⇔ √k δ̂ > t_{k − 1}(1 − share)
        edge = t_isf(share, k - 1) / math.sqrt(k)
        return min(inner) > edge or (max(deltas[0]) > edge and max(deltas[1]) > edge)

    if not resolves(n):
        resolvable = (max(deltas[0]) > 0 and max(deltas[1]) > 0) or min(inner) > 0
        return (None, f"the decayed row's region straddles its null set's boundary (candidate gaps "
                      f"{_listed(deltas[0])}; {_listed(deltas[1])}; inner {_listed(inner)} per seed)",
                smallest(resolves, n, CAP) if resolvable else None)
    lowers = [gap_bounds(side, n, share) for side in deltas]
    gaps, functionals = chosen(power_sides, lowers[:2])
    unpowered = bool(min(lowers[2]) > 0)
    return ({"gaps": None if unpowered else gaps, "functionals": functionals, "unpowered": unpowered,
             "estimate": None if unpowered else min(chosen(power_sides, deltas[:2])[0]) ** 2,
             "unpowered_reason": _unpowered_reason(f"lower bounds at the (1 − {gamma:.3g}) end", lowers[2], "> 0")
             if unpowered else None}, None, None)


def _unpowered_reason(what, values, sign):
    """Why a mix's decay is undetectable: its inner normals' ``values`` (per seed) are all ``sign``."""
    return (f"its decayed mean lies in an inner wedge of its null set K (inner normals' {what} {_listed(values)} per "
            f"seed, all {sign}): the gate cannot detect the registered n^-{DECAY} decay, so the row is undetermined")


def mix_share(sides, gamma):
    """Each of a mix's one-sided gap bounds' share of its region's ``gamma``: one per candidate of ``sides``
    (`candidates`), Bonferroni."""
    return gamma / sum(len(side) for side in sides)


def _listed(values):
    """``values`` as 3-digit numbers, comma-separated."""
    return ", ".join(f"{v:.3g}" for v in values)


def upper_spread(spread, df, gamma):
    """The one-sided (1 − ``gamma``) upper confidence bound on a normal standard deviation ``spread`` estimated at
    ``df`` degrees of freedom (χ²)."""
    return spread * math.sqrt(df / stats.chi2.ppf(gamma, df))


def bounded(e, gamma):
    """(an effect's plug-ins {"theta", "decay"} at the (1 − ``gamma``) end of each of its regions, None, None) or (None,
    why a region reaches an effect no count powers, the pilot size whose estimates would resolve it or None); the
    estimates where ``gamma`` is None. θ = E a / sd a: √n â / ŝ is a noncentral t_{n − 1}(√n θ) (Gaussian seeds), so
    `nct_lower` bounds it exactly; the decay's, `decay_bound`."""
    fit = e["fit"]
    name = f"{e['arm']} {e['quantity']} {e['tensor']}"
    n = fit["df"] + 1
    theta = e["a"] / e["spread"]
    low = theta if gamma is None else nct_lower(math.sqrt(n) * theta, n - 1, gamma) / math.sqrt(n)
    if low <= 0:
        return None, (f"{name}: a's standardized lower confidence bound {low:.3g} is not positive (a / spread "
                      f"{theta:.3g})"), smallest(lambda k: math.sqrt(k) * theta > t_isf(gamma, k - 1), n, CAP)
    decay, why, needed = decay_bound(fit, gamma)
    if why:
        return None, f"{name}: {why}", needed
    return {"theta": low, "decay": decay}, None, None


def region_gamma(rows, confidence, conformance=False):
    """Each region's γ: (1 − ``confidence``) / (1 + M + C), M the mixed low-side fits of ``rows``, C 1 where a
    ``conformance`` count shares the confidence (`conformance_count`); None where ``confidence`` is."""
    mixed = sum("mix" in fit for row in rows for fit in row["low_side"])
    return None if confidence is None else (1 - confidence) / (1 + mixed + conformance)


def smallest(enough, start, cap=math.inf):
    """The n ≥ ``start`` where ``enough`` first holds by doubling then bisection: enough(n) and n == start or not
    enough(n − 1), the smallest such n for a monotone ``enough``; None where it fails at every n ≤ ``cap``."""
    if enough(start):
        return start
    low, high = start, 2 * start
    while not enough(min(high, cap)):
        if high >= cap:
            return None
        low, high = high, 2 * high
    high = min(high, cap)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if enough(mid) else (mid, high)
    return high


def estimate(power, target, reps, start, cap=math.inf):
    """A seed count from a simulated ``power`` (over ``reps`` draws): {"n": `smallest`'s crossing of ``target``, which
    assumes a monotone power, "band": [the crossings of target ∓ 2 se] (None where not reached by ``cap``), "monotone":
    whether the power misses ``target`` on n − 2..n − 1 and reaches it on n..n + 2 (within [start, cap]), "se":
    √(P(1 − P) / reps) at P = ``target``}; None where ``target`` is not reached by ``cap``."""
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


def margin_power(spread, seeds, level, one_sided, tolerance):
    """The probability that a check's k se (k the Student-t quantile at ``level``, `Check.margin`) is within
    ``tolerance`` at ``seeds`` seeds, when the per-seed slope has standard deviation ``spread``: se^2 = spread^2
    chi^2_{seeds-1} / (seeds - 1) / seeds (normality the approximation)."""
    df = seeds - 1
    k = t_ppf(1 - level / (1 if one_sided else 2), df)
    return 1.0 if spread == 0 else float(stats.chi2.cdf(df * seeds * (tolerance / (k * spread)) ** 2, df))


def bounded_effects(rows, confidence=CONFIDENCE, conformance=False):
    """`seed_count`'s plug-ins: (the low-side effects of the pilot's ``rows``, each with its ``bound`` (`bounded` at
    `region_gamma`; the estimates where ``confidence`` is None), its ``recorded`` fit (`record`, checked by
    `coord.recorded_polar` as the gate checks it; {} for an exact law, whose map is fixed by design) and
    ``decay_distance`` (the decayed row's λ̂, or a mix's smaller chosen gap² per seed; None where unpowered); the
    slope checks with their spreads (`upper_spread` at that γ); the reasons the pilot cannot support a count, each
    with the pilot size whose estimates would resolve it (None: none does))."""
    reasons = [(f"{row['arm']} {row['quantity']} {row['tensor']}: undetermined: {row['undetermined']}", None)
               for row in rows if row["undetermined"] and not row["reported"]]
    fits = [(row, fit) for row in rows for fit in row["low_side"]]
    effects = [{"arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "law": fit["law"],
                "a": fit["a"], "spread": fit["se"] * math.sqrt(fit["df"] + 1), "fit": fit,
                "fails_in_pilot": not row["slope_holds"] or lack_of_fit_fails(fit)}
               for row, fit in fits]
    reasons += [(f"{e['arm']} {e['quantity']} {e['tensor']}: a = {e['a']:.4g}, spread {e['spread']:.4g}", None)
                for e in effects if not (e["a"] > 0 and 0 < e["spread"] < math.inf and e["a"] < math.inf)]
    slopes = [slope_check(row) for row in rows if row["slope"] is not None]
    if reasons or not (fits or slopes):
        return effects, [], reasons or [("the pilot has neither a low-side fit nor a slope check", None)]
    gamma = region_gamma(rows, confidence, conformance)
    for e in effects:
        e["bound"], why, needed = bounded(e, gamma)
        if why:
            reasons.append((why + (": no pilot size resolves it" if needed is None
                                   else f": a pilot of {needed} seeds resolves it"), needed))
            continue
        decay = e["bound"]["decay"]
        e["decay_unpowered"], e["decay_distance"] = decay["unpowered"], decay["estimate"]
        e["decay_unpowered_reason"] = decay.get("unpowered_reason")
        e["recorded"] = record(e["fit"], decay["functionals"]) if "functionals" in decay else {}
        if e["recorded"] and not recorded_polar({**e["fit"], **e["recorded"]}):
            reasons.append((f"{e['arm']} {e['quantity']} {e['tensor']}: its recorded functionals fail the gate's "
                            "polar certificate", None))
    if reasons:
        return effects, [], reasons
    spreads = [(c, c.se * math.sqrt(c.seeds)) for c in slopes]
    if gamma is not None:
        spreads = [(c, upper_spread(spread, c.seeds - 1, gamma)) for c, spread in spreads]
    return effects, spreads, reasons


def seed_count(rows, level, confidence=CONFIDENCE, conformance=False):
    """(the smallest count, up to CAP, at which every low-side fit of the pilot's judged ``rows`` reaches POWER at
    ``level`` in its t-test (`power`) and against the decay model (`hotelling_power`, a mix's `directional_power` along
    its recorded functionals), and every slope margin is within SLOPE_TOLERANCE with power POWER (`margin_power`); the
    effects with their powers and ``recorded`` fits. None, with the reasons, where the pilot supports none). Each test
    is powered at the (1 − γ) end of its region (`bounded_effects`, γ = `region_gamma`), so the count is an upper
    ``confidence`` bound on the count the truth needs (Gaussian seeds), by the union bound: the truth-fixed tests fail
    only through the binding one's region (γ), each mix's decay test, whose functionals the pilot chooses, through its
    own (γ each), and a ``conformance`` count through its own (γ). ``confidence`` None: the estimates plugged in. A
    mix whose decayed region lies in K sets no decay power (``decay_unpowered``; the gate fails its row as
    undetermined, `coord.undetectable`). The decay powers' critical values
    are checked at the count (`check_critical`)."""
    effects, spreads, reasons = bounded_effects(rows, confidence, conformance)
    if reasons:
        return None, [text for text, _ in reasons]

    def decay_test(e, seeds):
        decay = e["bound"]["decay"]
        return (math.nan if decay["unpowered"] else directional_power(decay["gaps"], seeds, level)
                if "gaps" in decay else hotelling_power(decay["lambda"], decay["p"], seeds, level))

    def powers(e, seeds):
        return power(e["bound"]["theta"], 1.0, seeds, level), decay_test(e, seeds)

    def enough(seeds):      # the t-tests and slopes first: they are the cheaper
        return (all(power(e["bound"]["theta"], 1.0, seeds, level) >= POWER for e in effects)
                and all(margin_power(spread, seeds, level, c.side is not None, SLOPE_TOLERANCE) >= POWER
                        for c, spread in spreads)
                and not any(decay_test(e, seeds) < POWER for e in effects))

    start = max([2] + [len(e["fit"]["centre"]) + 1 for e in effects])     # S_z invertible: more seeds than Z's dims
    seeds = smallest(enough, start, CAP)
    if seeds is None:
        return None, [f"the powers do not reach {POWER} by {CAP} seeds"]
    for p in {1 if "gaps" in e["bound"]["decay"] else e["bound"]["decay"]["p"] for e in effects
              if not e["bound"]["decay"]["unpowered"]}:
        check_critical(level, p, seeds)
    for e in effects:
        e["power"], decay = powers(e, seeds)
        e["decay_power"] = None if e["decay_unpowered"] else decay
        e["power_below"] = (min(x for x in powers(e, seeds - 1) if not math.isnan(x)) if seeds > start else None)
        e["bound"] = {"theta": e["bound"]["theta"], **{k: v for k, v in e["bound"]["decay"].items()
                                                       if k in ("lambda", "gaps")}}
        del e["fit"]
    return {"n": seeds, "confidence": confidence, "gamma": region_gamma(rows, confidence, conformance),
            "slope_spreads": [spread for _, spread in spreads]}, effects


def at_pilot(rows, n, planned=True):
    """``rows`` with their estimates read as from a pilot of ``n`` seeds: each standardized statistic kept (a / spread
    and a slope's spread through their standard errors over √n; the decay's from the recorded seeds) and inverted at
    ``n`` (each fit's df n − 1). Planning rule (``planned``): the decay's means are read at the fitted law curve times
    d, the estimate under a correct engine, not the seeds' noisy mean (no coverage is claimed for a plan: the gate's
    count, from its own pilot, is the guarantee); else at the seeds' mean, as that count reads them."""
    return [{**row, "slope": row["slope"] and {**row["slope"], "seeds": n,
                                               "se": row["slope"]["se"] * math.sqrt(row["slope"]["seeds"] / n)},
             "low_side": [{**fit, "df": n - 1, "se": fit["se"] * math.sqrt((fit["df"] + 1) / n), "planned": planned}
                          for fit in row["low_side"]]}
            for row in rows]


def expected_count(rows, level, n, planned=True, conformance=False):
    """The count a pilot of ``n`` seeds is expected to give: `seed_count`'s bound on ``rows``' estimates read at that
    size (`at_pilot`, ``planned``)."""
    return seed_count(at_pilot(rows, n, planned), level, conformance=conformance)


def resolution(rows, n, conformance=False):
    """A lower bound on the probability that a confidence pilot of ``n`` seeds resolves every region of ``rows``
    (`bounded_effects` gives no reason) when the truth is their planned estimates (`at_pilot`, Gaussian seeds): one
    less the union over the fits of each failing. a: P(√n â / ŝ past t_{n−1}(1 − γ)), a noncentral t; an exact law:
    P(its Hotelling F past the central F's (1 − γ) quantile), a noncentral F; a mix (each candidate's t past its
    `mix_share` edge, noncentral t's): the larger of P(powered) ≥ P(K's best past) + P(−K's best past) − 1 (Fréchet)
    and P(unpowered) ≥ 1 − Σ over the inner normals of P(not past). 0 where a region is not resolvable at all."""
    planned = at_pilot(rows, n)
    effects, _, reasons = bounded_effects(planned, None, conformance)
    if reasons:
        return 0.0
    gamma = region_gamma(planned, CONFIDENCE, conformance)
    root, df = math.sqrt(n), n - 1
    failure = 0.0
    for e in effects:
        failure += nct_cdf(t_isf(gamma, df), df, root * e["a"] / e["spread"])
        found = decay_statistics(e["fit"])
        if "mix" not in e["fit"]:
            p, lam = found
            failure += 1 - ncf_sf(stats.f.isf(gamma, p, n - p), p, n - p, n * lam)
            continue
        sides, deltas = found
        edge = t_isf(mix_share(sides, gamma), df)
        past = [[1 - nct_cdf(edge, df, root * g) for g in side] for side in deltas]
        failure += 1 - max(max(past[0]) + max(past[1]) - 1, 1 - sum(1 - p for p in past[2]), 0.0)
    return max(0.0, 1 - failure)


def pilot_size(rows, level, start, conformance=False, step=2 ** 0.25):
    """The rows' pilot size n ≥ ``start`` minimising the seeds measured, n + its `expected_count` at ``level``:
    {"n", "count": its count, "first": the smallest n whose confidence pilot resolves every region with probability
    at least POWER under the plan (`resolution`, a union over the fits), "resolution": that probability at "first",
    "grid", "totals": {n: n + its count, None where it has none} at every size evaluated}; None where no size ≤ CAP
    gives a count. The scan: a geometric grid by ``step`` from "first" until n alone reaches the best total, a ternary
    search for the least total over the integers between the best grid point's neighbours, then bisection for the
    smallest size reaching it; n the smallest size of the least total evaluated. Guaranteed: a total no larger than the
    grid's least; where the total is unimodal on the bracket, its smallest minimiser. Not guaranteed: unimodality."""
    first = smallest(lambda k: resolution(rows, k, conformance) >= POWER, start, CAP)
    if first is None:
        return None
    counts = {}

    def total(n):
        if n not in counts:
            counts[n] = expected_count(rows, level, n, conformance=conformance)[0]
        return math.inf if counts[n] is None else n + counts[n]["n"]

    grid, best = [first], math.inf
    while grid[-1] < min(best, CAP):
        best = min(best, total(grid[-1]))
        grid.append(max(grid[-1] + 1, math.ceil(grid[-1] * step)))
    if best == math.inf:
        return None
    k = min(range(len(grid) - 1), key=lambda i: total(grid[i]))
    edge, low, high = grid[max(k - 1, 0)], grid[max(k - 1, 0)], grid[k + 1]
    while high - low > 2:
        third = (high - low) // 3
        if total(low + third) < total(high - third):
            high -= third
        else:
            low += third
    for m in range(low, high + 1):
        total(m)
    least = min(map(total, list(counts)))
    high = min(m for m in counts if total(m) == least)
    while high - edge > 1 and total(edge) > least:     # the least total's smallest size, by bisection
        middle = (edge + high) // 2
        edge, high = (edge, middle) if total(middle) <= least else (middle, high)
    n = min(counts, key=lambda m: (total(m), m))
    return {"n": n, "count": counts[n], "first": first, "resolution": resolution(rows, first, conformance),
            "grid": grid[:-1],
            "totals": {m: None if c is None else m + c["n"] for m, c in sorted(counts.items())}}


def conformance_count(record, level, gamma=1 - CONFIDENCE):
    """(the smallest seed count >= the pilot's at which every check of the pilot's module_conformance ``record``
    (`coord.conformance_record`) reaches POWER at ``level`` (`margin_power`), each check with its pilot slope, spread
    and power; None, with the reasons, where the pilot cannot support one: a measurement error, no checks, or a check
    without a finite standard error). Each spread is its `upper_spread` at ``gamma`` (None: the pilot's): an upper
    confidence bound on the count as in `seed_count` (its region's γ there, `region_gamma`). A check with no seed
    variation (standard error 0: one the seed cannot move, e.g. the loss input's gradient under `validate`'s linear
    loss) has margin 0 at every count, as `validate.gate` reads it."""
    checks = record["checks"]
    if record["error"] is not None:
        return None, [f"module_conformance: {record['error']}"]
    if not checks:
        return None, ["module_conformance: the pilot ran no checks"]
    reasons = [f"module_conformance {c['quantity']} {c['name']}: standard error {c['se']}"
               for c in checks if not math.isfinite(c["se"])]
    if reasons:
        return None, reasons
    spreads = [c["se"] * math.sqrt(c["seeds"]) for c in checks]
    if gamma is not None:
        spreads = [upper_spread(spread, c["seeds"] - 1, gamma) for c, spread in zip(checks, spreads)]

    def powers(seeds):
        return [margin_power(spread, seeds, level, c["one_sided"], TOLERANCE) for c, spread in zip(checks, spreads)]

    seeds = next(n for n in itertools.count(min(c["seeds"] for c in checks)) if min(powers(n)) >= POWER)
    return seeds, [{**c, "spread": spread, "power": power, "fails_in_pilot": c["failure"] is not None}
                   for c, spread, power in zip(checks, spreads, powers(seeds))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path, help="a coord.py --pilot JSON")
    parser.add_argument("--out", type=Path, required=True, help="the count for coord.py --count, or why there is none")
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    record, plug_in, plug_in_conformance = None, None, None
    expected = rows_pilot_seeds(pilot["arch"], pilot["widths"])
    if not (pilot.get("kind") == "pilot" and pilot["seeds"] == list(expected)):
        found, effects = None, [f"not a pilot run (coord.py --pilot, seeds {expected.start}..{expected.stop - 1}): "
                                f"{pilot.get('kind')}, {len(pilot['seeds'])} seeds from {pilot['seeds'][:1]}"]
    elif pilot["missing"] or not all(pilot["gated"].values()):
        found, effects = None, [f"gated rows missing from the pilot: {pilot['missing']}; gated {pilot['gated']}"]
    else:
        record = pilot["conformance"]
        level = test_level(n_row_tests(pilot["criteria"]) + (0 if record is None else record["tests"]))
        shared = record is not None
        found, effects = seed_count(pilot["criteria"], level, conformance=shared)
        plug_in = seed_count(pilot["criteria"], level, confidence=None)[0]
        plug_in = plug_in and plug_in["n"]
        plug_in_conformance = None if record is None else conformance_count(record, level, None)[0]
    conformance, checks = None, []      # None: no count, or the pilot skipped module_conformance
    if found is not None and record is not None:
        conformance, checks = conformance_count(record, level, region_gamma(pilot["criteria"], CONFIDENCE, True))
        if conformance is None:
            found, effects = None, checks
    seeds = None if found is None else found["n"]
    count = {"arch": pilot["arch"], "widths": pilot["widths"], "steps": pilot["steps"], "pilot": str(args.pilot),
             "device": pilot.get("device"), "seeds": seeds, "conformance_seeds": conformance, "confidence": CONFIDENCE,
             "plug_in_seeds": plug_in, "plug_in_conformance_seeds": plug_in_conformance,
             **({"reasons": effects} if found is None
                else {"search": found, "effects": effects, "conformance": checks})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(count, indent=2) + "\n")
    plugged = f"the pilot's estimates plugged in: {plug_in} seeds, conformance {plug_in_conformance}"
    if seeds is None:
        for reason in effects:
            print(f"pilot cannot support the power rule: {reason}")
        print(f"{pilot['arch']}: {plugged}")
        return 1
    print(f"{pilot['arch']}: pilot seeds {expected.start}..{expected.stop - 1}, widths {pilot['widths']}, level "
          f"{level:.2g} per test, power >= {POWER} at the (1 - {found['gamma']:.3g}) end of each test's region "
          f"(joint confidence {CONFIDENCE})")
    for e in effects:
        below = "n/a" if e["power_below"] is None else f"{e['power_below']:.3f}"
        b = e["bound"]
        print(f"  {e['arm']:6s} {e['quantity']:7s} {e['tensor']:24s} a = {e['a']:.4g}, spread {e['spread']:.2g} "
              f"(a/spread {e['a'] / e['spread']:.2f}, bounded {b['theta']:.2f}): power {e['power']:.3f}, against "
              f"n^-{DECAY} "
              + (f"NOT POWERED ({e['decay_unpowered_reason']})" if e["decay_unpowered"]
                 else f"{e['decay_power']:.3f} (directional gaps {', '.join(f'{g:.3g}' for g in b['gaps'])} per "
                      "seed, bounded)" if "gaps" in b
                 else f"{e['decay_power']:.3f} (λ {e['decay_distance']:.3g} per seed, bounded {b['lambda']:.3g})")
              + f" at {seeds} seeds, {below} at {seeds - 1}"
              + ("; FAILS in the pilot (slope check or lack-of-fit test)" if e["fails_in_pilot"] else ""))
    if conformance is None:
        print(f"{pilot['arch']}: the pilot skipped module_conformance: no conformance seed count")
    else:
        print(f"{pilot['arch']}: module_conformance seed count {conformance} (every check's k se <= {TOLERANCE} "
              f"with power >= {POWER} at level {level:.2g}), {len(checks)} checks; the most demanding:")
        for c in sorted(checks, key=lambda c: -c["spread"])[:5]:
            print(f"  {c['quantity']:7s} {c['name']:24s} measured {c['measured']:+.2f} engine {c['engine']:+.2f} "
                  f"se {c['se']:.3f}, spread {c['spread']:.3f}: power {c['power']:.3f} at {conformance} seeds"
                  + (f"; FAILS in the pilot: {c['failure']}" if c["failure"] else ""))
    gpu = count["device"] is not None and on_gpu(count["device"])
    print(f"{pilot['arch']}: seed count {seeds} at widths {pilot['widths']}, {pilot['steps']} steps (an upper "
          f"{CONFIDENCE} confidence bound; {plugged})"
          + ("" if gpu else f" (pilot on {count['device']}: a CPU check count, refused for the gate)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
