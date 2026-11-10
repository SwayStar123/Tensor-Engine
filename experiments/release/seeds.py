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
from scipy import stats

from .coord import (DECAY, POWER, SLOPE_TOLERANCE, TOLERANCE, certified_distance, certified_threshold, cone_distance,
                    cone_generators, cross_section, lack_of_fit_basis, lack_of_fit_threshold, n_row_tests, on_gpu,
                    polar, rows_pilot_seeds, slope_check, test_level, two_cone_distance)

DRAWS = 4000    # `decay_power`'s Monte Carlo draws: se ≤ 0.0035 at POWER
# `gate_rejects`: a draw's numerical direction w is a facet's normal where their angle's sine is within this (w carries
# the rounding of Z̄ minus its nearest point, relative to |Z̄|, not to the gap)
PARALLEL = 1e-6
CAP = 1 << 24    # `seed_count`'s search cap (a guard against a search running away): a larger count is none
# PROTOCOL 1a.1: the count is an upper confidence bound at this level on the count the true effects, spreads and
# covariances need (`bounded`), each test's plug-ins taken at the least favourable end of their own region
CONFIDENCE = 0.95


def power(a, spread, seeds, level):
    """The probability that the low-side t-test passes: the noncentral t's tail, the per-seed a normal (the
    approximation)."""
    df = seeds - 1
    return float(stats.nct.sf(stats.t.isf(level, df), df, math.sqrt(seeds) * a / spread))


def decayed(fit, decay=DECAY, relative=1.0):
    """(K's numerical generators, None for K = {0}; μ; Σ_z; M) of ``fit``'s law curve times ``relative`` per width times
    n^-``decay``, in the gate's coordinates Z = Mᵀy (`coord.low_side`) at v = that curve: μ = Mᵀv, Σ_z = MᵀΣ_yM, Σ_y =
    diag(v) Σ diag(v) with the pilot's relative covariance Σ (multiplicative noise carried over: the approximation).
    None where the curve is not positive and finite."""
    curve = _curve(fit, decay, relative)
    if not (np.isfinite(curve).all() and (curve > 0).all()):
        return None
    q = lack_of_fit_basis(fit["exponents"], fit["ratios"], curve)
    mapping = (q if "mix" not in fit else np.column_stack([np.eye(len(curve))[-1], q])) / curve[:, None]
    relative_map = mapping * curve[:, None]
    generators = cone_generators(fit, mapping) if "mix" in fit else None
    return generators, mapping.T @ curve, relative_map.T @ np.asarray(fit["sigma"], dtype=float) @ relative_map, mapping


def _curve(fit, decay=DECAY, relative=1.0):
    """``fit``'s pilot law curve times ``relative`` per width times n^-``decay`` (the decayed row's mean of
    RMS^power)."""
    r = np.asarray(fit["ratios"], dtype=float)
    return np.asarray(fit["curve"], dtype=float) * relative * r ** (-decay * fit["power"])


def gate_draws(found, seeds, draws=DRAWS):
    """(Z̄, S) per draw for a row of ``found`` (`decayed`) at ``seeds`` seeds: Z̄ ~ N(μ, Σ_z / n), (n − 1) S ~
    Wishart(Σ_z, n − 1) (Bartlett; common random numbers across counts)."""
    _, mu, cov, _ = found
    d = len(mu)
    rng = np.random.default_rng(0)
    centre, lower, uniform = (rng.standard_normal((draws, d)), np.tril(rng.standard_normal((draws, d, d)), -1),
                              rng.random((draws, d)))
    chol = np.linalg.cholesky(cov)
    bartlett = lower + np.sqrt(stats.chi2.ppf(uniform, seeds - 1 - np.arange(d)))[..., None] * np.eye(d)
    root = chol @ bartlett
    return mu + centre @ chol.T / math.sqrt(seeds), root @ root.transpose(0, 2, 1) / (seeds - 1)


def decay_power(found, fit, seeds, level, draws=DRAWS):
    """A lower bound on the rate at which the gate's lack-of-fit test rejects ``fit``'s row decayed as ``found``
    (`decayed`) at ``seeds`` seeds and ``level``, over `gate_draws` (`gate_rejects`). The t-test on a may fire too."""
    return float(np.mean(gate_rejects(found, fit, *gate_draws(found, seeds, draws), seeds, level)))


def drawn_fit(fit, mapping, centre, cov, seeds, size=None):
    """``fit`` as the gate records it from ``seeds`` seeds whose Z = ``mapping``ᵀy has mean ``centre`` and covariance
    ``cov`` (ddof 1): ``size`` (default Z's dimension + 1) pseudo-seeds y = M⁺ᵀz with exactly those moments.
    `coord.lack_of_fit` reads a mix's seeds through n and these moments alone, an exact law's at ``size`` = n."""
    size = size or len(centre) + 1
    basis = np.linalg.qr(np.column_stack([np.ones(size), np.eye(size)[:, :len(centre)]]))[0][:, 1:]    # ⊥ 1
    z = centre + math.sqrt(size - 1) * basis @ np.linalg.cholesky(cov).T
    return {**fit, "map": mapping.tolist(), "samples": (z @ np.linalg.pinv(mapping)).tolist(),
            "centre": list(centre), "cov": cov.tolist(), "df": seeds - 1}


def _certified(fit, mapping, centre, cov, direction, sign, seeds, target):
    """Whether `coord.lack_of_fit`'s certificate from ``direction`` clears ``target`` on side ``sign`` of one draw."""
    found = drawn_fit(fit, mapping, centre, cov, seeds)
    samples = [[Fraction(y) for y in seed] for seed in found["samples"]]
    return seeds * certified_distance(found, samples, direction, sign, float(target) / seeds) > target


_ROOMS = {}    # per certificate direction and family: (a room it failed at, one it cleared at or None)


def _certified_from(fit, mapping, direction, centres, covs, ws, sign, seeds, target):
    """Per draw, whether the gate's certificate from its direction ``ws`` (parallel to the fixed ``direction``) clears
    ``target`` on side ``sign``; False where undecided. Read through the room r, the largest shift of c = M
    ``direction``'s last width keeping the bound past the target (`coord._shift_room`, in closed form where its reach
    set is [0, r): the mean falls with the shift, or the quadratic has no second crossing; else undecided): the
    certificate clears iff its polar shift (`coord.polar`, budget and limit set by r) stays below r, which is monotone
    in r (a larger room only stops the branch and bound earlier, whose largest bound never grows as it splits) and
    scale-free in c. So each room is read against a bracket of rooms the shipped certificate (`_certified`) failed and
    cleared at, shared across draws, sides and counts; a room inside it is certified there and narrows it."""
    v = 1 / mapping[-1, 0]       # M's amplitude column is e_W / v_W: lowering c_W by h moves w by −h v_W e₀
    a, b = sign * direction, -sign * v * np.eye(2)[0]
    tau = float(target) / seeds
    ma, mb = centres @ a, centres @ b
    saa, sab, sbb = (np.einsum("i,nij,j->n", x, covs, y) for x, y in ((a, a), (a, b), (b, b)))
    quad, lin, const = mb ** 2 - tau * sbb, 2 * (ma * mb - tau * sab), ma ** 2 - tau * saa
    disc = lin ** 2 - 4 * quad * const
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where((quad < 0) | ((lin < 0) & (disc > 0)), 2 * const / (-lin + np.sqrt(np.maximum(disc, 0))),
                        np.inf)
    room = np.where((ma > 0) & (const > 0), room, 0.0)     # 0: the bound misses the target unshifted
    read = (room == 0) | (mb < 0) | ~((quad > 0) & (lin < 0) & (disc > 0))
    key = (mapping.tobytes(), direction.tobytes(), json.dumps([fit["mix"], fit["ratios"]]))
    low, high = _ROOMS.get(key, (0.0, None))
    while True:
        open_ = np.flatnonzero(read & (room > low) & (True if high is None else room < high))
        if not open_.size:
            break
        i = open_[np.argsort(room[open_])[len(open_) // 2]]
        if _certified(fit, mapping, centres[i], covs[i], ws[i], sign, seeds, target):
            high = room[i]
        else:
            low = room[i]
    _ROOMS[key] = low, high
    return read & (False if high is None else room >= high)


def gate_rejects(found, fit, centres, covs, seeds, level):
    """Per draw (Z̄, S), whether `coord.lack_of_fit` rejects ``fit``'s row decayed as ``found`` at ``seeds`` seeds and
    ``level``, to rounding. An exact law: Hotelling's T² past `coord.certified_threshold` (the gate encloses the same
    T²). A mix: the gate's decision, its numerical two-cone T± past the threshold, then each side certified from −e₀,
    else from its numerical direction w (`_certified_from`); a draw it leaves undecided counts as accepted: w at K's
    apex or off both facets' normals by more than PARALLEL, or a room not an interval (calling the shipped certificate
    there per draw costs ~0.1 s), so a mix's rate is a lower bound on the gate's."""
    generators, _, _, mapping = found
    p = len(mapping[0]) - (generators is not None)
    target = certified_threshold(level, p, seeds)
    if generators is None:
        return seeds * cone_distance(centres, covs, None)[0] > float(target)
    sides = [cone_distance(sign * centres, covs, generators) for sign in (1, -1)]
    rejects = seeds * np.minimum(sides[0][0], sides[1][0]) > lack_of_fit_threshold(level, p, seeds)
    low, high = cross_section(generators)
    e0 = -np.eye(2)[0]
    for sign, (_, w) in zip((1, -1), sides):
        side = np.zeros(len(centres), dtype=bool)
        for direction, own in [(e0, None), (np.array([-high, 1.0]), w), (np.array([low, -1.0]), w)]:
            todo = rejects & ~side
            if own is not None:
                cross = np.abs(own @ np.array([direction[1], -direction[0]]))
                parallel = cross <= PARALLEL * np.linalg.norm(own, axis=1) * np.linalg.norm(direction)
                todo &= parallel & (own @ direction > 0)
            todo = np.flatnonzero(todo)
            side[todo] = _certified_from(fit, mapping, direction, centres[todo], covs[todo],
                                         np.broadcast_to(direction, (len(todo), 2)) if own is None else own[todo],
                                         sign, seeds, target)
        rejects &= side
    return rejects


def _rounding(distance, mu, width):
    """Whether a squared distance of ``mu`` in the identity metric is within rounding of 0: ≤ (W eps)² (1 + |μ|²)."""
    return bool(distance <= (width * np.finfo(float).eps) ** 2 * (1 + mu @ mu))


def in_null(found):
    """Whether the decayed mean μ of ``found`` (`decayed`) lies in its test's null set K ∪ −K (the numerical cone's,
    inside K), decided in the identity metric within rounding (`_rounding`)."""
    generators, mu, _, mapping = found
    return _rounding(two_cone_distance(mu, np.eye(len(mu)), generators), mu, len(mapping))


def directions(fit):
    """(facets, interior, outer, k): functionals c of y on ``fit``'s decayed row (`decayed`) whose `gap` bounds its
    test's distance, and the dimension k in its scale's χ²_{m − k + 1} (`bounded`). ``outer``: the exact law's
    Σ_z⁻¹μ (its gap the distance to K = {0}; it depends on the pilot's S, k = Z's dimension, the inverse-Wishart law of
    that statistic); a mix's `coord.polar` of the nearest-point directions of μ and of −μ to K in the identity metric
    (for a point in the numerical cone, its facet farthest in that metric), functions of the pilot's seed means alone,
    so independent of its S for Gaussian seeds (k = 1: cᵀSc / cᵀΣc ~ χ²_m / m), each a lower bound on that side's
    distance for every μ. ``facets``: the numerical wedge's two edges (inside K): μ is in K where both gaps are ≤ 0
    and the wedge has an ``interior``; an exact law has none."""
    generators, mu, cov, mapping = decayed(fit)
    if generators is None:
        return [], False, [mapping @ np.linalg.solve(cov, mu)], len(mu)
    low, high = cross_section(generators)
    edges = [np.array([-high, 1.0]), np.array([low, -1.0])]
    mu_y = _curve(fit)
    outer = []
    for sign in (1, -1):
        d2, w = cone_distance(sign * mu, np.eye(len(mu)), generators)
        if _rounding(d2, mu, len(mapping)):
            w = max(edges, key=lambda edge: sign * edge @ mu / np.linalg.norm(edge))
        c = mapping @ w
        budget = 1e-3 * abs(c @ mu_y) / mu_y[-1]       # the shift moves the gap by at most 0.1 %
        outer.append(sign * np.array([float(x) for x in polar([Fraction(x) for x in c], fit, budget, math.inf)]))
    return [mapping @ edge for edge in edges], bool(low < high), outer, 1


def gap(c, fit, relative=1.0):
    """The per-seed gap c·μ_y / √(cᵀΣ_y c) of the functional ``c`` on ``fit``'s decayed row (`decayed`, its law curve
    times ``relative``): for c polar to K, a lower bound on the row's distance to K by Mahalanobis Cauchy–Schwarz."""
    curve = _curve(fit, relative=relative)
    scaled = c * curve
    return float(c @ curve / math.sqrt(scaled @ np.asarray(fit["sigma"], dtype=float) @ scaled))


def curve_spread(value, fit, step=1e-6):
    """The per-seed standard deviation of ``value`` (a function of the curve's relative factor per width) over the
    pilot's law curve, by the delta method: the curve's relative error is the seed means' projected on the law's
    relative columns (the fit's least squares), B v with v ~ N(0, BᵀΣB) per seed, B an orthonormal basis of those
    columns; the gradient by central differences."""
    r = np.asarray(fit["ratios"], dtype=float)
    columns = np.stack([r ** x for x in fit["exponents"]], axis=1) / np.asarray(fit["curve"], dtype=float)[:, None]
    basis = np.linalg.qr(columns)[0]
    grad = np.array([(value(1 + step * b) - value(1 - step * b)) / (2 * step) for b in basis.T])
    return math.sqrt(grad @ basis.T @ np.asarray(fit["sigma"], dtype=float) @ basis @ grad)


def upper_spread(spread, df, gamma):
    """The one-sided (1 − ``gamma``) upper confidence bound on a normal standard deviation ``spread`` estimated at
    ``df`` degrees of freedom (χ²)."""
    return spread * math.sqrt(df / stats.chi2.ppf(gamma, df))


def pilot_needed(estimate, spread, gamma, df=None):
    """The fewest pilot seeds n at which these estimates (``estimate``, per-seed standard deviation ``spread``) would
    bound ``estimate`` above 0 at one-sided (1 − ``gamma``): t_df(1 − gamma) spread / √n < estimate, ``df`` the
    spread's degrees of freedom where it comes from another record (None: the pilot's own, n − 1); None past CAP."""
    return smallest(lambda n: stats.t.isf(gamma, n - 1 if df is None else df) * spread / math.sqrt(n) < estimate, 2,
                    CAP)


def bounded(e, gamma):
    """(an effect's least favourable plug-ins {"a", "spread", "decay"} within its pilot's (1 − ``gamma``) confidence
    region per test, None) or (None, why the region reaches an effect that no count powers). Its t-test's power rises
    with a / spread: a's lower bound a − t_m(1 − γ/2) spread / √n over the upper bound on its spread
    (`upper_spread` at γ/2; Bonferroni), n the seeds behind a and the law curve, m the df of the spread and Σ
    (``sigma_df``). Its decay test is powered as a function of the decayed row's per-seed distance d to its null set
    (`decay_power`). Each of its G `directions`' gaps (`gap`) lies within ĝ ± t_m(1 − γ/(4G)) sd / √n (sd
    `curve_spread`, the delta method; the directions fixed at the pilot's), all of them with probability about 1 − γ/2.
    If the wedge has an interior and both facets' upper ends are ≤ 0, the region lies in K: the decay is unpowered
    (``e["decay_unpowered"]``). If every outer gap's lower end is > 0, d is at least the smallest, and at the true Σ_z
    at least √(χ²_{m − k + 1}(γ/2) / m) of that with probability 1 − γ/2 (k per `directions`: Z's dimension for the
    exact law's S-dependent direction, 1 for a mix's, fixed by the seed means): the row is powered at μ
    shrunk toward 0 to that bound (d(sμ) = s d(μ)) with Σ_z scaled by the second. Otherwise the region straddles K's
    boundary: no bound, and the pilot size whose estimates would resolve it. Approximations: the delta method; power
    as a function of the distance to K ∪ −K alone, which is exact for K = {0} only (for a cone the shrunk μ is one
    alternative at that distance, not the least favourable). Which rows are gated is read from the pilot."""
    fit = e["fit"]
    name = f"{e['arm']} {e['quantity']} {e['tensor']}"
    n, m = fit["df"] + 1, fit["sigma_df"]
    quantile = stats.t.isf(gamma / 2, m)
    other = None if m == n - 1 else m       # Σ and the spreads from another record: their df stays at a larger pilot
    a = e["a"] - quantile * e["spread"] / math.sqrt(n)
    if a <= 0:
        return None, (f"{name}: a's lower confidence bound {a:.3g} is not positive (a {e['a']:.3g}, spread "
                      f"{e['spread']:.3g}): a pilot of {pilot_needed(e['a'], e['spread'], gamma / 2, other)} seeds "
                      "bounds it")
    found = {"a": a, "spread": upper_spread(e["spread"], m, gamma / 2), "decay": None}
    facets, interior, outer, k = directions(fit)
    gap_gamma = gamma / (4 * (len(facets) + len(outer)))       # each gap's two tails: γ/2 over them all
    estimates = {}
    for kind, functionals in (("facet", facets), ("outer", outer)):
        estimates[kind] = []
        for c in functionals:
            sd = curve_spread(lambda relative, c=c: gap(c, fit, relative), fit)
            estimates[kind].append((gap(c, fit), sd, stats.t.isf(gap_gamma, m) * sd / math.sqrt(n)))
    e["decay_unpowered"] = interior and all(g + h <= 0 for g, _, h in estimates["facet"])
    if e["decay_unpowered"]:
        return found, None
    low = min(g - h for g, _, h in estimates["outer"])
    if low <= 0:
        if all(g > 0 for g, _, _ in estimates["outer"]):
            binding, needed = min(g for g, _, _ in estimates["outer"]), [
                pilot_needed(g, sd, gap_gamma, other) for g, sd, _ in estimates["outer"]]
        else:       # inside: every facet's gap must clear 0
            binding = max(g for g, _, _ in estimates["facet"] or estimates["outer"])
            needed = ([pilot_needed(-g, sd, gap_gamma, other) for g, sd, _ in estimates["facet"]]
                      if interior and binding < 0 else [None])
        needed = None if None in needed else max(needed)
        return None, (f"{name}: the decayed row's confidence region straddles its null set's boundary (binding gap "
                      f"{binding:.3g} per seed): " + (
                          "no pilot size resolves it" if needed is None else f"a pilot of {needed} seeds resolves it"))
    generators, mu, cov, mapping = decayed(fit)
    shrink = low / math.sqrt(two_cone_distance(mu, cov, generators))
    found["decay"] = (generators, shrink * mu, cov * m / stats.chi2.ppf(gamma / 2, m - k + 1), mapping)
    return found, None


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
    chi^2_{seeds-1} / (seeds - 1) / seeds (the pilot's spread plugged in, normality the approximation)."""
    df = seeds - 1
    k = stats.t.ppf(1 - level / (1 if one_sided else 2), df)
    return 1.0 if spread == 0 else float(stats.chi2.cdf(df * seeds * (tolerance / (k * spread)) ** 2, df))


def bounded_effects(rows, confidence=CONFIDENCE):
    """`seed_count`'s plug-ins: (the low-side effects of the pilot's ``rows``, each with its ``bound`` (`bounded`; the
    estimates where ``confidence`` is None); the slope checks with their spreads (`upper_spread` under ``confidence``);
    the reasons the pilot cannot support a count)."""
    reasons = [f"{row['arm']} {row['quantity']} {row['tensor']}: undetermined: {row['undetermined']}"
               for row in rows if row["undetermined"] and not row["reported"]]
    fits = [(row, fit) for row in rows for fit in row["low_side"]]
    effects = [{"arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "law": fit["law"],
                "a": fit["a"], "spread": fit["se"] * math.sqrt(fit["df"] + 1), "fit": fit,
                "scale": {"mean": fit["mean"]}, "fails_in_pilot": not row["slope_holds"] or fit["D2_rejects"]}
               for row, fit in fits]
    reasons += [f"{e['arm']} {e['quantity']} {e['tensor']}: a = {e['a']:.4g}, spread {e['spread']:.4g}"
                for e in effects if not (e["a"] > 0 and 0 < e["spread"] < math.inf and e["a"] < math.inf)]
    for e in effects:
        name = f"{e['arm']} {e['quantity']} {e['tensor']}"
        found = decayed(e["fit"])
        if found is None:
            reasons.append(f"{name}: its law curve times n^-{DECAY} is not positive and finite")
            continue
        generators, mu, cov, mapping = found
        if np.linalg.eigvalsh(cov)[0] <= len(mapping) * np.finfo(float).eps * np.trace(cov):
            reasons.append(f"{name}: the pilot's covariance is singular on the lack-of-fit coordinates")
            continue
        e["decay_unpowered"] = in_null(found)
        e["decay_distance"] = 0.0 if e["decay_unpowered"] else float(two_cone_distance(mu, cov, generators))
    slopes = [slope_check(row) for row in rows if row["slope"] is not None]
    if reasons or not (fits or slopes):
        return effects, [], reasons or ["the pilot has neither a low-side fit nor a slope check"]
    for e in effects:
        if confidence is None:
            e["bound"] = {"a": e["a"], "spread": e["spread"],
                          "decay": None if e["decay_unpowered"] else decayed(e["fit"])}
            continue
        e["bound"], why = bounded(e, 1 - confidence)
        if why:
            reasons.append(why)
    if reasons:
        return effects, [], reasons
    spreads = [(c, c.se * math.sqrt(c.seeds)) for c in slopes]
    if confidence is not None:
        spreads = [(c, upper_spread(spread, c.seeds - 1, 1 - confidence)) for c, spread in spreads]
    return effects, spreads, reasons


def seed_count(rows, level, draws=DRAWS, confidence=CONFIDENCE):
    """(the seed count at which every low-side fit of the pilot's ``rows`` (`coord.criteria`, judged) reaches POWER at
    ``level`` in its t-test (`power`) and against a decay of n^-DECAY (`decay_power`, the gate's certified rejection
    over ``draws`` draws, a lower bound for a mix), and every slope check's margin (`coord.slope_check`) is within
    SLOPE_TOLERANCE with power POWER (`margin_power`), an `estimate` up to CAP of the smallest of these powers; each
    fit's a, spread and powers. None, with the reasons, where the pilot cannot support it). Each test is powered at its plug-ins' least favourable end within the pilot's
    (1 − ``confidence``) region (`bounded`; a slope's spread at its `upper_spread`), so the count is an upper
    confidence bound on the count the true values need: the true count is the binding test's, whose region covers its
    true values with probability ≥ ``confidence`` (no Bonferroni across tests; to `bounded`'s approximations).
    ``confidence`` None: the pilot's estimates plugged in. The band and se are those of the smallest power as one
    simulated curve (every row shares the draws), not of per-row crossings. A pilot row undetermined other than as
    reported, with a <= 0 or a non-finite a or spread, whose law curve is not positive (`decayed`) or whose
    covariance is singular on the lack-of-fit residuals (Σ_z) leaves the count undetermined, as does a confidence
    region reaching an effect no count powers or a count beyond CAP. Each lack-of-fit test is the gate's at ``level``
    (`coord.lack_of_fit`, normalised by the pilot's mean). A row whose decayed mean μ lies in its null set, where the
    test holds its level at every count, cannot be shown free of a slow decay: it keeps its tests but sets no decay
    power (``decay_unpowered``); under the bound only where μ's whole confidence region lies in K (`bounded`), under
    the plug-in where μ̂ does (`in_null`). Each effect records the gate's normaliser (``scale``) and whether its row
    failed in the pilot (the slope check, the lack-of-fit test)."""
    effects, spreads, reasons = bounded_effects(rows, confidence)
    if reasons:
        return None, reasons

    def powers(e, seeds):
        b = e["bound"]
        return power(b["a"], b["spread"], seeds, level), (math.nan if b["decay"] is None
                                                          else decay_power(b["decay"], e["fit"], seeds, level, draws))

    def lowest(seeds):
        return min([x for e in effects for x in powers(e, seeds) if not math.isnan(x)]
                   + [margin_power(spread, seeds, level, c.side is not None, SLOPE_TOLERANCE) for c, spread in spreads])

    start = max([2] + [len(e["fit"]["centre"]) + 1 for e in effects])     # S_z invertible: more seeds than Z's dims
    count = estimate(lowest, POWER, draws, start, CAP)
    if count is None:
        return None, [f"the powers do not reach {POWER} by {CAP} seeds"]
    seeds = count["n"]
    for e in effects:
        e["power"], decay = powers(e, seeds)
        e["decay_power"] = None if e["decay_unpowered"] else decay
        e["power_below"] = (min(x for x in powers(e, seeds - 1) if not math.isnan(x)) if seeds > start else None)
        generators, mu, cov, _ = e["bound"]["decay"] or (None,) * 4
        e["bound"] = {"a": e["bound"]["a"], "spread": e["bound"]["spread"], "decay_distance": (
            None if mu is None else float(two_cone_distance(mu, cov, generators)))}
        del e["fit"]
    return {**count, "confidence": confidence, "slope_spreads": [spread for _, spread in spreads]}, effects


def at_pilot(rows, n):
    """``rows`` with their estimates read as from a pilot of ``n`` seeds: each per-seed spread kept (a's, a slope's) and
    its standard error that spread over √n; each fit's df n − 1, Σ's too where it is the pilot's own (not another
    record's, `seed_options.plug_in`)."""
    return [{**row, "slope": row["slope"] and {**row["slope"], "seeds": n,
                                               "se": row["slope"]["se"] * math.sqrt(row["slope"]["seeds"] / n)},
             "low_side": [{**fit, "df": n - 1, "sigma_df": n - 1 if fit["sigma_df"] == fit["df"] else fit["sigma_df"],
                           "se": fit["se"] * math.sqrt((fit["df"] + 1) / n)} for fit in row["low_side"]]}
            for row in rows]


def expected_count(rows, level, n, draws=DRAWS):
    """The count a pilot of ``n`` seeds is expected to give: `seed_count`'s bound on ``rows``' estimates read at that
    size (`at_pilot`)."""
    return seed_count(at_pilot(rows, n), level, draws)


def pilot_size(rows, level, start, step=2 ** 0.25, draws=DRAWS):
    """The rows' pilot size n ≥ ``start`` minimising the seeds measured, n + its `expected_count` at ``level``:
    {"n", "count": its count (`estimate`), "first": the smallest n whose every confidence region is resolved
    (`bounded_effects` gives no reason; exact, as each region shrinks with n), "grid", "totals": {n: n + its count, None
    where it has none} at every size evaluated}; None where no size ≤ CAP gives a count. The scan: a geometric grid by
    ``step`` from "first" until n alone reaches the best total, a ternary search for the least total over the integers
    between the best grid point's neighbours, then bisection for the smallest size reaching it; n the smallest size of
    the least total evaluated. Guaranteed: a total no larger than the grid's least; where the total is unimodal on the
    bracket, its smallest minimiser. Not guaranteed: unimodality, so a lower total between other grid points is not
    excluded. Every count shares `decay_power`'s draws (common random numbers), so totals differ by the pilot size, not
    by the draws; each count's Monte Carlo band is reported, not propagated into the choice."""
    first = smallest(lambda n: not bounded_effects(at_pilot(rows, n))[2], start, CAP)
    if first is None:
        return None
    counts = {}

    def total(n):
        if n not in counts:
            counts[n] = expected_count(rows, level, n, draws)[0]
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
    return {"n": n, "count": counts[n], "first": first, "grid": grid[:-1],
            "totals": {m: None if c is None else m + c["n"] for m, c in sorted(counts.items())}}


def conformance_count(record, level, confidence=CONFIDENCE):
    """(the smallest seed count >= the pilot's at which every check of the pilot's module_conformance ``record``
    (`coord.conformance_record`) reaches POWER at ``level`` (`margin_power`), each check with its pilot slope, spread
    and power; None, with the reasons, where the pilot cannot support one: a measurement error, no checks, or a check
    without a finite standard error). Each spread is its `upper_spread` at (1 − ``confidence``) (``confidence`` None:
    the pilot's): an upper confidence bound on the count as in `seed_count`. A check with no seed variation (standard
    error 0: one the seed cannot move, e.g. the loss input's gradient under `validate`'s linear loss) has margin 0 at
    every count, as `validate.gate` reads it."""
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
    if confidence is not None:
        spreads = [upper_spread(spread, c["seeds"] - 1, 1 - confidence) for c, spread in zip(checks, spreads)]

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
        found, effects = seed_count(pilot["criteria"], level)
        plug_in = seed_count(pilot["criteria"], level, confidence=None)[0]
        plug_in = plug_in and plug_in["n"]
        plug_in_conformance = None if record is None else conformance_count(record, level, None)[0]
    conformance, checks = None, []      # None: no count, or the pilot skipped module_conformance
    if found is not None and record is not None:
        conformance, checks = conformance_count(record, level)
        if conformance is None:
            found, effects = None, checks
    seeds = None if found is None else found["n"]
    count = {"arch": pilot["arch"], "widths": pilot["widths"], "steps": pilot["steps"], "pilot": str(args.pilot),
             "device": pilot.get("device"), "seeds": seeds, "conformance_seeds": conformance, "confidence": CONFIDENCE,
             "plug_in_seeds": plug_in, "plug_in_conformance_seeds": plug_in_conformance,
             **({"reasons": effects} if found is None else {"search": found, "effects": effects, "conformance": checks})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(count, indent=2) + "\n")
    plugged = f"the pilot's estimates plugged in: {plug_in} seeds, conformance {plug_in_conformance}"
    if seeds is None:
        for reason in effects:
            print(f"pilot cannot support the power rule: {reason}")
        print(f"{pilot['arch']}: {plugged}")
        return 1
    print(f"{pilot['arch']}: pilot seeds {expected.start}..{expected.stop - 1}, widths {pilot['widths']}, level "
          f"{level:.2g} per test, power >= {POWER} at the least favourable end of each test's {CONFIDENCE} confidence "
          "region")
    for e in effects:
        below = "n/a" if e["power_below"] is None else f"{e['power_below']:.3f}"
        print(f"  {e['arm']:6s} {e['quantity']:7s} {e['tensor']:24s} a = {e['a']:.4g}, spread {e['spread']:.2g} "
              f"(a/spread {e['a'] / e['spread']:.2f}, bounded {e['bound']['a'] / e['bound']['spread']:.2f}): power "
              f"{e['power']:.3f}, against n^-{DECAY} "
              + ("not powered (its decayed row lies in the null set)" if e["decay_unpowered"]
                 else f"{e['decay_power']:.3f} (distance² {e['decay_distance']:.3g} per seed, bounded "
                      f"{e['bound']['decay_distance']:.3g})")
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
    print(f"{pilot['arch']}: Monte Carlo se {found['se']:.2g} at power {POWER} ({DRAWS} draws): the crossings of "
          f"{POWER} ∓ 2 se at {found['band']}, monotone near the count: {found['monotone']}")
    print(f"{pilot['arch']}: seed count {seeds} at widths {pilot['widths']}, {pilot['steps']} steps (an upper "
          f"{CONFIDENCE} confidence bound; {plugged})"
          + ("" if gpu else f" (pilot on {count['device']}: a CPU check count, refused for the gate)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
