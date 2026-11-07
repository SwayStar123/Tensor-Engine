"""Gate 1a.1's power rule: each model's seed count from its pilot run (`coord.py --pilot`), for `coord.py --count`. The
count records the pilot's device: one from a CPU pilot serves a CPU check only (coord refuses it for the gate)."""

import argparse
from functools import cache
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy import optimize, stats

from .coord import (DECAY, POWER, SLOPE_TOLERANCE, TOLERANCE, in_null, lack_of_fit_basis, lack_of_fit_threshold,
                    n_row_tests, null_distance, on_gpu, pilot_seeds, slope_check, test_level)

DRAWS = 4000    # `decay_power`'s Monte Carlo draws: se ≤ 0.0035 at POWER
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
    """(Q, μ, Σ_z) of a row on ``fit``'s pilot law (``fit["curve"]``, times ``relative`` per width) times n^-``decay``:
    Q `coord.lack_of_fit_basis` at that curve, μ = Qᵀ1 its per-seed lack-of-fit mean, Σ_z = QᵀΣQ with Σ the pilot's
    relative covariance (``fit["sigma"]``, multiplicative noise carried over to the decayed row: the approximation).
    None where the curve is not positive and finite at every width."""
    r = np.asarray(fit["ratios"], dtype=float)
    curve = np.asarray(fit["curve"], dtype=float) * relative * r ** (-decay * fit["power"])
    if not (np.isfinite(curve).all() and (curve > 0).all()):
        return None
    q = lack_of_fit_basis(fit["exponents"], r, curve)
    return q, q.sum(axis=0), q.T @ np.asarray(fit["sigma"], dtype=float) @ q


def decay_power(found, null, seeds, level, draws=DRAWS):
    """The probability that `coord.low_side`'s lack-of-fit test (D² past `coord.lack_of_fit_threshold`, null set
    ``null``) fails a row of lack-of-fit basis, mean and covariance ``found`` (Q, μ, Σ_z: `decayed`) at ``seeds``
    seeds, over ``draws`` draws of its exact law for Gaussian z: z̄ ~ N(μ, Σ_z / n), (n − 1) S ~ Wishart(Σ_z, n − 1)
    by Bartlett's decomposition. The normals and the uniforms behind its chi-squares are fixed, so draws are common
    random numbers across counts. The t-test on a may fire too, so detection is at least this."""
    q, mu, cov = found
    p = len(mu)
    rng = np.random.default_rng(0)
    centre, lower, uniform = (rng.standard_normal((draws, p)), np.tril(rng.standard_normal((draws, p, p)), -1),
                              rng.random((draws, p)))
    chol = np.linalg.cholesky(cov)
    bartlett = lower + np.sqrt(stats.chi2.ppf(uniform, seeds - 1 - np.arange(p)))[..., None] * np.eye(p)
    root = chol @ bartlett
    sample = root @ root.transpose(0, 2, 1) / (seeds - 1)
    d2 = null_distance(mu + centre @ chol.T / math.sqrt(seeds), sample, q, null, seeds)
    return float(np.mean(d2 > lack_of_fit_threshold(level, p, seeds)))


def distance(fit, relative=1.0):
    """The decayed row's (`decayed`) per-seed Mahalanobis distance to its null set, √(min over m in K of
    (μ − m)ᵀΣ_z⁻¹(μ − m))."""
    q, mu, cov = decayed(fit, relative=relative)
    return math.sqrt(null_distance(mu, cov, q, fit["null"], 1))


def distance_spread(fit, step=1e-6):
    """The per-seed standard deviation of `distance` over the pilot's law curve, by the delta method: the curve's
    relative error is the seed means' projected on the law's relative columns (the fit's least squares), B v with
    v ~ N(0, BᵀΣB) per seed, B an orthonormal basis of those columns; the gradient by central differences."""
    r = np.asarray(fit["ratios"], dtype=float)
    columns = np.stack([r ** x for x in fit["exponents"]], axis=1) / np.asarray(fit["curve"], dtype=float)[:, None]
    basis = np.linalg.qr(columns)[0]
    grad = np.array([(distance(fit, 1 + step * b) - distance(fit, 1 - step * b)) / (2 * step) for b in basis.T])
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
    (``sigma_df``). Its decay test's power is taken as a function of the per-seed distance d to K (`distance`; exact
    at K = {0}, an approximation for a box K): with the true curve, the pilot's Σ_z, d at least d − t_m(1 − γ/2)
    sd / √n (sd `distance_spread`, the delta method) with probability about 1 − γ/2, and at the true Σ_z at least
    √(χ²_{m − p + 1}(γ/2) / m) of that with probability 1 − γ/2 (gᵀΣ_z⁻¹g / gᵀS_z⁻¹g ~ χ²_{m − p + 1} / m for the
    fixed gap g from the true mean to its nearest point of K; Q held at the pilot's curve): the row is powered at
    μ shrunk toward 0 ∈ K to the first bound and Σ_z scaled by the second. A row whose decayed mean lies in K keeps
    "decay" None (unpowered, as plug-in). Which rows are gated and which decay tests are unpowered is read from the
    pilot, not bounded: a decay test the truth powers but the pilot flags unpowered drops out of the count (stated)."""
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
    if e["decay_unpowered"]:
        return found, None
    centre, sd = math.sqrt(e["decay_distance"]), distance_spread(fit)
    low = centre - quantile * sd / math.sqrt(n)
    if low <= 0:
        return None, (f"{name}: the decayed row's distance to its null set, {centre:.3g} per seed (sd {sd:.3g}), "
                      f"has a lower confidence bound {low:.3g} that is not positive: a pilot of "
                      f"{pilot_needed(centre, sd, gamma / 2, other)} seeds bounds it")
    q, mu, cov = decayed(fit)
    shrink = optimize.brentq(lambda s: math.sqrt(null_distance(s * mu, cov, q, fit["null"], 1)) - low, 0.0, 1.0)
    found["decay"] = (q, shrink * mu, cov * m / stats.chi2.ppf(gamma / 2, m - len(mu) + 1))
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


def seed_count(rows, level, draws=DRAWS, confidence=CONFIDENCE):
    """(the seed count at which every low-side fit of the pilot's ``rows`` (`coord.criteria`, judged) reaches POWER at
    ``level`` in its t-test (`power`) and against a decay of n^-DECAY (`decay_power`, over ``draws`` draws), and every
    slope check's margin (`coord.slope_check`) is within SLOPE_TOLERANCE with power POWER (`margin_power`), an
    `estimate` up to CAP of the smallest of these powers; each fit's a, spread and powers. None, with the reasons, where
    the pilot cannot support it). Each test is powered at its plug-ins' least favourable end within the pilot's
    (1 − ``confidence``) region (`bounded`; a slope's spread at its `upper_spread`), so the count is an upper
    confidence bound on the count the true values need: the true count is the binding test's, whose region covers its
    true values with probability ≥ ``confidence`` (no Bonferroni across tests; to `bounded`'s approximations).
    ``confidence`` None: the pilot's estimates plugged in. The band and se are those of the smallest power as one
    simulated curve (every row shares the draws), not of per-row crossings. A pilot row undetermined other than as
    reported, with a <= 0 or a non-finite a or spread, whose law curve is not positive (`decayed`) or whose
    covariance is singular on the lack-of-fit residuals (Σ_z) leaves the count undetermined, as does a confidence
    region reaching an effect no count powers or a count beyond CAP. A row whose decayed mean μ lies in the null set K
    (`coord.in_null`; μ = 0 included: its law carries the decay), where the test holds its level at every count,
    cannot be shown free of a slow decay: it keeps its tests but sets no decay power (``decay_unpowered``). Each effect
    records whether its row failed in the pilot (the slope check, the lack-of-fit test)."""
    reasons = [f"{row['arm']} {row['quantity']} {row['tensor']}: undetermined: {row['undetermined']}"
               for row in rows if row["undetermined"] and not row["reported"]]
    fits = [(row, fit) for row in rows for fit in row["low_side"]]
    effects = [{"arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "law": fit["law"],
                "a": fit["a"], "spread": fit["se"] * math.sqrt(fit["df"] + 1), "fit": fit,
                "fails_in_pilot": not row["slope_holds"] or fit["D2"] > fit["D2_threshold"]} for row, fit in fits]
    reasons += [f"{e['arm']} {e['quantity']} {e['tensor']}: a = {e['a']:.4g}, spread {e['spread']:.4g}"
                for e in effects if not (e["a"] > 0 and 0 < e["spread"] < math.inf and e["a"] < math.inf)]
    for e in effects:
        name = f"{e['arm']} {e['quantity']} {e['tensor']}"
        found = decayed(e["fit"])
        if found is None:
            reasons.append(f"{name}: its law curve times n^-{DECAY} is not positive and finite")
            continue
        q, mu, cov = found
        if np.linalg.eigvalsh(cov)[0] <= len(q) * np.finfo(float).eps * np.trace(cov):
            reasons.append(f"{name}: the pilot's covariance is singular on the lack-of-fit residuals")
            continue
        e["decay_unpowered"] = in_null(mu, q, e["fit"]["null"])
        e["decay_distance"] = 0.0 if e["decay_unpowered"] else float(null_distance(mu, cov, q, e["fit"]["null"], 1))
    slopes = [slope_check(row) for row in rows if row["slope"] is not None]
    if reasons or not (fits or slopes):
        return None, reasons or ["the pilot has neither a low-side fit nor a slope check"]
    for e in effects:
        if confidence is None:
            e["bound"] = {"a": e["a"], "spread": e["spread"],
                          "decay": None if e["decay_unpowered"] else decayed(e["fit"])}
            continue
        e["bound"], why = bounded(e, 1 - confidence)
        if why:
            reasons.append(why)
    if reasons:
        return None, reasons
    spreads = [(c, c.se * math.sqrt(c.seeds)) for c in slopes]
    if confidence is not None:
        spreads = [(c, upper_spread(spread, c.seeds - 1, 1 - confidence)) for c, spread in spreads]

    def powers(e, seeds):
        b = e["bound"]
        return power(b["a"], b["spread"], seeds, level), (math.nan if b["decay"] is None
                                                          else decay_power(b["decay"], e["fit"]["null"], seeds, level,
                                                                           draws))

    def lowest(seeds):
        return min([x for e in effects for x in powers(e, seeds) if not math.isnan(x)]
                   + [margin_power(spread, seeds, level, c.side is not None, SLOPE_TOLERANCE) for c, spread in spreads])

    start = max([2] + [e["fit"]["p"] + 1 for e in effects])       # Hotelling's T² needs more seeds than p
    count = estimate(lowest, POWER, draws, start, CAP)
    if count is None:
        return None, [f"the powers do not reach {POWER} by {CAP} seeds"]
    seeds = count["n"]
    for e in effects:
        e["power"], decay = powers(e, seeds)
        e["decay_power"] = None if e["decay_unpowered"] else decay
        e["power_below"] = (min(x for x in powers(e, seeds - 1) if not math.isnan(x)) if seeds > start else None)
        q, mu, cov = e["bound"]["decay"] or (None, None, None)
        e["bound"] = {"a": e["bound"]["a"], "spread": e["bound"]["spread"], "decay_distance": (
            None if mu is None else float(null_distance(mu, cov, q, e["fit"]["null"], 1)))}
        del e["fit"]
    return {**count, "confidence": confidence, "slope_spreads": [spread for _, spread in spreads]}, effects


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
    expected = list(pilot_seeds(len(pilot["widths"])))
    if not (pilot.get("kind") == "pilot" and pilot["seeds"] == expected):
        found, effects = None, [f"not a pilot run (coord.py --pilot, seeds {expected}): {pilot.get('kind')}, "
                                f"seeds {pilot['seeds']}"]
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
    print(f"{pilot['arch']}: pilot seeds {pilot['seeds']}, widths {pilot['widths']}, level "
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
