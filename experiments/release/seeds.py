"""Gate 1a.1's planner: per model, the registered looks' n0 and cap (`coord.LOOKS`) and the expected seeds, from its
selector pilot (`coord.py --selector`). Cost only: no level of the gate depends on it.

The rule, at the pilot's point estimates. P_k = max(0, 1 − Σ_i (1 − p_i)), the union bound on the probability that, at
look k's size and levels, every pass-class test rejects and every margin is within its allowance, from each test's
p_i: each row's two decay bounds and each fit's t-test, a noncentral t (`power`); a fit's decay exclusion, for an exact
law the noncentral F(p, n − p, nλ) at λ = μᵀΣ⁻¹μ of its decayed coordinates, for a mix P(t_{n−1}(√n g) > √q) with g² the
numerical two-cone distance of their mean per seed and q the p = 1 threshold (`fit_powers`: the power along the best
fixed direction, an approximation of the shipped certified test's); each slope's and module_conformance check's margin
(`margin_power`; conformance not planned where the pilot skipped it). n0 is the least n, from the least identifiable
count, with P_0 ≥ ½. The cap is the look CAP_STEPS √2-steps past the first look with P_k ≥ POWER. The expected seeds
are Σ_k n_k (Q_k − Q_{k−1}) + n_K (1 − Q_K), Q_k = max_{j ≤ k} P_j read as the probability of having
passed by look k (a correct engine: no fail stops)."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy import integrate, stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine.validate import t_isf, t_ppf

from .coord import (SELECTOR_FIRST_SEED, SLOPE_TOLERANCE, TOLERANCE, cone_generators, lack_of_fit_threshold,
                    look_schedule, n_row_tests, pass_level, selector_seeds, test_level, two_cone_distance)

POWER = 0.95    # the planned P_k CAP_STEPS looks before the cap
CAP_STEPS = 4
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


def ncf_sf(f, p, m, nc):
    """P(F > f), F noncentral F(p, m, nc): scipy's, its quadrature over the denominator's χ²_m where scipy's is not
    finite."""
    found = float(stats.f.sf(f, p, m) if nc == 0 else stats.ncf.sf(f, p, m, nc))
    if math.isfinite(found):
        return found
    return integrate.quad(lambda u: stats.ncx2.sf(f * p * stats.chi2.ppf(u, m) / m, p, nc), 0, 1, limit=500)[0]


def power(a, spread, seeds, level):
    """The probability that a one-sided t-test rejects a ≤ 0 (a fit's leading coefficient, a row's decay bound): the
    noncentral t's tail at the standardized effect a / ``spread`` (exact for Gaussian seeds: each seed's a is a fixed
    linear map of its y, `coord.low_side`, `coord.decay_contrast`)."""
    df = seeds - 1
    return 1 - nct_cdf(t_isf(level, df), df, math.sqrt(seeds) * a / spread)


def margin_power(spread, seeds, level, one_sided, tolerance):
    """The probability that a check's k se (k the Student-t quantile at ``level``, `Check.margin`) is within
    ``tolerance`` at ``seeds`` seeds, when the per-seed slope has standard deviation ``spread``: se^2 = spread^2
    chi^2_{seeds-1} / (seeds - 1) / seeds (normality the approximation)."""
    df = seeds - 1
    k = t_ppf(1 - level / (1 if one_sided else 2), df)
    return 1.0 if spread == 0 else float(stats.chi2.cdf(df * seeds * (tolerance / (k * spread)) ** 2, df))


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


def decay_noncentrality(fit):
    """The decay exclusion's noncentrality per seed at the pilot's estimates of a low-side ``fit`` (`coord.law_fit`'s):
    an exact law's λ = μᵀΣ⁻¹μ of its decayed coordinates, a mix's g², their mean's numerical two-cone distance."""
    decayed = fit["decayed"]
    centre, cov = np.asarray(decayed["centre"], dtype=float), np.asarray(decayed["cov"], dtype=float)
    if "mix" not in decayed:
        return float(centre @ np.linalg.solve(cov, centre))
    return float(two_cone_distance(centre, cov, cone_generators(decayed, decayed["map"])))


def fit_powers(fit, n, level):
    """[the t-test's power, the decay exclusion's] of a low-side ``fit`` at ``n`` seeds and ``level``, at the pilot's
    estimates (the module's rule, `decay_noncentrality`)."""
    t = power(fit["a"], fit["se"] * math.sqrt(fit["df"] + 1), n, level)
    found = decay_noncentrality(fit)
    if "mix" not in fit:
        p = fit["decayed"]["p"]
        return [t, ncf_sf(float(stats.f.isf(level, p, n - p)), p, n - p, n * found)]
    return [t, 1 - nct_cdf(math.sqrt(lack_of_fit_threshold(level, 1, n)), n - 1, math.sqrt(n * found))]


def look_power(rows, record, n, look):
    """P_k (the module's rule) of the pilot's gated ``rows`` and module_conformance ``record`` (None: not planned) at
    ``n`` seeds and look ``look``'s levels."""
    fail = test_level(n_row_tests(rows) + (0 if record is None else record["tests"]), look)
    misses = [1 - p for row in rows for fit in row["low_side"] for p in fit_powers(fit, n, pass_level(look))]
    misses += [1 - power(bound["mean"], bound["se"] * math.sqrt(bound["df"] + 1), n, pass_level(look))
               for row in rows for bound in row["decay_bounds"].values()]
    misses += [1 - margin_power(row["slope"]["se"] * math.sqrt(row["slope"]["seeds"]), n, fail,
                                row["direction"] is not None, SLOPE_TOLERANCE) for row in rows]
    misses += [1 - margin_power(c["se"] * math.sqrt(c["seeds"]), n, fail, c["one_sided"], TOLERANCE)
               for c in ([] if record is None else record["checks"])]
    return max(0.0, 1 - sum(misses))


def plan(pilot):
    """{"n0", "cap", "looks", "powers": P_k per look, "expected", "conformance": whether planned} of a selector
    ``pilot`` (the module's rule), or why it supports no plan (a string)."""
    expected = selector_seeds(len(pilot["widths"]))
    if not (pilot.get("kind") == "selector" and pilot["seeds"] == list(expected)):
        return (f"not a selector pilot (coord.py --selector, seeds {expected.start}..{expected.stop - 1}): "
                f"{pilot.get('kind')}, {len(pilot['seeds'])} seeds from {pilot['seeds'][:1]}")
    if pilot["missing"] or not all(pilot["gated"].values()):
        return f"gated rows missing from the pilot: {pilot['missing']}; gated {pilot['gated']}"
    rows = [row for row in pilot["criteria"] if not row["reported"]]
    undetermined = [f"{row['arm']} {row['design']} {row['quantity']} {row['tensor']}: {row['undetermined']}"
                    for row in rows if row["undetermined"]]
    if undetermined:
        return "undetermined rows fail the gate: " + "; ".join(undetermined)
    unbounded = [f"{row['arm']} {row['design']} {row['quantity']} {row['tensor']}" for row in rows
                 if row["decay_bounds"] is None]
    if unbounded:      # `coord.decay_contrast`: fewer than two seeds, or an RMS zero or not finite; such a row never passes
        return "rows without a decay bound never pass: " + "; ".join(unbounded)
    record = pilot["conformance"]
    if record is not None and (record["error"] or not record["checks"]):
        return f"module_conformance: {record['error'] or 'the pilot ran no checks'}"
    least = max([2, *(len(found["centre"]) + 1 for row in rows for fit in row["low_side"]
                      for found in (fit, fit["decayed"]))])
    n0 = smallest(lambda n: look_power(rows, record, n, 0) >= 0.5, least, SELECTOR_FIRST_SEED - 1)
    if n0 is None:
        return f"P_0 stays below 1/2 up to {SELECTOR_FIRST_SEED - 1} seeds"
    looks = look_schedule(n0, SELECTOR_FIRST_SEED - 1)
    first = next((k for k, n in enumerate(looks) if look_power(rows, record, n, k) >= POWER), None)
    if first is None or first + CAP_STEPS >= len(looks):
        return f"no cap below the selector's seeds: P_k first reaches {POWER} at look {first} of {len(looks)}"
    looks = looks[:first + CAP_STEPS + 1]
    powers = [look_power(rows, record, n, k) for k, n in enumerate(looks)]
    passed = np.maximum.accumulate(powers)
    return {"n0": n0, "cap": looks[-1], "looks": looks, "powers": powers, "conformance": record is not None,
            "expected": float(np.dot(looks, np.diff(passed, prepend=0.0)) + looks[-1] * (1 - passed[-1]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilots", type=Path, nargs="+", help="selector pilots (coord.py --selector), one per model")
    args = parser.parse_args()
    planned = True
    for path in args.pilots:
        pilot = json.loads(path.read_text())
        found = plan(pilot)
        if isinstance(found, str):
            print(f"{pilot['arch']}: no plan: {found}")
            planned = False
            continue
        print(f"{pilot['arch']}: n0 {found['n0']}, cap {found['cap']}, looks {found['looks']}, expected seeds "
              f"{found['expected']:.1f}"
              + ("" if found["conformance"] else " (module_conformance not planned: the pilot skipped it)"))
        for k, (n, p) in enumerate(zip(found["looks"], found["powers"])):
            print(f"  look {k}: {n} seeds, planned P_k {p:.3f}")
    return int(not planned)


if __name__ == "__main__":
    raise SystemExit(main())
