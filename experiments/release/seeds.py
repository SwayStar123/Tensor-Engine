"""Gate 1a.1's power rule: each model's seed count from its pilot run (`coord.py --pilot`), for `coord.py --count`. The
count records the pilot's device: one from a CPU pilot serves a CPU check only (coord refuses it for the gate)."""

import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

from .coord import (DECAY, PILOT_SEEDS, POWER, SLOPE_TOLERANCE, TOLERANCE, lack_of_fit_threshold, n_row_tests,
                    on_gpu, slope_check, test_level)


def power(a, spread, seeds, level):
    """The probability that the low-side t-test passes: the noncentral t's tail, the per-seed a normal (the
    approximation)."""
    df = seeds - 1
    return float(stats.nct.sf(stats.t.isf(level, df), df, math.sqrt(seeds) * a / spread))


def decay_shift(fit):
    """Per seed, the noncentrality |e|^2 / noise of the low-side lack-of-fit F (`coord.low_side`) on a row on its pilot
    law (``fit["curve"]``) times n^-DECAY: e the residual of that curve's shape off the law, noise the pilot's; 0 where
    the decay lies in the law's span. None where the law curve is not positive and finite at every width."""
    r = np.asarray(fit["ratios"])
    curve = np.asarray(fit["curve"])
    if not (np.isfinite(curve).all() and (curve > 0).all()):
        return None
    shape = r[:, None] ** np.array(fit["exponents"]) / (curve * r ** (-DECAY * fit["power"]))[:, None]
    e = 1 - shape @ np.linalg.lstsq(shape, np.ones(len(r)), rcond=None)[0]
    lost = float(e @ e) <= (len(r) * np.finfo(float).eps) ** 2      # the decay lies in the law's span, to rounding
    return 0.0 if lost else float(e @ e) / fit["noise"]


def decay_power(fit, seeds, level):
    """The probability that the low-side lack-of-fit F fails at ``seeds`` seeds a row on its pilot law times n^-DECAY:
    the noncentral F of noncentrality seeds `decay_shift` past `coord.lack_of_fit_threshold` at the null's seeds
    |b|^2 / noise (the pilot's law, noise and remainder plugged in, normality the approximation). The t-test on a may
    fire too, so detection is at least this."""
    df = fit["F_df"][0], (seeds - 1) * len(fit["ratios"])
    threshold = lack_of_fit_threshold(level, df, seeds * fit["remainder"] / fit["noise"])
    return float(stats.ncf.sf(threshold, *df, seeds * decay_shift(fit)))


def margin_power(spread, seeds, level, one_sided, tolerance):
    """The probability that a check's k se (k the Student-t quantile at ``level``, `Check.margin`) is within
    ``tolerance`` at ``seeds`` seeds, when the per-seed slope has standard deviation ``spread``: se^2 = spread^2
    chi^2_{seeds-1} / (seeds - 1) / seeds (the pilot's spread plugged in, normality the approximation)."""
    df = seeds - 1
    k = stats.t.ppf(1 - level / (1 if one_sided else 2), df)
    return 1.0 if spread == 0 else float(stats.chi2.cdf(df * seeds * (tolerance / (k * spread)) ** 2, df))


def seed_count(rows, level):
    """(the smallest seed count >= 2 at which every low-side fit of the pilot's ``rows`` (`coord.criteria`, judged)
    reaches POWER at ``level`` in its t-test (`power`) and against a decay of n^-DECAY (`decay_power`), and every slope
    check's margin (`coord.slope_check`) is within SLOPE_TOLERANCE with power POWER (`margin_power`), with each fit's
    a, spread and powers; None, with the reasons, where the pilot cannot support it). The effect and spread are the
    pilot's a and its per-seed standard deviation. A pilot row undetermined other than as reported, with a <= 0 or a
    non-finite a or spread, or whose law the decay cannot be told from (`decay_shift` not positive and finite) leaves
    the count undetermined. A row whose |e|^2 is within its stated remainder bound |b|^2 (`coord.mix_remainder`:
    both noncentralities grow with the seeds, so no count reaches POWER) cannot be shown free of a slow decay: it keeps
    its tests but sets no decay power (``decay_unpowered``, with both numbers). Each effect records whether its row
    failed in the pilot (the slope check, the lack-of-fit F)."""
    reasons = [f"{row['arm']} {row['quantity']} {row['tensor']}: undetermined: {row['undetermined']}"
               for row in rows if row["undetermined"] and not row["reported"]]
    fits = [(row, fit) for row in rows for fit in row["low_side"]]
    effects = [{"arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "law": fit["law"],
                "a": fit["a"], "spread": fit["se"] * math.sqrt(fit["df"] + 1), "fit": fit,
                "fails_in_pilot": not row["slope_holds"] or fit["F"] > fit["F_threshold"]} for row, fit in fits]
    reasons += [f"{e['arm']} {e['quantity']} {e['tensor']}: a = {e['a']:.4g}, spread {e['spread']:.4g}"
                for e in effects if not (e["a"] > 0 and 0 < e["spread"] < math.inf and e["a"] < math.inf)]
    reasons += [f"{e['arm']} {e['quantity']} {e['tensor']}: its law curve or n^-{DECAY} decay gives the lack-of-fit F "
                f"no shift ({shift}): the F cannot see the decay" for e in effects
                if not ((shift := decay_shift(e["fit"])) is not None and 0 < shift < math.inf)]
    slopes = [slope_check(row) for row in rows if row["slope"] is not None]
    if reasons or not (fits or slopes):
        return None, reasons or ["the pilot has neither a low-side fit nor a slope check"]
    for e in effects:
        seen = decay_shift(e["fit"]) * e["fit"]["noise"]
        e["decay_unpowered"] = ({"residual": seen, "bound": e["fit"]["remainder"]}
                                if seen <= e["fit"]["remainder"] else None)

    def powers(e, seeds):
        decay = math.nan if e["decay_unpowered"] else decay_power(e["fit"], seeds, level)
        return power(e["a"], e["spread"], seeds, level), decay

    def enough(seeds):
        return (all(p >= POWER for e in effects for p in powers(e, seeds) if not math.isnan(p))
                and all(margin_power(c.se * math.sqrt(c.seeds), seeds, level, c.side is not None, SLOPE_TOLERANCE)
                        >= POWER for c in slopes))

    high = 2    # power rises with the seed count at a > 0: double, then bisect to the smallest
    while not enough(high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    seeds = high
    for e in effects:
        e["power"], decay = powers(e, seeds)
        e["decay_power"] = None if e["decay_unpowered"] else decay
        e["power_below"] = min(p for p in powers(e, seeds - 1) if not math.isnan(p)) if seeds > 2 else None
        del e["fit"]
    return seeds, effects


def conformance_count(record, level):
    """(the smallest seed count >= the pilot's at which every check of the pilot's module_conformance ``record``
    (`coord.conformance_record`) reaches POWER at ``level`` (`margin_power`), each check with its pilot slope, spread
    and power; None, with the reasons, where the pilot cannot support one: a measurement error, no checks, or a check
    without a finite, positive standard error)."""
    checks = record["checks"]
    if record["error"] is not None:
        return None, [f"module_conformance: {record['error']}"]
    if not checks:
        return None, ["module_conformance: the pilot ran no checks"]
    reasons = [f"module_conformance {c['quantity']} {c['name']}: standard error {c['se']}"
               for c in checks if not math.isfinite(c["se"])]
    reasons += [f"module_conformance {c['quantity']} {c['name']}: no seed variation (standard error 0)"
                for c in checks if c["se"] == 0]
    if reasons:
        return None, reasons
    spreads = [c["se"] * math.sqrt(c["seeds"]) for c in checks]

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
    record = None
    if not (pilot.get("kind") == "pilot" and pilot["seeds"] == list(PILOT_SEEDS)):
        seeds, effects = None, [f"not a pilot run (coord.py --pilot, seeds {list(PILOT_SEEDS)}): {pilot.get('kind')}, "
                                f"seeds {pilot['seeds']}"]
    elif pilot["missing"] or not all(pilot["gated"].values()):
        seeds, effects = None, [f"gated rows missing from the pilot: {pilot['missing']}; gated {pilot['gated']}"]
    else:
        record = pilot["conformance"]
        level = test_level(n_row_tests(pilot["criteria"]) + (0 if record is None else record["tests"]))
        seeds, effects = seed_count(pilot["criteria"], level)
    conformance, checks = None, []      # None: no count, or the pilot skipped module_conformance
    if seeds is not None and record is not None:
        conformance, checks = conformance_count(record, level)
        if conformance is None:
            seeds, effects = None, checks
    count = {"arch": pilot["arch"], "widths": pilot["widths"], "steps": pilot["steps"], "pilot": str(args.pilot),
             "device": pilot.get("device"), "seeds": seeds, "conformance_seeds": conformance,
             **({"reasons": effects} if seeds is None else {"effects": effects, "conformance": checks})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(count, indent=2) + "\n")
    if seeds is None:
        for reason in effects:
            print(f"pilot cannot support the power rule: {reason}")
        return 1
    print(f"{pilot['arch']}: pilot seeds {pilot['seeds']}, widths {pilot['widths']}, level "
          f"{level:.2g} per test, power >= {POWER}")
    for e in effects:
        below = "n/a" if e["power_below"] is None else f"{e['power_below']:.3f}"
        print(f"  {e['arm']:6s} {e['quantity']:7s} {e['tensor']:24s} a = {e['a']:.4g}, spread {e['spread']:.2g} "
              f"(a/spread {e['a'] / e['spread']:.2f}): power {e['power']:.3f}, against n^-{DECAY} "
              + ("not powered (|e|^2 {residual:.3g} <= its stated remainder bound |b|^2 {bound:.3g})".format(
                  **e["decay_unpowered"]) if e["decay_unpowered"] else f"{e['decay_power']:.3f}")
              + f" at {seeds} seeds, {below} at {seeds - 1}"
              + ("; FAILS in the pilot (slope check or lack-of-fit F)" if e["fails_in_pilot"] else ""))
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
    print(f"{pilot['arch']}: seed count {seeds} at widths {pilot['widths']}, {pilot['steps']} steps"
          + ("" if gpu else f" (pilot on {count['device']}: a CPU check count, refused for the gate)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
