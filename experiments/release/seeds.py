"""Gate 1a.1's power rule: each model's seed count from its pilot run (`coord.py --pilot`), for `coord.py --count`. The
count records the pilot's device: one from a CPU pilot serves a CPU check only (coord refuses it for the gate)."""

import argparse
import json
import math
from pathlib import Path
from scipy import stats

from .coord import PILOT_SEEDS, POWER, SLOPE_TOLERANCE, fit_level, on_gpu, slope_level, slope_margin


def power(a, spread, seeds, level):
    """The probability that the low-side t-test (a's seed mean over its standard error >= the one-sided Student-t
    quantile at ``level``, seeds - 1 df) passes at ``seeds`` seeds, when the per-seed a is normal with mean ``a`` and
    standard deviation ``spread``: the noncentral t's tail (normality is the approximation)."""
    df = seeds - 1
    return float(stats.nct.sf(stats.t.isf(level, df), df, math.sqrt(seeds) * a / spread))


def seed_count(rows):
    """(the smallest seed count >= 2 at which every low-side fit of the pilot's ``rows`` (`coord.criteria`, judged)
    reaches POWER, with each fit's a and spread; None, with the reasons, where the pilot cannot support it). The effect
    and spread are the pilot's a and its per-seed standard deviation; the level is the gate's (`coord.fit_level`) over
    the pilot's fits, which are the gate's. A pilot row undetermined other than as reported, or with a <= 0 or a
    non-finite a or spread, leaves the count undetermined. Each effect records whether its row failed in the pilot
    on what more seeds do not fix (the slope check, the lack-of-fit F). The count also brings every slope check's margin
    (`coord.slope_margin`, the pilot's spread) within SLOPE_TOLERANCE: a wider one leaves the check underpowered."""
    reasons = [f"{row['arm']} {row['quantity']} {row['tensor']}: undetermined: {row['undetermined']}"
               for row in rows if row["undetermined"] and not row["reported"]]
    fits = [(row, fit) for row in rows for fit in row["low_side"]]
    effects = [{"arm": row["arm"], "quantity": row["quantity"], "tensor": row["tensor"], "law": fit["law"],
                "a": fit["a"], "spread": fit["se"] * math.sqrt(fit["df"] + 1),
                "fails_regardless": not row["slope_holds"] or fit["F"] > fit["F_threshold"]} for row, fit in fits]
    reasons += [f"{e['arm']} {e['quantity']} {e['tensor']}: a = {e['a']:.4g}, spread {e['spread']:.4g}"
                for e in effects if not (e["a"] > 0 and 0 < e["spread"] < math.inf and e["a"] < math.inf)]
    if reasons or not fits:
        return None, reasons or ["the pilot has no low-side fit"]
    level = fit_level(len(fits))
    slopes = [row for row in rows if row["slope_se"] is not None]
    slope = slope_level(len(slopes))

    def enough(seeds):
        return (min(power(e["a"], e["spread"], seeds, level) for e in effects) >= POWER
                and all(slope_margin(row, slope, seeds) <= SLOPE_TOLERANCE for row in slopes))

    high = 2    # power rises with the seed count at a > 0: double, then bisect to the smallest
    while not enough(high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    seeds = high
    for e in effects:
        e["power"] = power(e["a"], e["spread"], seeds, level)
        e["power_below"] = power(e["a"], e["spread"], seeds - 1, level) if seeds > 2 else None
    return seeds, effects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path, help="a coord.py --pilot JSON")
    parser.add_argument("--out", type=Path, required=True, help="the count for coord.py --count, or why there is none")
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    if not (pilot.get("kind") == "pilot" and pilot["seeds"] == list(PILOT_SEEDS)):
        seeds, effects = None, [f"not a pilot run (coord.py --pilot, seeds {list(PILOT_SEEDS)}): {pilot.get('kind')}, "
                                f"seeds {pilot['seeds']}"]
    elif pilot["missing"] or not all(pilot["gated"].values()):
        seeds, effects = None, [f"gated rows missing from the pilot: {pilot['missing']}; gated {pilot['gated']}"]
    else:
        seeds, effects = seed_count(pilot["criteria"])
    count = {"arch": pilot["arch"], "widths": pilot["widths"], "steps": pilot["steps"], "pilot": str(args.pilot),
             "device": pilot.get("device"), "seeds": seeds,
             **({"reasons": effects} if seeds is None else {"effects": effects})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(count, indent=2) + "\n")
    if seeds is None:
        for reason in effects:
            print(f"pilot cannot support the power rule: {reason}")
        return 1
    print(f"{pilot['arch']}: pilot seeds {pilot['seeds']}, widths {pilot['widths']}, level "
          f"{fit_level(len(effects)):.2g} per fit, power >= {POWER}")
    for e in effects:
        below = "n/a" if e["power_below"] is None else f"{e['power_below']:.3f}"
        print(f"  {e['arm']:6s} {e['quantity']:7s} {e['tensor']:24s} a = {e['a']:.4g}, spread {e['spread']:.2g} "
              f"(a/spread {e['a'] / e['spread']:.2f}): power {e['power']:.3f} at {seeds} seeds, {below} at "
              f"{seeds - 1}" + ("; FAILS in the pilot at any seed count (slope check or lack-of-fit F)"
                                if e["fails_regardless"] else ""))
    gpu = count["device"] is not None and on_gpu(count["device"])
    print(f"{pilot['arch']}: seed count {seeds} at widths {pilot['widths']}, {pilot['steps']} steps"
          + ("" if gpu else f" (pilot on {count['device']}: a CPU check count, refused for the gate)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
