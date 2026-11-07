"""Gate 1a.1's seed-count options (PROTOCOL change log 2026-11-07, seed-count options) from a pilot, re-judged with this
checkout's `coord.criteria`: the count `seeds.seed_count` derives under (b) a fraction of ERROR_RATE to the rows' tests,
slope checks and low-side fits (`coord.n_row_tests`; the rest to module_conformance) and (c) the seed-noise variance scaled, beside the registered split; option (a), a
sixth width, is a pilot at those widths. Optionally Σ and the spread of a from a better-determined record (a
`coupled_widths` record's design, same law and effect)."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .arms import predicted
from .coord import (ARCHS, ARMS, ERROR_RATE, SLOPE_TOLERANCE, _config, criteria, judge_at, n_row_tests, slope_check,
                    test_level)
from .seeds import POWER, conformance_count, margin_power, seed_count

SPLITS = (1.0, 0.9, 0.5)    # (b): the rows' tests' share of ERROR_RATE (1.0: the registered split of one family)
NOISE = (1.0, 0.25, 0.5)    # (c): the seed-noise variance factor


def rejudge(pilot):
    """The pilot's rows by `coord.criteria` on its recorded RMS (fresh derivations; not judged)."""
    widths, rows = pilot["widths"], []
    for arm in ARMS:
        args = SimpleNamespace(steps=pilot["steps"], log2_lr=-8 if arm == "engine" else -10)
        _, derivation = predicted(_config(args, pilot["arch"], arm, widths[0], 1, widths))
        old = [row for row in pilot["criteria"] if row["arm"] == arm]
        rms = {w: {(row["quantity"], row["tensor"]): row["rms"][str(w)] for row in old} for w in widths}
        rows += criteria(arm, derivation, widths, rms, pilot["steps"])
    return rows


def plug_in(rows, record, design):
    """``rows`` with each fit's relative covariance and spread of a (its se at the pilot's df) from the same row's fit
    in ``record``'s ``design``; its law curve and a kept."""
    found = {(r["arm"], r["quantity"], r["tensor"]): r for r in record["designs"][design]["criteria"]}
    out = []
    for row in rows:
        fits = []
        for fit, other in zip(row["low_side"], found[row["arm"], row["quantity"], row["tensor"]]["low_side"], strict=True):
            spread = other["se"] * math.sqrt(other["df"] + 1)
            fits.append({**fit, "sigma": other["sigma"], "se": spread / math.sqrt(fit["df"] + 1)})
        out.append({**row, "low_side": fits})
    return out


def option(rows, conformance, split, noise):
    """{"count", "binding", "conformance"} at the rows' share ``split`` of ERROR_RATE and noise variance factor ``noise``
    (Σ, the spread of a and the slopes' and conformance checks' standard errors scaled): the rows judged
    (`coord.judge_at`) and `seeds.seed_count` at the rows' level over their tests, `seeds.conformance_count` at the
    rest over the checks (``conformance``: a pilot's record or None); ``binding``: the fit or slope check with the
    smallest power at the count."""
    scaled = [{**row, "slope": row["slope"] and {**row["slope"], "se": row["slope"]["se"] * math.sqrt(noise)},
               "low_side": [{**fit, "sigma": (noise * np.asarray(fit["sigma"])).tolist(),
                             "se": fit["se"] * math.sqrt(noise)} for fit in row["low_side"]]} for row in rows]
    tests = 0 if conformance is None else conformance["tests"]
    row_tests = n_row_tests(scaled)
    whole = ERROR_RATE / len(ARCHS)
    level = test_level(row_tests + tests) if split == 1.0 else split * whole / row_tests
    judge_at(scaled, level)
    count, effects = seed_count(scaled, level)
    if count is None:
        return {"level": level, "count": None, "reasons": effects}
    n = count["n"]
    powers = [(min(e["power"], 1.0 if e["decay_power"] is None else e["decay_power"]),
               f"{e['arm']} {e['quantity']} {e['tensor']}", e["decay_distance"]) for e in effects]
    for row in scaled:
        if row["slope"] is not None:
            c = slope_check(row)
            powers.append((margin_power(c.se * math.sqrt(c.seeds), n, level, c.side is not None, SLOPE_TOLERANCE),
                           f"{row['arm']} {c.quantity} {c.name} slope", None))
    binding = min(powers, key=lambda found: found[0])
    checks = None
    if conformance is not None:
        record = {**conformance, "checks": [{**c, "se": c["se"] * math.sqrt(noise)} for c in conformance["checks"]]}
        checks = conformance_count(record, level if split == 1.0 else (1 - split) * whole / tests)[0]
    return {"level": level, "count": count, "binding": binding[1], "decay_distance": binding[2], "conformance": checks}


def options(rows, conformance):
    """`option` at every (b) split with the registered noise and every (c) factor with the registered split."""
    return {f"split {split:g}, noise x{noise:g}": option(rows, conformance, split, noise)
            for split, noise in [*((s, 1.0) for s in SPLITS), *((1.0, v) for v in NOISE[1:])]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path, help="a coord.py --pilot JSON")
    parser.add_argument("--conformance-from", type=Path, help="take module_conformance's record from this pilot (one "
                        "run with --skip-conformance has none)")
    parser.add_argument("--sigma-from", type=Path, help="a coupled_widths record: Σ and the spread of a from it")
    parser.add_argument("--design", default="registered")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    rows = rejudge(pilot)
    if args.sigma_from:
        rows = plug_in(rows, json.loads(args.sigma_from.read_text()), args.design)
    conformance = (json.loads(args.conformance_from.read_text()) if args.conformance_from else pilot)["conformance"]
    found = options(rows, conformance)
    args.out.write_text(json.dumps(found, indent=1) + "\n")
    for name, f in found.items():
        if f["count"] is None:
            print(f"{name}: no count: {'; '.join(f['reasons'])}")
            continue
        c = f["count"]
        print(f"{name}: level {f['level']:.3g}, count {c['n']} [{c['band'][0]}, {c['band'][1]}] (MC se {c['se']:.2g} "
              f"at power {POWER}, monotone {c['monotone']}), binding {f['binding']}"
              + ("" if f["decay_distance"] is None else f" (decay distance² {f['decay_distance']:.3g} per seed)")
              + f", conformance {f['conformance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
