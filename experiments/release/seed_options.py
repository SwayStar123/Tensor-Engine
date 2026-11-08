"""Gate 1a.1's seed-count options (PROTOCOL change log 2026-11-07, seed-count options) from a pilot, re-judged with this
checkout's `coord.criteria`: the count `seeds.seed_count` derives under (b) a fraction of ERROR_RATE to the rows' tests,
slope checks and low-side fits (`coord.n_row_tests`; the rest to module_conformance) and (c) the seed-noise variance
scaled, beside the registered split; option (a), a sixth width, is a pilot at those widths. Optionally Σ and the spread of a from a better-determined record (a
`coupled_widths` record's design, same law and effect). Each count is `seeds.seed_count`'s upper confidence bound,
the pilot's estimates plugged in beside it; ``--coverage`` checks the bound's coverage by simulation (`coverage`)."""

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from .arms import predicted
from tensor_engine.validate import fit as slope_fit
from .coord import (ARCHS, ARMS, ERROR_RATE, SLOPE_TOLERANCE, _config, criteria, judge_at, low_side, n_row_tests,
                    pilot_seeds, slope_check, test_level)
from .seeds import CONFIDENCE, DRAWS, POWER, conformance_count, margin_power, seed_count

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
    in ``record``'s ``design``, with their df (``sigma_df``); its law curve and a kept."""
    found = {(r["arm"], r["quantity"], r["tensor"]): r for r in record["designs"][design]["criteria"]}
    out = []
    for row in rows:
        fits = []
        for fit, other in zip(row["low_side"], found[row["arm"], row["quantity"], row["tensor"]]["low_side"], strict=True):
            spread = other["se"] * math.sqrt(other["df"] + 1)
            fits.append({**fit, "sigma": other["sigma"], "sigma_df": other["df"],
                         "se": spread / math.sqrt(fit["df"] + 1)})
        out.append({**row, "low_side": fits})
    return out


def option(rows, conformance, split, noise):
    """{"count", "plug_in", "binding", "conformance", "conformance_plug_in"} at the rows' share ``split`` of ERROR_RATE
    and noise variance factor ``noise`` (Σ, the spread of a and the slopes' and conformance checks' standard errors
    scaled): the rows judged (`coord.judge_at`) and `seeds.seed_count` at the rows' level over their tests,
    `seeds.conformance_count` at the rest over the checks (``conformance``: a pilot's record or None), each the bound
    and (``plug_in``) the pilot's estimates plugged in; ``binding``: the fit or slope check with the smallest power at
    the bound (``reasons`` where there is none)."""
    scaled = [{**row, "slope": row["slope"] and {**row["slope"], "se": row["slope"]["se"] * math.sqrt(noise)},
               "low_side": [{**fit, "sigma": (noise * np.asarray(fit["sigma"])).tolist(),
                             "se": fit["se"] * math.sqrt(noise)} for fit in row["low_side"]]} for row in rows]
    tests = 0 if conformance is None else conformance["tests"]
    row_tests = n_row_tests(scaled)
    whole = ERROR_RATE / len(ARCHS)
    level = test_level(row_tests + tests) if split == 1.0 else split * whole / row_tests
    judge_at(scaled, level)
    plugged = seed_count(scaled, level, confidence=None)[0]
    found = {"level": level, "plug_in": plugged and plugged["n"], "conformance": None, "conformance_plug_in": None}
    if conformance is not None:
        record = {**conformance, "checks": [{**c, "se": c["se"] * math.sqrt(noise)} for c in conformance["checks"]]}
        check_level = level if split == 1.0 else (1 - split) * whole / tests
        found["conformance"] = conformance_count(record, check_level)[0]
        found["conformance_plug_in"] = conformance_count(record, check_level, None)[0]
    count, effects = seed_count(scaled, level)
    if count is None:
        return {**found, "count": None, "reasons": effects}
    n = count["n"]
    powers = [(min(e["power"], 1.0 if e["decay_power"] is None else e["decay_power"]),
               f"{e['arm']} {e['quantity']} {e['tensor']}") for e in effects]
    checks = [(slope_check(row), row["arm"]) for row in scaled if row["slope"] is not None]
    powers += [(margin_power(spread, n, level, c.side is not None, SLOPE_TOLERANCE),
                f"{arm} {c.quantity} {c.name} slope")
               for (c, arm), spread in zip(checks, count["slope_spreads"], strict=True)]
    return {**found, "count": count, "binding": min(powers, key=lambda power: power[0])[1]}


def options(rows, conformance):
    """`option` at every (b) split with the registered noise and every (c) factor with the registered split."""
    return {f"split {split:g}, noise x{noise:g}": option(rows, conformance, split, noise)
            for split, noise in [*((s, 1.0) for s in SPLITS), *((1.0, v) for v in NOISE[1:])]}


def resampled(rows, log_rms):
    """``rows`` (gated) re-measured at per-seed RMS exp(``log_rms``) (seeds x rows x widths): each fit by
    `coord.low_side` on its law and null set, each slope by `validate.fit` (not judged)."""
    out = []
    for row, logs in zip(rows, np.moveaxis(log_rms, 1, 0), strict=True):
        widths = [int(w) for w in row["rms"]]
        ratios = [w / widths[0] for w in widths]
        rms = np.exp(logs)
        slope = slope_fit(np.log(ratios), rms.T, 1)
        fits = [low_side(fit["exponents"][0] / fit["power"], fit["power"],
                         [(fit["exponents"][0] - x) / fit["power"] for x in fit["exponents"][1:]], ratios, rms,
                         fit["null"]) for fit in row["low_side"]]
        out.append({**row, "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(widths)}, "measured": slope.slope,
                    "slope": {"se": slope.se, "seeds": len(rms)}, "low_side": fits})
    return out


def coverage(rows, tests, pilot, pilots, rng, truth=1 << 17, draws=DRAWS):
    """The bound's coverage by simulation: the gated ``rows``' (undetermined None) per-seed log RMS, jointly across rows
    and widths, drawn Gaussian at their seeds' mean and covariance (the truth), each gated row a slope check and its
    fits, at the level of those tests and ``tests`` conformance tests; {"level", "truth": the count at the truth's
    values (`seeds.seed_count` plugging in ``truth`` drawn seeds), "bound", "plug_in": per simulated pilot of
    ``pilot`` seeds (``pilots`` of them) its counts (None: undetermined), "reasons": the bound's first reason where it
    is undetermined, "unpowered": the truth's rows whose decay test is unpowered (`coord.in_null`) and per pilot its
    own, the classification the bound takes from the pilot}. The gated rows are the truth's in every pilot."""
    gated = [row for row in rows if row["undetermined"] is None]
    logs = np.log([list(row["rms"].values()) for row in gated]).transpose(2, 0, 1)    # seeds x rows x widths
    flat = logs.reshape(len(logs), -1)
    centre = flat - flat.mean(axis=0)

    def draw(n):
        found = flat.mean(axis=0) + rng.standard_normal((n, len(flat))) @ centre / math.sqrt(len(flat) - 1)
        return found.reshape(n, *logs.shape[1:])

    def unpowered(effects):
        return sorted(f"{e['arm']} {e['quantity']} {e['tensor']}" for e in effects if e["decay_unpowered"])

    measured = resampled(gated, draw(truth))
    level = test_level(n_row_tests(measured) + tests)
    true, effects = seed_count(judge_at(measured, level), level, draws, None)
    if true is None:
        raise ValueError(f"the truth supports no count: {effects}")
    found = {"level": level, "truth": true["n"], "bound": [], "plug_in": [], "reasons": [],
             "unpowered": {"truth": unpowered(effects), "pilots": []}}
    for _ in range(pilots):
        sample = judge_at(resampled(gated, draw(pilot)), level)
        bound, why = seed_count(sample, level, draws)
        plugged, effects = seed_count(sample, level, draws, None)
        found["bound"].append(bound and bound["n"])
        found["plug_in"].append(plugged and plugged["n"])
        found["unpowered"]["pilots"].append(unpowered(effects) if plugged else None)
        if bound is None:
            found["reasons"].append(why[0])
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path, help="a coord.py --pilot JSON, or with --coverage a coupled_widths record")
    parser.add_argument("--conformance-from", type=Path, help="take module_conformance's record from this pilot (one "
                        "run with --skip-conformance has none)")
    parser.add_argument("--sigma-from", type=Path, help="a coupled_widths record: Σ and the spread of a from it")
    parser.add_argument("--design", default="registered")
    parser.add_argument("--coverage", type=int, metavar="PILOTS", help="simulate this many pilots of `pilot_seeds` "
                        "seeds from the record's rows taken as the truth (`coverage`), at the registered level")
    parser.add_argument("--pilot-seeds", type=int, help="--coverage's pilot size (default `pilot_seeds`)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.coverage:
        record = json.loads(args.pilot.read_text())
        rows = record["designs"][args.design]["criteria"]
        tests = json.loads(args.conformance_from.read_text())["conformance"]["tests"] if args.conformance_from else 0
        pilot = args.pilot_seeds or len(pilot_seeds(len(record["widths"])))
        found = coverage(rows, tests, pilot, args.coverage, np.random.default_rng(0))
        args.out.write_text(json.dumps(found, indent=1) + "\n")
        true = found["truth"]
        for name in ("bound", "plug_in"):
            counts = [math.inf if n is None else n for n in found[name]]
            finite = [n / true for n in counts if n < math.inf]
            spread = np.quantile(finite, [0.05, 0.5, 0.95]).round(2).tolist() if finite else None
            print(f"{name}: truth {true} seeds at level {found['level']:.3g}; {len(counts)} pilots of {pilot} seeds: "
                  f"count >= truth in {np.mean([n >= true for n in counts]):.3f}, undetermined in "
                  f"{1 - len(finite) / len(counts):.3f}; finite count / truth at 5 / 50 / 95 %: {spread}")
        classes = found["unpowered"]
        print(f"unpowered decay tests: truth {classes['truth']}; pilots differing from it: "
              f"{np.mean([c != classes['truth'] for c in classes['pilots']]):.3f}")
        for reason in sorted(set(found["reasons"]))[:5]:
            print(f"  e.g. {reason}")
        return 0
    pilot = json.loads(args.pilot.read_text())
    rows = rejudge(pilot)
    if args.sigma_from:
        rows = plug_in(rows, json.loads(args.sigma_from.read_text()), args.design)
    conformance = (json.loads(args.conformance_from.read_text()) if args.conformance_from else pilot)["conformance"]
    found = options(rows, conformance)
    args.out.write_text(json.dumps(found, indent=1) + "\n")
    for name, f in found.items():
        plugged = f"plug-in count {f['plug_in']}, conformance {f['conformance_plug_in']}"
        if f["count"] is None:
            print(f"{name}: level {f['level']:.3g}, no {CONFIDENCE} bound: {'; '.join(f['reasons'])}; conformance "
                  f"{f['conformance']}; {plugged}")
            continue
        c = f["count"]
        print(f"{name}: level {f['level']:.3g}, count {c['n']} [{c['band'][0]}, {c['band'][1]}] (MC se {c['se']:.2g} "
              f"at power {POWER}, monotone {c['monotone']}), binding {f['binding']}, conformance {f['conformance']}; "
              + plugged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
