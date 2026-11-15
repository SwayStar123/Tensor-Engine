"""Gate 1a.1's seed-count options (PROTOCOL change log 2026-11-07, seed-count options) from a pilot, re-judged with this
checkout's `coord.criteria`: the count `seeds.seed_count` derives under (b) a fraction of ERROR_RATE to the rows' tests,
slope checks and low-side fits (`coord.n_row_tests`; the rest to module_conformance) and (c) the seed-noise variance
scaled, beside the registered split; option (a), a sixth width, is a pilot at those widths. Each count is
`seeds.seed_count`'s upper confidence bound, the pilot's estimates plugged in beside it; ``--coverage`` checks the bound's coverage by simulation (`coverage`),
``--pilot-size`` derives the rows' pilot size (`seeds.pilot_size`)."""

import argparse
from fractions import Fraction
from functools import cache
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine.validate import fit as slope_fit
from .coord import (ARCHS, ARMS, DECAY, ERROR_RATE, SLOPE_TOLERANCE, _config, criteria, fit_passes, judge_at,
                    lack_of_fit_fails, law_arguments, low_side, n_row_tests, pilot_seeds, reading, selector_seeds,
                    slope_check, test_level)
from .seeds import (CAP, CONFIDENCE, POWER, conformance_count, decay_bound, decayed, estimate, expected_count, in_null,
                    margin_power, pilot_size, record, region_gamma, seed_count)

SPLITS = (1.0, 0.9, 0.5)    # (b): the rows' tests' share of ERROR_RATE (1.0: the registered split of one family)
NOISE = (1.0, 0.25, 0.5)    # (c): the seed-noise variance factor


def rejudge(pilot, arms=ARMS):
    """The pilot's rows of ``arms`` by `coord.criteria` on its recorded RMS (fresh derivations; not judged)."""
    widths, rows = pilot["widths"], []
    for arm in arms:
        args = SimpleNamespace(steps=pilot["steps"], log2_lr=-8 if arm == "engine" else -10)
        _, derivation = reading(_config(args, pilot["arch"], arm, widths[0], 1, widths))
        old = [row for row in pilot["criteria"] if row["arm"] == arm]
        rms = {w: {(row["quantity"], row["tensor"]): row["rms"][str(w)] for row in old} for w in widths}
        rows += criteria(arm, derivation, widths, rms, pilot["steps"])
    return rows


def option(rows, conformance, split, noise):
    """{"count", "plug_in", "binding", "conformance", "conformance_plug_in"} at the rows' share ``split`` of ERROR_RATE
    and noise variance factor ``noise`` (each fit's seeds' y spread about their mean by √noise, a's standard error,
    the slopes' and the conformance checks' scaled with them): the rows judged (`coord.judge_at`) and
    `seeds.seed_count` at the rows' level over their tests, `seeds.conformance_count` at the rest over the checks
    (``conformance``: a pilot's record or None), each the bound and (``plug_in``) the pilot's estimates plugged in;
    ``binding``: the fit or slope check with the smallest power at the bound (``reasons`` where there is none)."""
    scaled = [{**row, "slope": row["slope"] and {**row["slope"], "se": row["slope"]["se"] * math.sqrt(noise)},
               "low_side": [{**fit, "samples": _spread(fit["samples"], noise), "se": fit["se"] * math.sqrt(noise)}
                            for fit in row["low_side"]]} for row in rows]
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
        found["conformance"] = conformance_count(record, check_level, region_gamma(scaled, CONFIDENCE, True))[0]
        found["conformance_plug_in"] = conformance_count(record, check_level, None)[0]
    count, effects = seed_count(scaled, level, conformance=conformance is not None)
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


def _spread(samples, noise):
    """``samples`` (seeds x widths) spread about their mean by √``noise``."""
    ys = np.asarray(samples, dtype=float)
    return (ys.mean(axis=0) + math.sqrt(noise) * (ys - ys.mean(axis=0))).tolist()


def options(rows, conformance):
    """`option` at every (b) split with the registered noise and every (c) factor with the registered split."""
    return {f"split {split:g}, noise x{noise:g}": option(rows, conformance, split, noise)
            for split, noise in [*((s, 1.0) for s in SPLITS), *((1.0, v) for v in NOISE[1:])]}


def resampled(rows, log_rms, recorded=None):
    """``rows`` (gated) re-measured at per-seed RMS exp(``log_rms``) (seeds x rows x widths): each fit by
    `coord.low_side` on its law and null family, with ``recorded`` (per row, its count's record, `seeds.record`; None:
    none, a pilot), each slope by `validate.fit` (not judged)."""
    out = []
    for k, (row, logs) in enumerate(zip(rows, np.moveaxis(log_rms, 1, 0), strict=True)):
        widths = [int(w) for w in row["rms"]]
        ratios = [w / widths[0] for w in widths]
        rms = np.exp(logs)
        slope = slope_fit(np.log(ratios), rms.T, 1)
        fits = []
        for fit in row["low_side"]:
            e, drops = law_arguments(fit)
            fits.append(low_side(e, fit["power"], drops, ratios, rms, fit.get("mix"),
                                 None if recorded is None else recorded[k]))
        out.append({**row, "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(widths)}, "measured": slope.slope,
                    "slope": {"se": slope.se, "seeds": len(rms)}, "low_side": fits})
    return out


def pilot_record(row, log_rms, gamma):
    """The record (`seeds.record`) a pilot of per-seed RMS exp(``log_rms``) (seeds x widths) gives ``row``'s first
    low-side fit at region γ ``gamma``: a mix's map and the functionals `seeds.decay_bound` chooses; {} for an exact
    law, or where the pilot does not identify the fit or resolve its decay (the gate then has no recorded test)."""
    (measured,) = resampled([row], np.asarray(log_rms)[:, None])
    fit = measured["low_side"][0]
    if "unidentifiable" in fit or "mix" not in fit:
        return {}
    decay = decay_bound(fit, gamma)[0]
    return {} if decay is None else record(fit, decay["functionals"])


def gate_rates(gated, draw, pilot, level, n, reps, decay_tested, memo, gamma):
    """{test: the rate at which the shipped gate meets it at ``n`` seeds} over ``reps`` draws (``draw(rep, count,
    stream)``: log RMS, count x rows x widths, nested in count: common random numbers): each gated row's slope margin
    (`coord.slope_check`) within SLOPE_TOLERANCE, each fit passing (`coord.fit_passes`), and each fit of
    ``decay_tested`` rejected by its lack-of-fit test on the row times n^-DECAY (the test the count powers against
    the decay; the t-test may fail it too); every gate with the record its own pilot of ``pilot`` seeds
    gives at region γ ``gamma`` (stream 1; the decayed row's pilot decayed too; `pilot_record`, kept in ``memo``
    across counts)."""
    hits = {}
    for rep in range(reps):
        logs, pilots = draw(rep, n, 0), draw(rep, pilot, 1)
        for k, row in enumerate(gated):
            ratios = np.asarray([int(w) for w in row["rms"]], dtype=float) / int(next(iter(row["rms"])))
            name = f"{row['arm']} {row['quantity']} {row['tensor']}"
            for kind, shift in (("", 0.0), ("decayed ", -DECAY * np.log(ratios))):
                if kind and not decay_tested[k]:
                    continue
                key = (rep, k, kind)
                if key not in memo:
                    memo[key] = row["low_side"] and pilot_record(row, pilots[:, k] + shift, gamma)
                (measured,) = resampled([row], (logs[:, k] + shift)[:, None], [memo[key]])
                if not kind:
                    check = slope_check(measured)
                    hits[f"{name} slope"] = hits.get(f"{name} slope", 0) + (check.margin(level) <= SLOPE_TOLERANCE)
                for i, fit in enumerate(measured["low_side"]):
                    passed = fit_passes(fit, level)
                    met = lack_of_fit_fails(fit) if kind else passed
                    hits[f"{kind}{name} fit {i}"] = hits.get(f"{kind}{name} fit {i}", 0) + met
    return {test: hit / reps for test, hit in hits.items()}


def coverage(rows, tests, pilot, pilots, rng, reps=2000, cap=CAP):
    """The bound's coverage by simulation. The truth: the gated ``rows``' (undetermined None) per-seed log RMS, jointly
    across rows and widths, Gaussian at their seeds' covariance and at a mean put on each fitted row's law (per width
    shifted so the lognormal mean of RMS^power is the law fitted to it: the true row holds its law, so its decayed row
    is the decay rule's alternative); each gated row a slope check and its fits, at the level of those tests and
    ``tests`` conformance tests, each gate with the record of its own simulated pilot (`pilot_record`: a mix's
    functionals). {"level"; "truth": the count the shipped gate needs (`gate_rates` over ``reps`` draws,
    the smallest count where every rate reaches POWER, `seeds.estimate`; a decay test is required where the true
    decayed mean lies outside its null set, `seeds.in_null`), None where not reached by ``cap``; "rates":
    `gate_rates` there; "bound", "plug_in": per simulated pilot of ``pilot`` seeds (``pilots`` of them) its counts
    (None: undetermined; the bound with conformance's share of the confidence where ``tests``, as shipped);
    "reasons": the bound's first reason where it is undetermined; "unpowered": the truth's decay tests not required,
    and per pilot those its plug-in leaves unpowered}. The gated rows are the truth's in every pilot."""
    gated = [row for row in rows if row["undetermined"] is None]
    logs = np.log([list(row["rms"].values()) for row in gated]).transpose(2, 0, 1)    # seeds x rows x widths
    flat = logs.reshape(len(logs), -1)
    centre = flat - flat.mean(axis=0)
    mean, var = logs.mean(axis=0), logs.var(axis=0, ddof=1)
    true_fits = []
    for k, row in enumerate(resampled(gated, logs)):
        if not row["low_side"]:
            true_fits.append(None)
            continue
        fit = row["low_side"][0]
        p, r = fit["power"], np.asarray(fit["ratios"], dtype=float)
        moment = np.exp(p * mean[k] + p ** 2 * var[k] / 2)       # E RMS^p, lognormal
        terms = np.stack([r ** float(Fraction(x)) for x in fit["exponents"]], axis=1)
        curve = terms @ np.linalg.lstsq(terms / moment[:, None], np.ones(len(r)), rcond=None)[0]
        mean[k] += np.log(curve / moment) / p
        true_fits.append({**fit, "curve": curve.tolist(), "df": pilot - 1})

    def draw(n, generator=rng):
        found = mean.ravel() + generator.standard_normal((n, len(flat))) @ centre / math.sqrt(len(flat) - 1)
        return found.reshape(n, *logs.shape[1:])

    def unpowered(effects):
        return sorted(f"{e['arm']} {e['quantity']} {e['tensor']}" for e in effects if e["decay_unpowered"])

    level = test_level(n_row_tests(resampled(gated, logs)) + tests)
    decay_tested = [fit is not None and not in_null(decayed(fit)) for fit in true_fits]
    memo = {}
    rates = cache(lambda n: gate_rates(gated, lambda rep, count, stream: draw(count, np.random.default_rng(
        [stream, rep])), pilot, level, n, reps, decay_tested, memo, region_gamma(gated, CONFIDENCE, tests > 0)))
    start = max([2] + [len(fit["centre"]) + 1 for row in gated for fit in row["low_side"]])     # S_z invertible
    true = estimate(lambda n: min(rates(n).values()), POWER, reps, start, cap)
    found = {"level": level, "truth": true, "rates": true and rates(true["n"]), "bound": [], "plug_in": [],
             "reasons": [], "unpowered": {"truth": sorted(f"{row['arm']} {row['quantity']} {row['tensor']}"
                                                          for row, fit, tested in zip(gated, true_fits, decay_tested)
                                                          if fit is not None and not tested), "pilots": []}}
    for _ in range(pilots):
        sample = judge_at(resampled(gated, draw(pilot)), level)
        bound, why = seed_count(sample, level, conformance=tests > 0)
        plugged, effects = seed_count(sample, level, None)
        found["bound"].append(bound and bound["n"])
        found["plug_in"].append(plugged and plugged["n"])
        found["unpowered"]["pilots"].append(unpowered(effects) if plugged else None)
        if bound is None:
            found["reasons"].append(why[0])
    return found


def selector_run(pilot):
    """Whether ``pilot`` is a selector run: kind "selector" at `coord.selector_seeds`."""
    return pilot.get("kind") == "selector" and pilot["seeds"] == list(selector_seeds(len(pilot["widths"])))


def print_pilot_size(pilot, rows, conformance, out):
    """`seeds.pilot_size` of the pilot's ``rows`` at the registered level (their tests and ``conformance``'s), from
    `coord.pilot_seeds`' size (its planning reading, `seeds.at_pilot`), with ``sampled``: the count at that size read
    at the seeds' own means (what the gate's bound would be if the confidence pilot reproduced these estimates),
    written to ``out`` and printed."""
    level = test_level(n_row_tests(rows) + (0 if conformance is None else conformance["tests"]))
    judge_at(rows, level)
    start = len(pilot_seeds(len(pilot["widths"])))
    shared = conformance is not None
    found = pilot_size(rows, level, start, shared)
    sampled = found and expected_count(rows, level, found["n"], planned=False, conformance=shared)
    sampled = sampled and (sampled[0] and sampled[0]["n"], None if sampled[0] else sampled[1])
    out.write_text(json.dumps({"level": level, "pilot_seeds": len(pilot["seeds"]), "start": start, **(found or {}),
                               "sampled": sampled}, indent=1) + "\n", encoding="utf-8")
    name = f"{pilot['arch']} (arms {sorted({row['arm'] for row in rows})}, level {level:.3g})"
    if found is None:
        print(f"{name}: no pilot size up to {CAP} gives a count")
        return 1
    n, count = found["n"], found["count"]
    print(f"{name}: pilot {n} seeds, count {count['n']}, total {n + count['n']}; every region resolved from "
          f"{found['first']} seeds with probability >= {found['resolution']:.3f} under the plan (a union over the "
          "fits, `seeds.resolution`)")
    print("  totals on the grid: " + ", ".join(f"{m}: {found['totals'][m]}" for m in found["grid"]))
    print("  totals refined: " + ", ".join(f"{m}: {t}" for m, t in found["totals"].items() if m not in found["grid"]))
    print(f"  at {n} seeds read at the seeds' own means (the gate's bound, were they reproduced): count {sampled[0]}"
          + ("" if sampled[1] is None else f" ({'; '.join(sampled[1])})"))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path, help="a coord.py --pilot JSON, or with --coverage a coupled_widths record")
    parser.add_argument("--conformance-from", type=Path, help="take module_conformance's record from this pilot (one "
                        "run with --skip-conformance has none)")
    parser.add_argument("--design", default="registered")
    parser.add_argument("--coverage", type=int, metavar="PILOTS", help="simulate this many pilots of `pilot_seeds` "
                        "seeds from the record's rows taken as the truth (`coverage`), at the registered level")
    parser.add_argument("--pilot-seeds", type=int, help="--coverage's pilot size (default `pilot_seeds`)")
    parser.add_argument("--reps", type=int, default=2000, help="--coverage's draws per count of the truth's gate")
    parser.add_argument("--truth-cap", type=int, default=CAP, help="--coverage's largest truth count simulated")
    parser.add_argument("--arms", default=",".join(ARMS), help="the arms whose rows are re-judged, comma-separated")
    parser.add_argument("--pilot-size", action="store_true", help="the registered option's pilot size minimising "
                        "pilot + count (`seeds.pilot_size`) instead of the options")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.coverage:
        record = json.loads(args.pilot.read_text())
        rows = record["designs"][args.design]["criteria"]
        tests = json.loads(args.conformance_from.read_text())["conformance"]["tests"] if args.conformance_from else 0
        pilot = args.pilot_seeds or len(pilot_seeds(len(record["widths"])))
        found = coverage(rows, tests, pilot, args.coverage, np.random.default_rng(0), args.reps, cap=args.truth_cap)
        args.out.write_text(json.dumps(found, indent=1) + "\n")
        true = math.inf if found["truth"] is None else found["truth"]["n"]     # None: beyond --truth-cap
        for name in ("bound", "plug_in"):
            counts = [math.inf if n is None else n for n in found[name]]
            finite = [n / true for n in counts if n < math.inf]
            spread = np.quantile(finite, [0.05, 0.5, 0.95]).round(2).tolist() if finite and true < math.inf else None
            print(f"{name}: truth {true} seeds (shipped gate simulated, band "
                  f"{found['truth'] and found['truth']['band']}, inf: beyond {args.truth_cap}) at level "
                  f"{found['level']:.3g}; {len(counts)} pilots of {pilot} seeds: "
                  f"count >= truth in {np.mean([n >= true for n in counts]):.3f}, undetermined in "
                  f"{1 - len(finite) / len(counts):.3f}; finite count / truth at 5 / 50 / 95 %: {spread}")
        classes = found["unpowered"]
        print(f"undetectable decay tests (each fails the gate, undetermined): truth {classes['truth']}; pilots "
              f"differing from it: "
              f"{np.mean([c != classes['truth'] for c in classes['pilots']]):.3f}")
        for reason in sorted(set(found["reasons"]))[:5]:
            print(f"  e.g. {reason}")
        return 0
    pilot = json.loads(args.pilot.read_text())
    if args.pilot_size and not selector_run(pilot):
        parser.error(f"{args.pilot} is not a selector run (`coord.py --selector`, seeds from SELECTOR_FIRST_SEED): "
                     f"{pilot.get('kind')}, seeds from {pilot['seeds'][:1]}")
    rows = rejudge(pilot, args.arms.split(","))
    conformance = (json.loads(args.conformance_from.read_text()) if args.conformance_from else pilot)["conformance"]
    if args.pilot_size:
        return print_pilot_size(pilot, rows, conformance, args.out)
    found = options(rows, conformance)
    args.out.write_text(json.dumps(found, indent=1) + "\n")
    for name, f in found.items():
        plugged = f"plug-in count {f['plug_in']}, conformance {f['conformance_plug_in']}"
        if f["count"] is None:
            print(f"{name}: level {f['level']:.3g}, no {CONFIDENCE} bound: {'; '.join(f['reasons'])}; conformance "
                  f"{f['conformance']}; {plugged}")
            continue
        c = f["count"]
        print(f"{name}: level {f['level']:.3g}, count {c['n']}, binding {f['binding']}, conformance "
              f"{f['conformance']}; " + plugged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
