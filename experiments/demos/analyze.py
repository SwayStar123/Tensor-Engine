"""The demos' verdicts (PROTOCOL.md, "Statistics") on the finished runs under ROOT, against predictions.json.

    python -m experiments.demos.analyze --root ROOT
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import arm_d, plan, predictions
from experiments.release import analyze as release_analyze


def curve(rows, variant, arm, width, seeds=None):
    """Gate 2.1's input at one width (as `collect._seed_curves`): seed 1's finite block and the compared seeds' losses
    there (``seeds``, default `plan.compared`), a diverged run's inf a missing value; `verdicts.Pending` while a run is
    absent, `plan.Diverged` where every seed-1 run diverged."""
    lrs = plan.block(rows, variant, arm, width)
    found = plan.losses(rows, variant, arm, width)
    seeds = plan.compared(arm) if seeds is None else seeds
    if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width} lacks runs (lr, seed) {missing}", missing)
    return lrs, [[found[lr, seed] for lr in lrs] for seed in seeds]


def _mirrored(curves):
    """The curves on the negated lr axis: an optimum rising along the axis reads as one falling."""
    return [([-x for x in reversed(grid)], [row[::-1] for row in table]) for grid, table in curves]


def drift_test(curves, axis, tolerance, expected):
    """(verdict, slope, bounds) of `verdicts.optimum_drift` for the predicted ``expected`` drift: "fixed" (TOST within
    ±tolerance), "falls" / "rises" (one-sided), anything else no test (verdict None)."""
    try:
        found = verdicts.optimum_drift(_mirrored(curves) if expected == "rises" else curves, axis, tolerance)
    except ValueError as error:    # the data's failure, as `collect._arm21` reads it (no interior minimum, ...)
        return "FAIL", None, str(error)
    sign = -1 if expected == "rises" else 1
    slope = None if found["slope"] is None else sign * found["slope"]
    bounds = sorted(sign * bound for bound in found["bounds"])
    key = {"fixed": "fixed", "none": "fixed", "falls": "falls", "rises": "falls"}.get(expected)
    return (None if key is None else "PASS" if found[key] else "FAIL"), slope, bounds


CONSISTENT = {"falls": "below", "rises": "above"}    # the side of the extended grid a predicted drift leaves it on


def _gated(arm, verdict):
    """``verdict`` on a gated arm; μP's (3 seeds) descriptive."""
    return verdict if arm in plan.GATED or verdict == "undetermined" else f"descriptive ({verdict or 'no test'})"


def width_verdicts(rows, data):
    """Per variant and arm: the optimum's drift over WIDTHS against its prediction (the Engine: fixed). A width whose
    optimum lies beyond its extended grid (`plan.BeyondGrid`) decides without the test: "beyond grid, consistent" where
    the prediction drifts that way, else FAIL; at the proxy the cell is undetermined (it has no optimum to transfer).
    μP's verdict is descriptive (`plan.GATED`)."""
    axis = [math.log2(width) for width in plan.WIDTHS]
    out = {}
    for variant, arm in plan.cells():
        dump = data["variants"][variant]
        expected = "fixed" if arm == "engine" else dump["drift"][arm]["width"]["direction"]
        try:
            curves = [curve(rows, variant, arm, width) for width in plan.WIDTHS]
        except plan.Diverged as undetermined:
            out[variant, arm] = (expected, "undetermined", None, str(undetermined))
            continue
        except plan.BeyondGrid as beyond:
            if beyond.width == plan.PROXY:
                verdict = "undetermined"
            else:
                verdict = "beyond grid, consistent" if CONSISTENT.get(expected) == beyond.side else "FAIL"
            out[variant, arm] = (expected, _gated(arm, verdict), None, str(beyond))
            continue
        verdict, slope, bounds = drift_test(curves, axis, plan.TAU, expected)
        out[variant, arm] = (expected, _gated(arm, verdict), slope, bounds)
    return out


def headline(rows):
    """Per variant, baseline arm and width above the proxy: the Engine's zero-shot loss (at its proxy optimum) minus the
    baseline's tuned at that width (the best seed-mean point of its compared block), paired over their common compared
    seeds (`verdicts.interval`, one-sided 0.05 bounds). The baseline's best is chosen on the same seeds, which favours
    it."""
    out = {}
    for variant, arm in plan.cells():
        if arm == "engine":
            continue
        seeds = sorted(set(plan.compared("engine")) & set(plan.compared(arm)))
        for width in plan.WIDTHS[1:]:
            try:
                lr = plan.proxy_optimum(rows, variant, "engine")
                block = plan.block(rows, variant, arm, width)
            except (plan.Diverged, plan.BeyondGrid) as undetermined:
                out[variant, arm, width] = (str(undetermined), None)
                continue
            engine = plan.losses(rows, variant, "engine", width)
            tuned = plan.losses(rows, variant, arm, width)
            if missing := [(key, at, seed) for key, found, lrs in (("engine", engine, [lr]), (arm, tuned, block))
                           for at in lrs for seed in seeds if (at, seed) not in found]:
                raise verdicts.Pending(f"headline {variant} {arm} d{width} lacks runs {missing}", missing)
            best = min(block, key=lambda x: statistics.fmean(tuned[x, seed] for seed in seeds))
            d = verdicts.differences({s: engine[lr, s] for s in seeds}, {s: tuned[best, s] for s in seeds})
            finite = [x for x in d if math.isfinite(x)]
            out[variant, arm, width] = (verdicts.interval(finite) if len(finite) >= 2 else None, len(d) - len(finite))
    return out


def pair_verdicts(rows, data):
    """Per pair and arm: B's proxy optimum against A's, a two-point drift along the pair's axis (its log₂ ratio; a
    structural pair: one unit, reported without a prediction), and per width the loss cost of A's proxy constants on B
    (B at A's proxy optimum minus B at its own over the compared seeds, `verdicts.interval` of the finite differences,
    and the count of those a divergence left non-finite). Only a scaling-axis pair (granularity) has a test; its power
    at the registered seeds: PROTOCOL "Statistics" (`python -m experiments.demos.power`)."""
    out = {}
    for name, (a, b) in plan.PAIRS.items():
        pair = data["pairs"][name]
        if "refused" in pair:
            continue
        octaves = float(pair["shift"]["log2_ratio"]) if pair["cross"] else 1.0
        for arm in plan.ARMS:
            expected = None if pair["cross"] is None else "fixed" if arm == "engine" else pair["cross"][arm]["direction"]
            try:
                curves = [curve(rows, variant, arm, plan.PROXY) for variant in (a, b)]
                lrs = plan.proxy_optimum(rows, a, arm), plan.proxy_optimum(rows, b, arm)
            except (plan.Diverged, plan.BeyondGrid) as undetermined:
                out[name, arm] = (expected, "undetermined", None, str(undetermined), {})
                continue
            verdict, *test = drift_test(curves, [0.0, octaves], verdicts.drift_tolerance(octaves), expected)
            seeds = plan.compared(arm)
            costs = {}
            for width in plan.WIDTHS:
                found = plan.losses(rows, b, arm, width)
                if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
                    raise verdicts.Pending(f"{name} {arm} d{width} lacks B's runs (lr, seed) {missing}", missing)
                d = verdicts.differences({s: found[lrs[0], s] for s in seeds}, {s: found[lrs[1], s] for s in seeds})
                finite = [x for x in d if math.isfinite(x)]
                costs[width] = (verdicts.interval(finite) if len(finite) >= 2 else None, len(d) - len(finite))
            out[name, arm] = (expected, verdict if arm in plan.GATED else "descriptive", *test, costs)
    return out


def arm_d_verdicts(rows):
    """Per exported pair that can fire (`arm_d.blockers`): arm (d)'s verdict (`arm_d.verdict`) and per converted group
    log₂(c_B,h / c*_B,h); "undetermined" where a scan or the d1 grid diverged or a scan's optimum lies beyond its grid;
    `verdicts.Pending` while a run is absent."""
    out = {}
    for name, pair in arm_d.inputs().items():
        if arm_d.blockers(pair, len(plan.ARM_D_SEEDS)):
            continue
        try:
            planned = plan.arm_d_plan(rows, pair)
        except (plan.Diverged, plan.BeyondGrid) as undetermined:
            out[name] = {"verdict": "undetermined", "why": str(undetermined)}
            continue
        if planned["missing"]:
            raise verdicts.Pending(f"arm (d) {name} lacks {len(planned['missing'])} runs", planned["missing"])
        found = {row["name"]: release_analyze.measured_loss(row) for row in rows}
        runs = planned["runs"]
        records = {s: {**{label: found[runs[label][s]["name"]] for label in ("a", "b", "d0", "d1")},
                       "replaced": {h: found[runs["replaced"][h, s]["name"]] for h in pair["stepped"][pair["B"]]}}
                   for s in plan.ARM_D_SEEDS}
        out[name] = {**arm_d.verdict(records, set(arm_d.unconverted(pair))),
                     "signature": {h: c - planned["optima"][h] for h, c in planned["conversion"].items()}}
    return out


def report(root):
    rows = plan.finished(root)
    data = json.loads(predictions.JSON.read_text(encoding="utf-8"))
    lines = ["| variant | arm | predicted | verdict | slope | bounds |", "|---|---|---|---|---|---|"]
    for (variant, arm), (expected, verdict, slope, bounds) in width_verdicts(rows, data).items():
        lines.append(f"| {variant} | {arm} | {expected} | {verdict or 'no test'} | {slope} | {bounds} |")
    lines += ["", "| pair | arm | predicted | verdict | slope | bounds | cost of A's constants on B, per width |",
              "|---|---|---|---|---|---|---|"]
    for (name, arm), (expected, verdict, slope, bounds, costs) in pair_verdicts(rows, data).items():
        lines.append(f"| {name} | {arm} | {expected or 'none'} | {verdict or 'no test'} | {slope} | {bounds} | "
                     + ", ".join(f"d{w} {cost} ({diverged} diverged)" for w, (cost, diverged) in costs.items())
                     + " |")
    lines += ["", "| variant | baseline | width | Engine zero-shot − baseline tuned at the width | diverged pairs |",
              "|---|---|---|---|---|"]
    lines += [f"| {variant} | {arm} | d{width} | {found} | {diverged} |"
              for (variant, arm, width), (found, diverged) in headline(rows).items()]
    try:
        found = arm_d_verdicts(rows)
    except verdicts.Pending as wait:
        return "\n".join([*lines, "", f"Arm (d): pending ({wait})"])
    lines += ["", "| arm (d) pair | verdict | secondary | I_b | D − S | D − H | D1 | log₂(c_B,h / c*_B,h) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, result in found.items():
        cells = [result.get(key, result.get("why")) for key in ("verdict", "secondary", "I_b", "D - S", "D - H", "D1")]
        lines.append(f"| {name} | " + " | ".join(map(str, cells)) + f" | {result.get('signature', '')} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    print(report(parser.parse_args(argv).root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
