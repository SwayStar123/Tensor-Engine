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
    there (``seeds``, default the cell's `plan.compared`), a diverged run's inf a missing value; `verdicts.Pending`
    while a run is absent, `plan.Diverged` where every seed-1 run diverged."""
    lrs = plan.block(rows, variant, arm, width)
    found = plan.losses(rows, variant, arm, width)
    seeds = plan.compared(rows, variant, arm) if seeds is None else seeds
    if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant} {arm} d{width} lacks runs (lr, seed) {missing}", missing)
    return lrs, [[found[lr, seed] for lr in lrs] for seed in seeds]


def _mirrored(curves):
    """The curves on the negated lr axis: an optimum rising along the axis reads as one falling."""
    return [([-x for x in reversed(grid)], [row[::-1] for row in table]) for grid, table in curves]


def drift_test(curves, axis, tolerance, expected, levels=verdicts.DRIFT_LEVELS):
    """(verdict, slope, bounds) of `verdicts.optimum_drift` at ``levels`` for the predicted ``expected`` drift: "fixed"
    (TOST within ±tolerance), "falls" / "rises" (one-sided), anything else no test (verdict None)."""
    try:
        found = verdicts.optimum_drift(_mirrored(curves) if expected == "rises" else curves, axis, tolerance, levels)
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


def expected_drift(data, variant, arm):
    """The cell's predicted drift (``data``: predictions.json): the Engine's "fixed", a baseline's direction."""
    return "fixed" if arm == "engine" else data["variants"][variant]["drift"][arm]["width"]["direction"]


def share_levels(share):
    """Gate 2.1's level split (verdicts.DRIFT_LEVELS) at ``share`` of it."""
    return {key: value * share for key, value in verdicts.DRIFT_LEVELS.items()}


def look_levels(n):
    """`share_levels` at look ``n``'s share (`plan.SPENDING`)."""
    return share_levels(plan.SPENDING[plan.LOOKS.index(n)])


def _width_gate(rows, variant, arm, expected, seeds, levels):
    """(verdict, slope, bounds, tested) of the cell's width drift on ``seeds`` at ``levels``: `drift_test`'s; a width
    whose optimum lies beyond its extended grid (`plan.BeyondGrid`) decides without the test, "beyond grid, consistent"
    where the prediction drifts that way, else FAIL (undetermined at the proxy: no optimum to transfer); every seed-1
    run of a grid diverged: undetermined. ``tested``: whether the verdict came from the test (more seeds can move it)."""
    try:
        curves = [curve(rows, variant, arm, width, seeds) for width in plan.WIDTHS]
    except plan.Diverged as undetermined:
        return "undetermined", None, str(undetermined), False
    except plan.BeyondGrid as beyond:
        if beyond.width == plan.PROXY:
            return "undetermined", None, str(beyond), False
        return ("beyond grid, consistent" if CONSISTENT.get(expected) == beyond.side else "FAIL"), None, str(beyond), False
    verdict, slope, bounds = drift_test(curves, [math.log2(width) for width in plan.WIDTHS], plan.TAU, expected, levels)
    return verdict, slope, bounds, verdict is not None


def stops(rows, variant, arm, n):
    """Whether a gated cell stops at look ``n``: its gate passes at the look's share (`look_levels`), or its verdict
    is not the test's (more seeds cannot move it); `verdicts.Pending` while a run of the look is absent."""
    data = json.loads(predictions.JSON.read_text(encoding="utf-8"))
    verdict, _, _, tested = _width_gate(rows, variant, arm, expected_drift(data, variant, arm), plan.COMPARED[:n],
                                        look_levels(n))
    return verdict == "PASS" or not tested


def width_verdicts(rows, data):
    """Per variant and arm: the optimum's drift over WIDTHS against its prediction (the Engine: fixed), `_width_gate`
    on the cell's compared seeds: a gated arm's at its look's level share (group-sequential, `plan.look`), μP's (3
    seeds) at the whole level and descriptive (`plan.GATED`)."""
    out = {}
    for variant, arm in plan.cells():
        expected = expected_drift(data, variant, arm)
        seeds = plan.compared(rows, variant, arm)
        levels = look_levels(len(seeds)) if arm in plan.GATED else verdicts.DRIFT_LEVELS
        verdict, slope, bounds, _ = _width_gate(rows, variant, arm, expected, seeds, levels)
        out[variant, arm] = (expected, _gated(arm, verdict), slope, bounds)
    return out


def margin(rows, variant):
    """Δ = κ_lcb h²/8 (`verdicts.tolerance`) of ``variant``: κ_lcb the one-sided 0.95 lower bound on the curvature from
    its Engine cell's compared seeds at the proxy, at seed 1's best ± 1 (`verdicts.curvature_bound`); None without a
    positive bound, or where the compared seeds' block lacks a neighbour of the best (seed 1 diverged there)."""
    lrs, values = plan.curve(rows, variant, "engine", plan.PROXY)
    i = plan.best(values, f"{variant} engine proxy seed 1")
    anchor = lrs[i - 1:i + 2]
    if not set(anchor) <= set(plan.block(rows, variant, "engine", plan.PROXY)):
        return None
    found = plan.losses(rows, variant, "engine", plan.PROXY)
    seeds = plan.compared(rows, variant, "engine")
    if missing := [(lr, seed) for seed in seeds for lr in anchor if (lr, seed) not in found]:
        raise verdicts.Pending(f"{variant}: Δ lacks runs (lr, seed) {missing}", missing)
    table = [[found[lr, seed] for lr in anchor] for seed in seeds]
    if not all(math.isfinite(x) for row in table for x in row):
        return None
    bound = verdicts.curvature_bound(table, verdicts.LEVEL)[1]
    return verdicts.tolerance(bound) if bound > 0 else None


def headline(rows):
    """Per architecture, baseline arm and width: the Engine zero-shot from dense (its rules at dense's Engine proxy
    optimum; dense itself above the proxy) minus the baseline tuned on that architecture at that width (the best
    seed-mean point of its compared block), paired over their common compared seeds (`verdicts.paired`): its interval
    (one-sided 0.05 bounds), the Engine's diverged seeds, Δ (`margin`) and the verdict: "superior" (non-inferior at 0),
    "non-inferior" (at Δ, `verdicts.non_inferior`), "not shown", or None without Δ; μP's (3 seeds) descriptive. The
    baseline's best is chosen on the same seeds, which favours it."""
    out = {}
    for variant, arm in plan.cells():
        if arm == "engine":
            continue
        seeds = sorted(set(plan.compared(rows, variant, "engine")) & set(plan.compared(rows, variant, arm)))
        for width in plan.WIDTHS[variant == plan.SOURCE:]:
            try:
                lr = plan.proxy_optimum(rows, plan.SOURCE, "engine")
                block = plan.block(rows, variant, arm, width)
                delta = margin(rows, variant)
            except (plan.Diverged, plan.BeyondGrid) as undetermined:
                out[variant, arm, width] = {"verdict": None, "why": str(undetermined)}
                continue
            engine = plan.losses(rows, variant, "engine", width)
            tuned = plan.losses(rows, variant, arm, width)
            if missing := [(key, at, seed) for key, found, lrs in (("engine", engine, [lr]), (arm, tuned, block))
                           for at in lrs for seed in seeds if (at, seed) not in found]:
                raise verdicts.Pending(f"headline {variant} {arm} d{width} lacks runs {missing}", missing)
            best = min(block, key=lambda x: statistics.fmean(tuned[x, seed] for seed in seeds))
            ours, theirs = {s: engine[lr, s] for s in seeds}, {s: tuned[best, s] for s in seeds}
            record = verdicts.paired(ours, theirs)
            verdict = (None if delta is None else "superior" if verdicts.non_inferior(ours, theirs, 0.0)
                       else "non-inferior" if verdicts.non_inferior(ours, theirs, delta) else "not shown")
            out[variant, arm, width] = {"interval": record["interval"], "diverged": record["diverged"], "margin": delta,
                                        "verdict": verdict and _gated(arm, verdict)}
    return out


def cross_costs(rows):
    """Per hybrid and width: the Engine at dense's proxy optimum minus the Engine at the hybrid's own (the price of
    transferring dense's base lr in place of tuning it on the hybrid), paired over the hybrid's Engine compared seeds:
    (`verdicts.interval` of the finite differences, the non-finite count), and the octaves from dense's optimum to the
    hybrid's own. Reported, not a gate."""
    out = {}
    for name, (a, b) in plan.PAIRS.items():
        try:
            lrs = plan.proxy_optimum(rows, a, "engine"), plan.proxy_optimum(rows, b, "engine")
        except (plan.Diverged, plan.BeyondGrid) as undetermined:
            out[name] = {"why": str(undetermined)}
            continue
        seeds = plan.compared(rows, b, "engine")
        costs = {}
        for width in plan.WIDTHS:
            found = plan.losses(rows, b, "engine", width)
            if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
                raise verdicts.Pending(f"{name} d{width} lacks the hybrid's runs (lr, seed) {missing}", missing)
            d = verdicts.differences({s: found[lrs[0], s] for s in seeds}, {s: found[lrs[1], s] for s in seeds})
            finite = [x for x in d if math.isfinite(x)]
            costs[width] = (verdicts.interval(finite) if len(finite) >= 2 else None, len(d) - len(finite))
        out[name] = {"shift": lrs[1] - lrs[0], "costs": costs}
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
        found = {row["name"]: release_analyze.measured_loss(row, plan.LOSS) for row in rows}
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
    lines = ["| variant | arm | seeds | predicted | verdict | slope | bounds |", "|---|---|---|---|---|---|---|"]
    for (variant, arm), (expected, verdict, slope, bounds) in width_verdicts(rows, data).items():
        lines.append(f"| {variant} | {arm} | {len(plan.compared(rows, variant, arm))} | {expected} | "
                     f"{verdict or 'no test'} | {slope} | {bounds} |")
    lines += ["", "| architecture | baseline | width | Engine zero-shot from dense − baseline tuned | diverged | Δ | "
              "verdict |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {variant} | {arm} | d{width} | {found.get('interval', found.get('why'))} | {found.get('diverged')} | "
              f"{found.get('margin')} | {found['verdict'] or 'undetermined'} |"
              for (variant, arm, width), found in headline(rows).items()]
    lines += ["", "| hybrid | dense → own proxy optimum (octaves) | cost of dense's base lr, per width |", "|---|---|---|"]
    for name, found in cross_costs(rows).items():
        costs = ", ".join(f"d{w} {cost} ({diverged} diverged)" for w, (cost, diverged) in found.get("costs", {}).items())
        lines.append(f"| {name} | {found.get('shift', found.get('why'))} | {costs} |")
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
