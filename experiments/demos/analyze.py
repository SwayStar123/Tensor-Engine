"""The demos' verdicts (PROTOCOL.md, "Statistics") on the finished runs under ROOT, against predictions.json.

    python -m experiments.demos.analyze --root ROOT
"""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import arm_d, plan


def _gated(arm, verdict):
    """``verdict`` on a gated arm; μP's (3 seeds) descriptive."""
    return verdict if arm in plan.GATED or verdict == "undetermined" else f"descriptive ({verdict or 'no test'})"


def width_verdicts(rows):
    """Per variant and arm: the optimum's drift over WIDTHS against its prediction, `plan.width_gate` on the cell's
    compared seeds: a gated arm's at its stopping look's level share (`plan.look`), μP's (3 seeds) at the whole level and
    descriptive (`plan.GATED`)."""
    out = {}
    for variant, arm in plan.cells():
        seeds = plan.compared(rows, variant, arm)
        levels = plan.look_levels(len(seeds)) if arm in plan.GATED else verdicts.DRIFT_LEVELS
        verdict, slope, bounds, _ = plan.width_gate(rows, variant, arm, seeds, levels)
        out[variant, arm] = (plan.expected_drift(variant, arm), _gated(arm, verdict), slope, bounds)
    return out


def headline(rows):
    """Per (source A, architecture B), baseline arm and width, over dense on itself above the proxy and every
    `plan.PAIRS` pair at every width: B's Engine zero-shot from A (its rules at A's Engine proxy optimum) minus the
    baseline tuned on B at that width (the best seed-mean point of its compared block), paired over their common
    `plan.fixed_seeds` (`verdicts.paired`): its interval (one-sided 0.05 bounds), the Engine's diverged seeds, Δ
    (`plan.margin`) and the verdict: "superior" (non-inferior at 0), "non-inferior" (at Δ, `verdicts.non_inferior`), "not
    shown", or None without Δ; μP's (3 seeds) descriptive. The baseline's best is chosen on the same seeds, which favours
    it. None where A or B is refused."""
    out = {}
    skipped = plan.refused()
    sources = [(plan.SOURCE, plan.SOURCE), *plan.PAIRS.values()]
    for (a, variant), arm in ((pair, arm) for pair in sources for arm in plan.ARMS if arm != "engine"):
        if {a, variant} & skipped.keys():
            continue
        seeds = sorted(set(plan.fixed_seeds("engine")) & set(plan.fixed_seeds(arm)))
        for width in plan.WIDTHS[a == variant:]:
            try:
                lr = plan.proxy_optimum(rows, a, "engine")
                block = plan.block(rows, variant, arm, width)
                delta = plan.margin(rows, variant)
            except (plan.Diverged, plan.BeyondGrid) as undetermined:
                out[a, variant, arm, width] = {"verdict": None, "why": str(undetermined)}
                continue
            engine = plan.losses(rows, variant, "engine", width)
            tuned = plan.losses(rows, variant, arm, width)
            if missing := [(key, at, seed) for key, found, lrs in (("engine", engine, [lr]), (arm, tuned, block))
                           for at in lrs for seed in seeds if (at, seed) not in found]:
                raise verdicts.Pending(f"headline {a} → {variant} {arm} d{width} lacks runs {missing}", missing)
            best = min(block, key=lambda x: statistics.fmean(tuned[x, seed] for seed in seeds))
            ours, theirs = {s: engine[lr, s] for s in seeds}, {s: tuned[best, s] for s in seeds}
            record = verdicts.paired(ours, theirs)
            verdict = (None if delta is None else "superior" if verdicts.non_inferior(ours, theirs, 0.0)
                       else "non-inferior" if verdicts.non_inferior(ours, theirs, delta) else "not shown")
            out[a, variant, arm, width] = {"interval": record["interval"], "diverged": record["diverged"], "margin": delta,
                                        "verdict": verdict and _gated(arm, verdict)}
    return out


def cross_costs(rows):
    """Per pair and width: B's Engine at A's proxy optimum minus B's Engine at its own (the price of transferring A's
    base lr in place of tuning it on B), paired over `plan.fixed_seeds`: (`verdicts.interval` of the finite
    differences, the non-finite count), and the octaves from A's optimum to B's own. Reported, not a gate."""
    out = {}
    for name, (a, b) in plan.PAIRS.items():
        if {a, b} & plan.refused().keys():
            continue
        try:
            lrs = plan.proxy_optimum(rows, a, "engine"), plan.proxy_optimum(rows, b, "engine")
        except (plan.Diverged, plan.BeyondGrid) as undetermined:
            out[name] = {"why": str(undetermined)}
            continue
        seeds = plan.fixed_seeds("engine")
        costs = {}
        for width in plan.WIDTHS:
            found = plan.losses(rows, b, "engine", width)
            if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in found]:
                raise verdicts.Pending(f"{name} d{width} lacks {b}'s runs (lr, seed) {missing}", missing)
            d = verdicts.differences({s: found[lrs[0], s] for s in seeds}, {s: found[lrs[1], s] for s in seeds})
            finite = [x for x in d if math.isfinite(x)]
            costs[width] = (verdicts.interval(finite) if len(finite) >= 2 else None, len(d) - len(finite))
        out[name] = {"shift": lrs[1] - lrs[0], "costs": costs}
    return out


def arm_d_verdicts(rows):
    """Per exported pair that can fire (`arm_d.blockers`): arm (d)'s verdict (`arm_d.verdict`), per converted group
    log₂(c_B,h / c*_B,h), and the residual tune (`plan.residual_tuned`): Theorem I's groups' summed regret, B's Δ, and
    where it ran, its multiplier and R = residual − a, an explicitly tuned constant, never transferred; "undetermined"
    where a scan or the d1 grid diverged or a scan's optimum lies beyond its grid; `verdicts.Pending` while a run is
    absent."""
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
        found = {row["name"]: plan.loss(row) for row in rows if row["stage"] == "armd"}
        runs = planned["runs"]
        records = {s: {**{label: found[runs[label][s]["name"]] for label in ("a", "b", "d0", "d1")},
                       "replaced": {h: found[runs["replaced"][h, s]["name"]] for h in pair["stepped"][pair["B"]]}}
                   for s in plan.ARM_D_SEEDS}
        residual = arm_d.residual(pair)
        result = arm_d.verdict(records, set(arm_d.unconverted(pair)))
        if result["verdict"] != "undetermined":
            result["theorem I regret"] = arm_d.mean_se([sum(records[s]["replaced"][h] - records[s]["a"] for h in residual)
                                                        for s in plan.ARM_D_SEEDS])
            if "residual" in runs:
                result["R"] = arm_d.mean_se([found[runs["residual"][s]["name"]] - records[s]["a"]
                                             for s in plan.ARM_D_SEEDS])
        out[name] = {**result, "margin": planned["residual"]["margin"],
                     "residual multiplier": planned["residual"].get("multiplier"),
                     "residual undetermined": planned["residual"].get("why"),
                     "signature": {h: c - planned["optima"][h] for h, c in planned["conversion"].items()}}
    return out


def checkpoint_lines(rows):
    """Stage 1's go / no-go (`plan.checkpoint`), one line per pair."""
    return [f"| {name} | {found.get('shift', found.get('why'))} | {found.get('verdict', 'undetermined')} | "
            f"{'fail' if found.get('verdict') == 'no-go' else ''} |" for name, found in plan.checkpoint(rows).items()]


def _section(lines, build):
    """``lines`` plus ``build()``'s, or the section's pending note (`verdicts.Pending`: runs it waits for)."""
    try:
        return lines + build()
    except verdicts.Pending as wait:
        return lines + [f"pending ({wait})"]


def _width_lines(rows):
    return [f"| {variant} | {arm} | {len(plan.compared(rows, variant, arm))} | {expected} | {verdict or 'no test'} | "
            f"{slope} | {bounds} |" for (variant, arm), (expected, verdict, slope, bounds) in width_verdicts(rows).items()]


def _headline_lines(rows):
    return [f"| {a} → {variant} | {arm} | d{width} | {found.get('interval', found.get('why'))} | {found.get('diverged')} | "
            f"{found.get('margin')} | {found['verdict'] or 'undetermined'} |"
            for (a, variant, arm, width), found in headline(rows).items()]


def _cost_lines(rows):
    return [f"| {name} | {found.get('shift', found.get('why'))} | " + ", ".join(
        f"d{w} {cost} ({diverged} diverged)" for w, (cost, diverged) in found.get("costs", {}).items()) + " |"
        for name, found in cross_costs(rows).items()]


def _arm_d_lines(rows):
    return [f"| {name} | " + " | ".join(str(result.get(key, result.get("why"))) for key in
                                        ("verdict", "secondary", "I_b", "D - S", "D - H", "D1", "theorem I regret",
                                         "margin", "R"))
            + f" | {result.get('signature', '')} |" for name, result in arm_d_verdicts(rows).items()]


def report(root):
    """Every section's table; a section waiting for runs prints what it waits for."""
    rows = plan.finished(root)
    lines = _section(["| variant | arm | seeds | predicted | verdict | slope | bounds |",
                      "|---|---|---|---|---|---|---|"], lambda: _width_lines(rows))
    lines = _section(lines + ["", "| pair | go / no-go: B's own optimum − A's (octaves) | checkpoint | expected zero-shot "
                              "verdict |", "|---|---|---|---|"], lambda: checkpoint_lines(rows))
    lines = _section(lines + ["", "| A → B | baseline | width | B's Engine zero-shot from A − baseline tuned on B | "
                              "diverged | Δ | verdict |", "|---|---|---|---|---|---|---|"], lambda: _headline_lines(rows))
    lines = _section(lines + ["", "| pair | A's → B's own proxy optimum (octaves) | cost of A's base lr on B, per width |",
                              "|---|---|---|"], lambda: _cost_lines(rows))
    lines = _section(lines + ["", "| arm (d) pair | verdict | secondary | I_b | D − S | D − H | D1 | Theorem I regret | Δ | "
                              "R (tuned residual, not transferred) | log₂(c_B,h / c*_B,h) |",
                              "|---|---|---|---|---|---|---|---|---|---|---|"], lambda: _arm_d_lines(rows))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    print(report(parser.parse_args(argv).root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
