"""Gate 2.1's size and power at the demos' width design (PROTOCOL.md, "Seeds"): the release's calibration laws through
the shipped path, `plan`'s runs, `plan.width_gate` and, for the looks, `plan.look`, a cell registered "undetermined"
read as "none" (the TOST whose design this calibrates).

    python -m experiments.demos.power [--reps 200] [--seed 7] [--null-reps 300] [--laws cubic ...]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import coupled_optimum, verdicts
from experiments.demos import plan

LAWS = ("cubic", "edge", "quartic", "mnar", "diverge")
VARIANT = plan.SOURCE    # the runs carry one variant's shape so `plan` reads them as one cell
EXTENSION = 2 * plan.EXTENSION_ROUNDS    # the most points `plan.extension` adds past an edge


def runs(law, n, arm, loss):
    """(rows, blocks) of one cell on ``law`` (``loss(k, log2 lr, seed)``, inf where diverged; width k = law.widths[k]):
    seed 1 on each width's registered grid (in order: the wider grids centre on the proxy optimum) plus
    `plan.extension` until it adds none, then `plan.COMPARED`[:n] on each `plan.block` (None where it has none:
    beyond its extended grid or every seed-1 run diverged)."""
    if len(law.widths) != len(plan.WIDTHS):
        raise ValueError(f"{len(law.widths)} curves for the plan's {len(plan.WIDTHS)} widths")
    rows = []

    def run(k, lrs, seeds):
        for seed in seeds:
            for lr in lrs:
                value = loss(k, lr, seed)
                rows.append({"stage": "W", **plan.VARIANTS[VARIANT], "arm": arm, "width": plan.WIDTHS[k],
                             "log2_lr": lr, "seed": seed, plan.LOSS: float(value) if math.isfinite(value) else None})

    blocks = []
    for k, width in enumerate(plan.WIDTHS):
        try:
            run(k, plan.registered(rows, VARIANT, arm, width), [1])
            while beyond := plan.extension(rows, VARIANT, arm, width):
                run(k, beyond, [1])
            blocks.append(plan.block(rows, VARIANT, arm, width))
        except (plan.BeyondGrid, plan.Diverged):
            blocks.append(None)
    for k, block in enumerate(blocks):
        if block is not None:
            run(k, block, plan.COMPARED[:n])
    return rows, blocks


def fixed(law, n, arm, loss):
    """(passed, blocks: None at a width without one, rows, tested) of the shipped gate at n compared seeds and the
    whole level (`plan.width_gate`) on `runs`."""
    rows, blocks = runs(law, n, arm, loss)
    with _none():
        verdict, _, _, tested = plan.width_gate(rows, VARIANT, arm, plan.COMPARED[:n], verdicts.DRIFT_LEVELS)
    return verdict in ("PASS", "beyond grid, consistent"), blocks, rows, tested


def decide(law, looks, arm, loss):
    """`coupled_optimum.GateDesign.decide`: (passed, blocks, index of the stopping look in ``looks``) of `sequential` at
    the registered `plan.LOOKS`, or of `fixed` at the whole level for one look (n,); no other schedule has demos'
    levels. A width without a block of 3 points (decided without the test) gets the law's whole offsets, so
    `coupled_optimum.gate_rates` can read a truth; `seed_design` leaves such draws out of the size."""
    looks = tuple(looks)
    if looks == plan.LOOKS:
        passed, n, blocks = sequential(law, arm, loss)
        look = plan.LOOKS.index(n)
    elif len(looks) == 1:
        passed, blocks, _, _ = fixed(law, looks[0], arm, loss)
        look = 0
    else:
        raise ValueError(f"looks {looks}: the demos register {plan.LOOKS} and the whole level of one look only")
    return passed, [list(centre(arm) + law.offsets) if b is None or len(b) < 3 else b for b in blocks], look


def sequential(law, arm, loss):
    """(passed, the compared seeds spent, blocks: None at a width without one) of the shipped looks (`plan.look`, its
    verdict at the stopping look's `plan.look_levels`) on `runs` at every look's seeds."""
    rows, blocks = runs(law, plan.LOOKS[-1], arm, loss)
    with _none():
        n = plan.look(rows, VARIANT, arm)
        verdict = plan.width_gate(rows, VARIANT, arm, plan.COMPARED[:n], plan.look_levels(n))[0]
    return verdict in ("PASS", "beyond grid, consistent"), n, blocks


def _none():
    """`plan.expected_drift` with "undetermined" (no test) read as "none"."""
    registered = plan.expected_drift
    return mock.patch.object(plan, "expected_drift",
                             lambda variant, arm: {"undetermined": "none"}.get(found := registered(variant, arm), found))


def centre(arm):
    """The proxy's registered grid centre: the law's offset 0."""
    return float(np.mean(plan.registered([], VARIANT, arm, plan.PROXY)))


PROXY_REACH = plan.POINTS["proxy"] // 2 + EXTENSION    # the proxy grid's half and its extensions
REACH = PROXY_REACH + plan.POINTS["width"] // 2 + EXTENSION    # then a width grid's and its
DESIGN = coupled_optimum.GateDesign(
    plan.TAU, plan.WIDTHS, np.asarray(plan.registered([], VARIANT, "engine", plan.PROXY)) - centre("engine"),
    verdicts.STEP * np.arange(-REACH, REACH + 1), centre, lambda: plan.LOOKS, decide)


def table(laws, reps, null_reps, seed):
    """Per law: `law_count`'s seeds for verdicts.POWER, then `calibration_rows` of the registered looks."""
    found = coupled_optimum.calibration_counts(laws, reps, seed=seed, design=DESIGN)
    rows = coupled_optimum.calibration_rows(laws, reps, null_reps, seed=seed, design=DESIGN)
    lines = [f"| law | seeds for {verdicts.POWER} power [band] " + coupled_optimum.CALIBRATION_HEADER[len("| law "):],
             "|---" * coupled_optimum.CALIBRATION_HEADER.count("|") + "|"]
    for law, row in zip(laws, rows):
        count = found[law]
        cell = f"> {coupled_optimum.COUNT_CAP}" if count is None else f"{count['n']} {count['band']}"
        lines.append(f"| {law} | {cell} " + row[len(f"| {law} "):])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--null-reps", type=int, default=coupled_optimum.NULL_REPS)
    parser.add_argument("--laws", nargs="+", choices=LAWS, default=LAWS)
    args = parser.parse_args(argv)
    print(f"τ = {DESIGN.tau:.4g}, curves at log₂ {np.log2(DESIGN.widths).tolist()}, {args.reps} draws "
          f"({args.null_reps} per size cell), seed {args.seed}; looks at compared seeds "
          f"{' / '.join(map(str, plan.LOOKS))}\n")
    print(table(args.laws, args.reps, args.null_reps, args.seed) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
