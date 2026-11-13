"""Gate 2.1's size and power at the demos' design (PROTOCOL.md, "Statistics"): the release's calibration laws through
`plan`'s runs and `analyze.width_verdicts`, at `plan.TAU` and `plan.WIDTHS`.

    python -m experiments.demos.power [--reps 200] [--seed 7] [--counts 16 40] [--laws cubic ...]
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
from experiments.demos import analyze, plan

LAWS = ("cubic", "edge", "quartic", "mnar", "diverge")
VARIANT = "qk"    # the simulated runs carry one variant's shape so `plan` reads them as one cell
EXPECTED = {"engine": "fixed", "sp": "falls"}    # `coupled_optimum.gate_rates`' tests, by arm
EXTENSION = 2    # `plan.extension`'s points past an edge


def decision(law, n, arm, loss):
    """`analyze.drift_test` over `plan.WIDTHS` (as `analyze.width_verdicts`) on `plan`'s runs: seed 1 on each width's
    registered grid (the proxy's first: the wider grids centre on its optimum) plus `plan.extension`, compared seeds
    2..n + 1 (standing in for `plan.COMPARED`) on `plan.block`, read by `analyze.curve`."""
    if law.widths != plan.WIDTHS:
        raise ValueError(f"the demos run widths {plan.WIDTHS}, not {law.widths}")
    rows = []

    def run(width, lrs, seeds):
        for seed in seeds:
            for lr in lrs:
                value = loss(plan.WIDTHS.index(width), lr, seed)
                rows.append({"stage": "W", **plan.VARIANTS[VARIANT], "arm": arm, "width": width, "log2_lr": lr,
                             "seed": seed, "val_loss": float(value) if math.isfinite(value) else None})

    for width in plan.WIDTHS:
        run(width, plan.registered(rows, VARIANT, arm, width), [1])
        run(width, plan.extension(rows, VARIANT, arm, width), [1])
    compared = tuple(range(2, n + 2))
    blocks = [plan.block(rows, VARIANT, arm, width) for width in plan.WIDTHS]
    for width, block in zip(plan.WIDTHS, blocks):
        run(width, block, compared)
    with mock.patch.object(plan, "COMPARED", compared):
        curves = [analyze.curve(rows, VARIANT, arm, width) for width in plan.WIDTHS]
    passed = analyze.drift_test(curves, np.log2(plan.WIDTHS), plan.TAU, EXPECTED[arm])[0] == "PASS"
    return passed, blocks, curves if passed else None


def centre(arm):
    """The proxy's registered grid centre: the law's offset 0."""
    return float(np.mean(plan.registered([], VARIANT, arm, plan.PROXY)))


# a run's offset reaches the proxy grid's half, its extension, then a width grid's half and its extension
REACH = plan.POINTS["proxy"] // 2 + plan.POINTS["width"] // 2 + 2 * EXTENSION
DESIGN = coupled_optimum.GateDesign(
    plan.TAU, plan.WIDTHS, np.asarray(plan.registered([], VARIANT, "engine", plan.PROXY)) - centre("engine"),
    verdicts.STEP * np.arange(-REACH, REACH + 1), centre, decision)


def table(laws, reps, seed, counts):
    """Per law: `law_count`'s seeds for verdicts.POWER, then `calibration_rows` at ``counts`` compared seeds."""
    found = coupled_optimum.calibration_counts(laws, reps, seed=seed, design=DESIGN)
    rows = coupled_optimum.calibration_rows(laws, counts, reps, seed=seed, design=DESIGN)
    lines = [f"| law | seeds for {verdicts.POWER} power [band] " + coupled_optimum.CALIBRATION_HEADER[len("| law "):],
             "|---" * coupled_optimum.CALIBRATION_HEADER.count("|") + "|"]
    for name, row in zip(laws, rows):
        count = found[name]
        cell = f"> {coupled_optimum.COUNT_CAP}" if count is None else f"{count['n']} {count['band']}"
        lines.append(f"| {name} | {cell} " + row[len(f"| {name} "):])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--counts", type=int, nargs="+", default=[16, 40])
    parser.add_argument("--laws", nargs="+", choices=LAWS, default=LAWS)
    args = parser.parse_args(argv)
    print(f"τ = {plan.TAU:.4g}, widths {plan.WIDTHS}, {args.reps} draws, seed {args.seed}; compared seeds "
          f"{' / '.join(map(str, args.counts))} where a cell lists several\n")
    print(table(args.laws, args.reps, args.seed, args.counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
