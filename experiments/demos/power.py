"""Gate 2.1's size and power at the demos' designs (PROTOCOL.md, "Statistics"): the release's calibration laws through
`plan`'s runs and `analyze.drift_test`, for the width drift (`plan.WIDTHS`, `plan.TAU`) and the granularity pair's
cross-variant optimum (A's and B's proxy curves on log₂ granularity, `verdicts.drift_tolerance` of its octaves). The
engine refuses the granularity pair's variants at DEPTH 4 today (`plan.refused`), so the pair's table holds only if they
come to derive.

    python -m experiments.demos.power [--designs width pair] [--reps 200] [--seed 7] [--counts 16 40] [--laws cubic ...]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import coupled_optimum, verdicts
from experiments.demos import analyze, plan

LAWS = ("cubic", "edge", "quartic", "mnar", "diverge")
VARIANT = "qk"    # the width design's runs carry one variant's shape so `plan` reads them as one cell
PAIR = plan.PAIRS["granularity"]    # the one pair with a predicted cross-variant optimum
EXPECTED = {"engine": "fixed", "sp": "falls"}    # `coupled_optimum.gate_rates`' tests, by arm
EXTENSION = 2 * plan.EXTENSION_ROUNDS    # the most points `plan.extension` adds past an edge


def decider(cells, tau, beyond_decides):
    """``decide`` of a `coupled_optimum.GateDesign` whose curve k is ``cells[k]`` = (variant, width), read along the
    law's log₂ widths: `analyze.drift_test` at ``tau`` (as `analyze.width_verdicts` / `pair_verdicts`) on `plan`'s
    runs, seed 1 on each cell's registered grid (in order: the wider grids centre on the proxy optimum) plus
    `plan.extension` until it adds none, compared seeds 2..n + 1 (for `plan.compared`) on `plan.block`, read by
    `analyze.curve`. A `plan.BeyondGrid` passes where ``beyond_decides`` and its side is the expected drift's
    (`analyze.CONSISTENT`, as `width_verdicts`), else fails (`pair_verdicts`: undetermined); its blocks are then the
    law's whole offsets, so the truth is the law's own argmin."""
    def decide(law, n, arm, loss):
        if len(law.widths) != len(cells):
            raise ValueError(f"{len(law.widths)} curves for the design's {len(cells)} cells")
        try:
            return _decide(law, n, arm, loss)
        except plan.BeyondGrid as beyond:
            passed = beyond_decides and analyze.CONSISTENT.get(EXPECTED[arm]) == beyond.side
            return passed, [list(centre(arm) + law.offsets)] * len(cells), None

    def _decide(law, n, arm, loss):
        rows = []

        def run(k, lrs, seeds):
            variant, width = cells[k]
            for seed in seeds:
                for lr in lrs:
                    value = loss(k, lr, seed)
                    rows.append({"stage": "W", **plan.VARIANTS[variant], "arm": arm, "width": width, "log2_lr": lr,
                                 "seed": seed, "val_loss": float(value) if math.isfinite(value) else None})

        for k, (variant, width) in enumerate(cells):
            run(k, plan.registered(rows, variant, arm, width), [1])
            while beyond := plan.extension(rows, variant, arm, width):
                run(k, beyond, [1])
        compared = tuple(range(2, n + 2))
        blocks = [plan.block(rows, variant, arm, width) for variant, width in cells]
        for k, block in enumerate(blocks):
            run(k, block, compared)
        curves = [analyze.curve(rows, variant, arm, width, compared) for variant, width in cells]
        passed = analyze.drift_test(curves, np.log2(law.widths), tau, EXPECTED[arm])[0] == "PASS"
        return passed, blocks, curves if passed else None
    return decide


def centre(arm):
    """The proxy's registered grid centre: the law's offset 0."""
    return float(np.mean(plan.registered([], VARIANT, arm, plan.PROXY)))


def design(axis, cells, tau, reach, beyond_decides):
    """The `coupled_optimum.GateDesign` of ``cells`` (`decider`) at 2^``axis`` (the law's widths), offsets out to
    ``reach`` steps."""
    grid = np.asarray(plan.registered([], VARIANT, "engine", plan.PROXY)) - centre("engine")
    return coupled_optimum.GateDesign(tau, tuple(axis), grid, verdicts.STEP * np.arange(-reach, reach + 1), centre,
                                      decider(cells, tau, beyond_decides))


PROXY_REACH = plan.POINTS["proxy"] // 2 + EXTENSION    # the proxy grid's half and its extensions
GRANULARITY = tuple(plan.VARIANTS[variant]["granularity"] for variant in PAIR)
DESIGNS = {
    "width": design(plan.WIDTHS, [(VARIANT, width) for width in plan.WIDTHS], plan.TAU,
                    PROXY_REACH + plan.POINTS["width"] // 2 + EXTENSION, True),    # then a width grid's and its
    "pair": design(GRANULARITY, [(variant, plan.PROXY) for variant in PAIR],
                   verdicts.drift_tolerance(math.log2(GRANULARITY[1] / GRANULARITY[0])), PROXY_REACH, False),
}


def table(name, laws, reps, seed, counts):
    """Per law under ``DESIGNS[name]``: `law_count`'s seeds for verdicts.POWER, then `calibration_rows` at ``counts``
    compared seeds."""
    found = coupled_optimum.calibration_counts(laws, reps, seed=seed, design=DESIGNS[name])
    rows = coupled_optimum.calibration_rows(laws, counts, reps, seed=seed, design=DESIGNS[name])
    lines = [f"| law | seeds for {verdicts.POWER} power [band] " + coupled_optimum.CALIBRATION_HEADER[len("| law "):],
             "|---" * coupled_optimum.CALIBRATION_HEADER.count("|") + "|"]
    for law, row in zip(laws, rows):
        count = found[law]
        cell = f"> {coupled_optimum.COUNT_CAP}" if count is None else f"{count['n']} {count['band']}"
        lines.append(f"| {law} | {cell} " + row[len(f"| {law} "):])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--counts", type=int, nargs="+", default=[16, 40])
    parser.add_argument("--laws", nargs="+", choices=LAWS, default=LAWS)
    args = parser.parse_args(argv)
    for name in args.designs:
        found = DESIGNS[name]
        print(f"{name}: τ = {found.tau:.4g}, curves at log₂ {np.log2(found.widths).tolist()}, {args.reps} draws, seed "
              f"{args.seed}; compared seeds {' / '.join(map(str, args.counts))} where a cell lists several\n")
        print(table(name, args.laws, args.reps, args.seed, args.counts) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
