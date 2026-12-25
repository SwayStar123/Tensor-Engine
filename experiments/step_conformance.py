"""Gate 2.1's step test simulated on the shipped engine path (release PROTOCOL "Gate 2.1, step conformance"): per
repetition, `validate.conformance` along width at one update, unplanted and with one parameter's lr exponent moved by
±`verdicts.PLANTED`, read by `verdicts.step_conformance` and `verdicts.step_control`. Prints per update: the unplanted
pass rate, each control's firing rate, and the reads' seed-slope sd (the spread the power rule reads); with --power,
the seeds `bounds_power` needs at the release's 64 reads × 4 updates.

    python -m experiments.step_conformance [--reps 10] [--seeds 6] [--power]
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from tensor_engine import Mono, validate
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo.models import mlp
from experiments import verdicts

RATIOS = (1, 2, 4, 8)
BASE = {"in": 32, "hidden": 128, "out": 32}


def planted_param(graph):
    """The first hidden-to-hidden matrix: every dim of it grows with width (structure, not a name)."""
    return next(name for name, p in graph.params.items()
                if p.out_dims and p.in_dims and all(d.size.get("width") for d in (*p.out_dims, *p.in_dims)))


def reads(graph, planted=0, *, step, seeds, offset):
    """{parameter: the `validate.Check` of its output's change}, `planted_param`'s lr exponent moved by ``planted``."""
    name = planted_param(graph)

    def edit(rules):
        rules[name] = dataclasses.replace(rules[name], lr=rules[name].lr + Mono.of(width=planted))
        return rules

    checks = validate.conformance(graph, ADAM, "width", ratios=RATIOS, base=BASE, batch=8, seq=1, seeds=seeds,
                                  step=step, seed_offset=offset, edit_rules=edit if planted else None)
    return {graph.tensors[c.name].producer.param.name: c for c in checks
            if c.quantity == "delta" and graph.tensors[c.name].producer.param is not None}


def simulate(reps, seeds, step):
    graph = mlp(depth=3, biases=False)
    name = planted_param(graph)
    passed, fired, spread = 0, {1: 0, -1: 0}, []
    for rep in range(reps):
        offset = rep * seeds
        checks = reads(graph, step=step, seeds=seeds, offset=offset).values()
        passed += verdicts.step_conformance(checks)["shown"]
        spread += [c.se * seeds**0.5 for c in checks]
        for side in fired:
            planted = reads(graph, side * verdicts.PLANTED, step=step, seeds=seeds, offset=offset)[name]
            fired[side] += verdicts.step_control(planted, side * verdicts.PLANTED)
    return {"pass": passed / reps, "fires +": fired[1] / reps, "fires −": fired[-1] / reps,
            "slope sd": statistics.median(spread)}


def seeds_for(tests, error, spread, power=verdicts.POWER):
    """The least seeds at which `verdicts.bounds_power` of ``tests`` reads at |error| ``error`` (each side of the TOST
    one bound) reaches ``power`` at slope sd ``spread``."""
    seeds = 3
    while verdicts.bounds_power([error, -error] * tests, float(verdicts.STEP_MARGIN), spread, seeds,
                                verdicts.LEVEL) < power:
        seeds += 1
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--power", action="store_true", help="only the seed counts at the release's 64 reads x 4 updates")
    args = parser.parse_args(argv)
    if args.power:
        for spread in (0.03, 0.1):
            print(f"slope sd {spread}:", {error: seeds_for(256, error, spread) for error in (0.0, 0.035, 0.07)})
        return
    for step in (1, 8):
        print(f"update {step}:", simulate(args.reps, args.seeds, step))


if __name__ == "__main__":
    main()
