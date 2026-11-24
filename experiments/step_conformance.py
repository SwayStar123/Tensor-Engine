"""Gate 2.1's step test simulated on the shipped engine path (release PROTOCOL "Gate 2.1, step conformance"): per
repetition, `validate.conformance` along width at one update, unplanted and with one parameter's lr exponent moved by
±`verdicts.PLANTED`, read by `verdicts.step_conformance` and `verdicts.step_control`. Prints per update: the unplanted
pass rate, each control's firing rate, and the reads' seed-slope sd (the spread the power rule reads).

    python -m experiments.step_conformance [--reps 10] [--seeds 6]
"""
from __future__ import annotations

import argparse
import dataclasses
import statistics

from tensor_engine import Mono, validate
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo.models import mlp
from experiments import verdicts

RATIOS = (1, 2, 4, 8)
BASE = {"in": 32, "hidden": 128, "out": 32}


def planted_param(graph):
    """The first hidden-to-hidden matrix: every dim of it grows with width (structure, not a name)."""
    return next(name for name, p in graph.params.items()
                if all(d.size.get("width") for d in (*p.out_dims, *p.in_dims)))


def reads(planted=0, *, step, seeds, offset):
    """The reads' (each parameter's output) `validate.Check`s, the planted parameter's lr exponent moved by ``planted``."""
    graph = mlp(depth=3, biases=False)
    name = planted_param(graph)

    def edit(rules):
        rules[name] = dataclasses.replace(rules[name], lr=rules[name].lr + Mono.of(width=planted))
        return rules

    checks = validate.conformance(graph, ADAM, "width", ratios=RATIOS, base=BASE, batch=8, seq=1, seeds=seeds,
                                  step=step, seed_offset=offset, edit_rules=edit if planted else None)
    return [c for c in checks if c.quantity == "delta" and graph.tensors[c.name].producer.param is not None]


def simulate(reps, seeds, step):
    passed, fired, spread = 0, {1: 0, -1: 0}, []
    for rep in range(reps):
        offset = rep * seeds
        checks = reads(step=step, seeds=seeds, offset=offset)
        passed += verdicts.step_conformance(checks)["shown"]
        spread += [c.se * seeds**0.5 for c in checks]
        for side in fired:
            planted = next(c for c in reads(side * verdicts.PLANTED, step=step, seeds=seeds, offset=offset)
                           if c.name == planted_param(mlp(depth=3, biases=False)))
            fired[side] += verdicts.step_control(planted, side * verdicts.PLANTED)
    return {"pass": passed / reps, "fires +": fired[1] / reps, "fires −": fired[-1] / reps,
            "slope sd": statistics.median(spread)}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args(argv)
    for step in (1, 8):
        print(f"update {step}:", simulate(args.reps, args.seeds, step))


if __name__ == "__main__":
    main()
