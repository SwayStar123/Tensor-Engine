"""CLI for :func:`tensor_engine.validate.module_conformance`.

    python -m experiments.coord_check_frontend --arch hdit
"""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frontend_probes import PROBES
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import module_conformance, off


# Finite-size allowance (`validate.off`) of a probe's small widths: subleading 1/sqrt(n) terms bend the fitted slopes;
# below `validate.SHIFT` by enough that the power rule resolves a half-unit shift at tens of seeds.
FINITE_SIZE = 0.25


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="hdit")
    parser.add_argument("--widths", default="32,64,128")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    widths = [int(width) for width in args.widths.split(",")]
    if len(widths) < 3:
        parser.error("--widths must contain at least three widths")
    task = PROBES[args.arch]
    traced = trace(task.build, task.example, (widths[0], widths[1]), task.layouts)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    checks = module_conformance(task.build, task.example, traced, derivation, rules, ADAM,
                                ratios=tuple(width / widths[0] for width in widths), seeds=args.seeds,
                                steps=args.steps, base_lr=args.lr, device=args.device)
    failures = []
    for axis, axis_checks in checks.items():
        print(axis)
        for check in axis_checks:
            print(f"  {check}")
        failures += off(axis_checks, FINITE_SIZE)
    if failures:
        print(f"FAILED: {len(failures)} checks off by more than {FINITE_SIZE} + k se (or underpowered: raise --seeds)")
        raise SystemExit(1)
    print(f"PASS: all {sum(map(len, checks.values()))} checks are within {FINITE_SIZE} + k se")


if __name__ == "__main__":
    main()
