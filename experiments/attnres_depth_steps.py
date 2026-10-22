"""Measure selected AttnRes depth-change errors at steps 5/20/50 for Adam and Muon against a paired finite-depth null;
the prediction is zero target-minus-null error, rejected when its three-seed 95% interval excludes zero, while an
injected depth^-2 branch must reject at every point as the power criterion; expected GPU runtime is about 3 hours per
optimizer."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from tensor_engine.calculus import ADAM, MUON
from tensor_engine.exponents import Mono
from tensor_engine.primitives.depth_read import ATTNRES_BASE, _expected, attnres_graph
from tensor_engine.validate import conformance

OPERATING_STEPS = (5, 20, 50)


def _errors(graph, optimizer, step, seed, ratios=(1, 2, 4), batch=4, seq=16):
    checks = conformance(
        graph, optimizer, "depth", ratios=ratios, base=dict(ATTNRES_BASE),
        base_depth={"stack": 2}, batch=batch, seq=seq, seeds=1, seed_offset=seed,
        gradient_scale="init", step=step,
    )
    selected = {key[2] for key, _ in _expected() if len(key) == 3 and key[:2] == ("depth", "delta")}
    return {check.name: check.error for check in checks
            if check.quantity == "delta" and check.name in selected}


def calibrated_changes(target, null):
    """Paired three-seed contrasts and 95% t intervals, with the matched null removing finite-depth bias."""
    if not target or not null:
        raise ValueError("calibration requires at least one selected change")
    if target.keys() != null.keys():
        raise ValueError("target and null must contain the same changes")
    out = {}
    for name in target:
        if len(target[name]) != 3 or len(null[name]) != 3:
            raise ValueError(f"{name}: calibration requires three paired seeds")
        if not all(math.isfinite(value) for value in (*target[name], *null[name])):
            raise ValueError(f"{name}: calibration errors must be finite")
        differences = [value - reference for value, reference in zip(target[name], null[name])]
        mean = sum(differences) / len(differences)
        variance = sum((value - mean) ** 2 for value in differences) / (len(differences) - 1)
        half_width = 4.303 * math.sqrt(variance / len(differences))
        out[name] = (mean, half_width, abs(mean) > half_width)
    return out


def calibrate_operating_point(target, null, violation):
    """Calibrate the target and power control over one identical, nonempty change set."""
    if not target or target.keys() != null.keys() or target.keys() != violation.keys():
        raise ValueError("target, null, and violation must contain the same nonempty changes")
    return calibrated_changes(target, null), calibrated_changes(violation, null)


def parse_steps(parser: argparse.ArgumentParser, value: str) -> tuple[int, ...]:
    """Validate the fixed preregistered production schedule."""
    if not value:
        parser.error("--steps must contain distinct positive steps")
    try:
        steps = tuple(int(step) for step in value.split(","))
    except ValueError:
        parser.error("--steps must be a comma-separated list of integers")
    if not steps or any(step <= 0 for step in steps):
        parser.error("--steps must contain distinct positive steps")
    if len(set(steps)) != len(steps):
        parser.error("--steps must contain distinct positive steps")
    return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=("adam", "muon"), required=True)
    parser.add_argument("--steps", default="5,20,50")
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    requested_steps = parse_steps(parser, args.steps)
    if not args.smoke and requested_steps != OPERATING_STEPS:
        parser.error("production --steps must be 5,20,50")
    optimizer = {"adam": ADAM, "muon": MUON}[args.optimizer]
    steps = (1,) if args.smoke else requested_steps
    seeds = range(1) if args.smoke else range(3)
    records = []
    for step in steps:
        target, null, violation = defaultdict(list), defaultdict(list), defaultdict(list)
        for seed in seeds:
            kw = {"ratios": (1, 2), "batch": 1, "seq": 2} if args.smoke else {}
            for name, error in _errors(attnres_graph(), optimizer, step, seed, **kw).items():
                target[name].append(error)
            # The engine-derived branch multiplier is the matched conforming control. It has the same model,
            # batches, depths, selected step and optimizer, isolating seed spread and finite-depth slope bias.
            for name, error in _errors(attnres_graph(branch_scale=None), optimizer, step, seed, **kw).items():
                null[name].append(error)
            for name, error in _errors(attnres_graph(branch_scale=Mono.of(depth=-2)), optimizer, step, seed, **kw).items():
                violation[name].append(error)
        if args.smoke:
            records.append({"optimizer": args.optimizer, "step": step, "target": dict(target),
                            "null": dict(null), "violation": dict(violation)})
            continue
        result, power = calibrate_operating_point(target, null, violation)
        if not all(value[2] for value in power.values()):
            missed = [name for name, value in power.items() if not value[2]]
            raise RuntimeError(f"power control did not fire at {args.optimizer} step {step}: {missed}")
        fired = {name: values for name, values in result.items() if values[2]}
        print(f"{args.optimizer} step={step} calibrated={len(fired)}/{len(result)}")
        print(" ".join(f"{name}:{mean:+.3f}+-{half_width:.3f}" for name, (mean, half_width, _) in fired.items()))
        records.append({"optimizer": args.optimizer, "step": step, "calibrated": result, "power": power})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records))


if __name__ == "__main__":
    main()
