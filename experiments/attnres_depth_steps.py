"""GPU AttnRes calibration at steps 5/20/50 for Adam and Muon.  It measures paired three-seed depth-slope errors
against a conforming finite-depth null and an executed branch-scale violation.  Prediction: the target intervals
contain zero and every injected violation fires; the null threshold is the paired 95% t interval (t_2=4.303), with
power required at every optimizer/step operating point.  Expected runtime is 4--7 hours on one 24 GB GPU."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from tensor_engine.calculus import ADAM, MUON
from tensor_engine.exponents import Mono
from tensor_engine.primitives.depth_read import ATTNRES_BASE, _expected, attnres_graph
from tensor_engine.validate import conformance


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
    if target.keys() != null.keys():
        raise ValueError("target and null must contain the same changes")
    out = {}
    for name in target:
        if len(target[name]) != 3 or len(null[name]) != 3:
            raise ValueError(f"{name}: calibration requires three paired seeds")
        differences = [value - reference for value, reference in zip(target[name], null[name])]
        mean = sum(differences) / len(differences)
        variance = sum((value - mean) ** 2 for value in differences) / (len(differences) - 1)
        half_width = 4.303 * math.sqrt(variance / len(differences))
        out[name] = (mean, half_width, abs(mean) > half_width)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=("adam", "muon"), required=True)
    parser.add_argument("--steps", default="5,20,50")
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    optimizer = {"adam": ADAM, "muon": MUON}[args.optimizer]
    steps = [1] if args.smoke else [int(value) for value in args.steps.split(",")]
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
        result = calibrated_changes(target, null)
        power = calibrated_changes(violation, null)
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
