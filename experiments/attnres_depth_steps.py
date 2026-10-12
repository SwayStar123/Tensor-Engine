"""Calibrate selected-step AttnRes depth changes against a matched finite-depth null."""
import argparse
import math
from collections import defaultdict

from tensor_engine.calculus import ADAM, MUON
from tensor_engine.primitives.depth_read import ATTNRES_BASE, _expected, attnres_graph
from tensor_engine.validate import conformance


def _errors(graph, optimizer, step, seed):
    checks = conformance(
        graph, optimizer, "depth", ratios=(1, 2, 4), base=dict(ATTNRES_BASE),
        base_depth={"stack": 2}, batch=4, seq=16, seeds=1, seed_offset=seed,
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
    args = parser.parse_args()
    optimizer = {"adam": ADAM, "muon": MUON}[args.optimizer]
    for step in (int(value) for value in args.steps.split(",")):
        target, null = defaultdict(list), defaultdict(list)
        for seed in range(3):
            for name, error in _errors(attnres_graph(), optimizer, step, seed).items():
                target[name].append(error)
            # The engine-derived branch multiplier is the matched conforming control. It has the same model,
            # batches, depths, selected step and optimizer, isolating seed spread and finite-depth slope bias.
            for name, error in _errors(attnres_graph(branch_scale=None), optimizer, step, seed).items():
                null[name].append(error)
        result = calibrated_changes(target, null)
        fired = {name: values for name, values in result.items() if values[2]}
        # A one-exponent injected contrast must fire every instance of the same calibrated detector.
        fire_control = calibrated_changes(
            {name: [value + 1 for value in values] for name, values in null.items()}, null)
        if not all(values[2] for values in fire_control.values()):
            raise RuntimeError(f"{args.optimizer} step {step}: detector-fire control did not fire")
        print(f"{args.optimizer} step={step} calibrated={len(fired)}/{len(result)} fire_control={len(fire_control)}/{len(fire_control)}")
        print(" ".join(f"{name}:{mean:+.3f}+-{half_width:.3f}" for name, (mean, half_width, _) in fired.items()))


if __name__ == "__main__":
    main()
