"""Calibrate selected-step AttnRes depth changes against a matched finite-depth null."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.calculus import ADAM, MUON
from tensor_engine.primitives.depth_read import ATTNRES_KWARGS, _deviations, attnres_graph
from tensor_engine.validate import BASE_EPS, conformance


def selected():
    """The changes the AttnRes case expects to deviate along depth (`depth_read._deviations`)."""
    return {d.name for d in _deviations(("depth",), dict(ATTNRES_KWARGS)) if d.quantity == "delta"}


def _errors(graph, optimizer, step, seed):
    kwargs = {**dict(ATTNRES_KWARGS), "seeds": 1}
    checks = conformance(graph, optimizer.with_base(eps=BASE_EPS), "depth", ratios=(1, 2, 4), seed_offset=seed,
                         step=step, **kwargs)
    names = selected()
    return {check.name: check.error for check in checks if check.quantity == "delta" and check.name in names}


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
        print(f"{args.optimizer} step={step} calibrated={len(fired)}/{len(result)}")
        print(" ".join(f"{name}:{mean:+.3f}+-{half_width:.3f}" for name, (mean, half_width, _) in fired.items()))


if __name__ == "__main__":
    main()
