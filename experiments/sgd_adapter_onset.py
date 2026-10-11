"""Finite-width check of the frozen adapter stack's SGD near-saddle onset.

The observable is the first residual-block change to exceed an O(1) threshold.  The
test statistic is its within-seed slope against log2(width); its permutation null
shuffles widths independently within seeds. Two fixed alternative thresholds report
sensitivity of the conclusion to the crossing definition.

    python -m experiments.sgd_adapter_onset
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiments.frozen_adapter_widths import BASE, fine_tune
from experiments.tp_frozen_order import adapters
from tensor_engine import SGD, derive_for

OUT = Path(__file__).resolve().parents[1] / "results" / "sgd_adapter_onset.json"


def crossing(values: list[float], threshold: float) -> int | None:
    return next((step for step, value in enumerate(values, 1) if value >= threshold), None)


def slope_statistic(widths: list[int], onsets: list[list[int]]) -> float:
    x = np.log2(widths)
    return float(np.mean([np.polyfit(x, row, 1)[0] for row in onsets]))


def permutation_p(widths: list[int], onsets: list[list[int]]) -> float:
    """Exact independent-within-seed permutation null for a positive slope."""
    observed = slope_statistic(widths, onsets)
    x = np.log2(widths)
    x = x - x.mean()
    denominator = np.dot(x, x)
    permutations = tuple(itertools.permutations(range(len(widths))))
    null = [np.array([np.dot(x, np.asarray(row)[list(order)]) / denominator for order in permutations])
            for row in onsets]
    exceed = sum(sum(values) >= len(onsets) * observed - 1e-12 for values in itertools.product(*null))
    return float(exceed / len(permutations) ** len(onsets))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--pre-steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    torch.set_num_threads(4)
    derivation = derive_for(adapters(), SGD)
    traces: dict[int, dict[int, list[float]]] = {}
    for seed in args.seeds:
        traces[seed] = {}
        for width in args.widths:
            ratio = width / BASE["d_model"]
            steps = fine_tune(derivation, SGD, ratio, seed, args.steps, args.pre_steps, 0.5, 0.5)
            traces[seed][width] = [row[("res", 0)] for row in steps]

    thresholds = [args.threshold / 2, args.threshold, args.threshold * 2]
    report = {}
    for threshold in thresholds:
        onsets = [[crossing(traces[s][w], threshold) for w in args.widths] for s in args.seeds]
        if any(value is None for row in onsets for value in row):
            raise RuntimeError(f"res@0 did not cross {threshold:g} within {args.steps} steps")
        complete = [[int(value) for value in row] for row in onsets]
        report[str(threshold)] = {
            "onsets": complete,
            "steps_per_doubling": slope_statistic(args.widths, complete),
            "permutation_p": permutation_p(args.widths, complete),
        }
    early_ratios = []
    growth_by_seed = []
    for seed in args.seeds:
        seed_ratios = []
        for width in args.widths:
            values = traces[seed][width]
            seed_ratios.extend(b / a for a, b in zip(values[1:5], values[2:6]) if a > 0)
        growth_by_seed.append(float(np.median(seed_ratios)))
        early_ratios.extend(seed_ratios)
    result = {
        "widths": args.widths,
        "seeds": args.seeds,
        "growth_median_steps_3_to_6": float(np.median(early_ratios)),
        "growth_median_by_seed": growth_by_seed,
        "thresholds": report,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
