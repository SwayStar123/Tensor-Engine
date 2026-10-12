"""Measure finite-width SGD onset in the frozen adapter stack."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.frozen_adapter_widths import BASE, fine_tune
from experiments.tp_frozen_order import adapters
from tensor_engine import SGD, derive_for

OUT = Path(__file__).resolve().parents[1] / "results" / "sgd_adapter_onset.json"
MAX_EXACT_ASSIGNMENTS = 10_000_000


def crossing(values: list[float], threshold: float) -> int | None:
    return next((step for step, value in enumerate(values, 1) if value >= threshold), None)


def slope_statistic(widths: list[int], onsets: list[list[int]]) -> float:
    x = np.log2(widths)
    return float(np.mean([np.polyfit(x, row, 1)[0] for row in onsets]))


def growth_by_width(
    traces: dict[int, dict[int, list[float]]], widths: list[int], seeds: list[int]
) -> dict[int, dict[str, float | list[float]]]:
    """Summarise early geometric growth separately at each width."""
    estimates = {}
    for width in widths:
        by_seed = []
        for seed in seeds:
            values = traces[seed][width]
            denominators = values[1:5]
            for step, value in enumerate(denominators, 2):
                if value <= 0:
                    raise ValueError(
                        f"growth at width {width} seed {seed} step {step} "
                        f"has nonpositive denominator {value}"
                    )
            ratios = [b / a for a, b in zip(denominators, values[2:6])]
            by_seed.append(float(np.median(ratios)))
        estimates[width] = {
            "median": float(np.median(by_seed)),
            "seed_range": [min(by_seed), max(by_seed)],
            "by_seed": by_seed,
        }
    return estimates


def _permutation_distribution(weights: tuple[Fraction, ...], row: list[int]) -> Counter[Fraction]:
    states = {0: Counter({Fraction(): 1})}
    for onset in row:
        next_states: dict[int, Counter[Fraction]] = {}
        for mask, distribution in states.items():
            for position, weight in enumerate(weights):
                bit = 1 << position
                if mask & bit:
                    continue
                target = next_states.setdefault(mask | bit, Counter())
                for score, count in distribution.items():
                    target[score + weight * onset] += count
        states = next_states
    return states[(1 << len(weights)) - 1]


def _validate_exact_test(widths: list[int], onsets: list[list[int]]) -> None:
    if len(widths) < 2 or any(width <= 0 for width in widths):
        raise ValueError("permutation_p requires at least two positive widths")
    if len(set(widths)) < 2:
        raise ValueError("permutation_p requires widths with nonzero log variance")
    if not onsets or any(len(row) != len(widths) for row in onsets):
        raise ValueError("permutation_p requires one onset per width in every seed")
    assignments = math.factorial(len(widths)) ** len(onsets)
    if assignments > MAX_EXACT_ASSIGNMENTS:
        raise ValueError(
            f"permutation_p exact test has {assignments:,} assignments, "
            f"above the supported limit {MAX_EXACT_ASSIGNMENTS:,}"
        )


def permutation_p(widths: list[int], onsets: list[list[int]]) -> float:
    """Exact independent-within-seed permutation null for a positive slope."""
    _validate_exact_test(widths, onsets)
    weights = tuple(Fraction.from_float(float(value)) for value in np.log2(widths))
    observed = sum(weights[index] * onset for row in onsets for index, onset in enumerate(row))
    combined = Counter({Fraction(): 1})
    for row in onsets:
        distribution = _permutation_distribution(weights, row)
        convolution: Counter[Fraction] = Counter()
        for left, count in combined.items():
            for right, other_count in distribution.items():
                convolution[left + right] += count * other_count
        combined = convolution
    exceed = sum(count for score, count in combined.items() if score >= observed)
    return float(exceed / math.factorial(len(widths)) ** len(onsets))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--pre-steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    _validate_exact_test(args.widths, [[0] * len(args.widths) for _ in args.seeds])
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
    result = {
        "widths": args.widths,
        "seeds": args.seeds,
        "growth_steps_3_to_6_by_width": growth_by_width(traces, args.widths, args.seeds),
        "thresholds": report,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
