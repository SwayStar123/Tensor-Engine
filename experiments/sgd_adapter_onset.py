"""Measure finite-width SGD onset in the frozen adapter stack."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frozen_adapter_widths import BASE, fine_tune
from experiments.tp_frozen_order import adapters
from tensor_engine import SGD, derive_for

OUT = Path(__file__).resolve().parents[1] / "results" / "sgd_adapter_onset.json"


def crossing(values: list[float], threshold: float) -> int | None:
    return next((step for step, value in enumerate(values, 1) if value >= threshold), None)


def onset_by_width(
    onsets: list[list[int]], widths: list[int]
) -> dict[int, dict[str, int | float | list[int]]]:
    """Summarise crossing times separately at each width."""
    if not onsets or not widths or any(len(row) != len(widths) for row in onsets):
        raise ValueError(f"each seed needs one onset per width {widths}, got {onsets}")
    return {
        width: {
            "median": float(np.median(by_seed)),
            "seed_range": [min(by_seed), max(by_seed)],
            "by_seed": by_seed,
        }
        for width, by_seed in zip(widths, map(list, zip(*onsets)))
    }


def growth_by_width(
    traces: dict[int, dict[int, list[float]]], widths: list[int], seeds: list[int]
) -> dict[int, dict[str, float | list[float]]]:
    """Summarise early geometric growth separately at each width."""
    estimates = {}
    for width in widths:
        by_seed = []
        for seed in seeds:
            values = traces[seed][width]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"growth at width {width} seed {seed} has non-finite values {values}")
            if len(values) < 6:
                raise ValueError(f"growth over steps 3-6 needs 6 steps, width {width} seed {seed} has {len(values)}")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--pre-steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    if args.steps < 6:
        parser.error("--steps must be at least 6 (growth is measured over steps 3-6)")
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
        report[str(threshold)] = onset_by_width(complete, args.widths)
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
