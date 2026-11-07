"""Gate 1a.1's measurement under three seed designs: per-seed RMS at every width with independent, registered and
coupled (nested init, common data) randomness across widths."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch

from experiments.release.arms import predicted
from experiments.release.coord import (ARCHS, ARMS, STEPS, WIDTHS, _config, _publish, append_sample, criteria,
                                       gated_positions, load_checkpoint, run_sample)
from experiments.release.train import git_commit, git_edits

# design: (seed of the k-th width from the nominal seed, nested init)
DESIGNS = {
    "independent": (lambda seed, k: seed + 1000 * k, False),
    "registered": (lambda seed, k: seed, False),
    "coupled": (lambda seed, k: seed, True),
}


def measure_designs(args, widths, seeds, designs, checkpoint, done):
    """{design: criteria rows}: every (design, arm, width, seed) sample measured as coord.main does, checkpointed."""
    rows = {design: [] for design in designs}
    for arm in ARMS:
        args.log2_lr = -8 if arm == "engine" else -10
        traced, derivation = predicted(_config(args, args.arch, arm, widths[0], 1, widths))
        positions = gated_positions(_config(args, args.arch, arm, widths[0], 1, widths), traced)
        for design in designs:
            seed_at, nested = DESIGNS[design]
            rms = {}
            for k, width in enumerate(widths):
                samples = []
                for seed in seeds:
                    key = (f"{design}/{arm}", width, seed)
                    if key not in done:
                        cfg = replace(_config(args, args.arch, arm, width, seed_at(seed, k), widths),
                                      nested_init=nested)
                        done[key] = run_sample(args, cfg, traced, positions)
                        append_sample(checkpoint, key, done[key])
                    samples.append(done[key])
                rms[width] = {name: [sample[name] for sample in samples] for name in samples[0]}
            rows[design] += criteria(arm, derivation, widths, rms, args.steps)
    return rows


def log_rms(row, widths):
    """The row's log RMS, seeds x widths, or None where an RMS is not positive."""
    rms = np.array([row["rms"][str(width)] for width in widths], dtype=float).T
    return np.log(rms) if (rms > 0).all() else None


def statistics(logs, widths):
    """Per-width seed variance, cross-width correlation, and seed variance of the log-slope and successive differences
    of a seeds x widths matrix of log RMS (slope: OLS on the log width ratio)."""
    x = np.log(np.asarray(widths, dtype=float) / widths[0])
    slopes = (logs - logs.mean(axis=1, keepdims=True)) @ (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return {"variance": logs.var(axis=0, ddof=1), "correlation": np.corrcoef(logs.T),
            "slope": slopes.var(ddof=1), "differences": np.diff(logs, axis=1).var(axis=0, ddof=1)}


def analyse(record):
    """{(arm, quantity, tensor): {design: statistics}} of a record, with each row's table printed: per design the seed
    variance of log RMS per width, of the log-slope and of each successive difference, then the variance-reduction
    factors independent / coupled and registered / coupled."""
    widths = record["widths"]
    designs = record["designs"]
    out = {}
    for rows in zip(*(designs[design]["criteria"] for design in designs)):
        key = (rows[0]["arm"], rows[0]["quantity"], rows[0]["tensor"])
        logs = {design: log_rms(row, widths) for design, row in zip(designs, rows)}
        if any(value is None for value in logs.values()):
            continue
        stats = out[key] = {design: statistics(value, widths) for design, value in logs.items()}
        print(f"{key[0]:6s} {key[1]:7s} {key[2]}")
        for design, s in stats.items():
            print(f"  {design:12s} var/width {np.array2string(s['variance'], precision=2)}  slope {s['slope']:.2e}  "
                  f"diffs {np.array2string(s['differences'], precision=2)}")
        if "coupled" in stats:
            for other in ("independent", "registered"):
                if other in stats:
                    ratio = stats[other]["differences"] / stats["coupled"]["differences"]
                    print(f"  {other}/coupled: slope x{stats[other]['slope'] / stats['coupled']['slope']:.2f}  diffs "
                          f"{np.array2string(ratio, precision=2)}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    parser.add_argument("--seeds", type=int, required=True, help="seeds 1..N")
    parser.add_argument("--designs", default=",".join(DESIGNS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():     # published atomically: an existing output is complete
        return 0
    widths = [int(value) for value in args.widths.split(",")]
    designs = args.designs.split(",")
    unknown = sorted(set(designs) - set(DESIGNS))
    if unknown:
        parser.error(f"unknown designs {unknown}")
    seeds = range(1, args.seeds + 1)
    checkpoint = output.with_name(output.name + ".partial.jsonl")
    identity = {"arch": args.arch, "widths": widths, "steps": args.steps, "seeds": list(seeds), "designs": designs,
                "device": args.device, "commit": git_commit(), "edits": git_edits()}
    done = load_checkpoint(checkpoint, identity, parser)
    rows = measure_designs(args, widths, seeds, designs, checkpoint, done)
    record = {key: identity[key] for key in ("arch", "widths", "steps", "seeds", "device")}
    record["designs"] = {design: {"criteria": rows[design]} for design in designs}
    analyse(record)
    _publish(output, json.dumps(record, indent=2) + "\n")
    checkpoint.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
