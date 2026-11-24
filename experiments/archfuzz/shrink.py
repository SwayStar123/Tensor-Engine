"""Shrink each failure bucket of a fuzz run to a minimal module with the same signature.

    python -m experiments.archfuzz.shrink results/archfuzz/master --jobs 4      # writes buckets.json
    python -m experiments.archfuzz.shrink --repro '<spec json>' --optimizer adam
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from collections.abc import Callable
from pathlib import Path

import torch

from experiments.fuzz.shrink import ddmin

from . import report, run, synth

CALLS = 80      # a shrink's budget of outcome evaluations; past it the smallest module found so far stands


def shrink(spec, fails: Callable) -> object:
    """A minimal spec on which ``fails`` holds: pieces dropped (`ddmin` over `synth.removable`), then one-step
    simplifications taken greedily, until neither changes it. An ill-typed restriction counts as passing."""
    seen = {}

    def test(candidate) -> bool:
        key = synth.to_json(candidate)
        if key not in seen:
            seen[key] = fails(candidate)
        return seen[key]

    def restricted(keep) -> bool:
        try:
            return test(synth.restricted(spec, set(keep)))
        except synth.SpecError:
            return False

    visited = {spec}        # a simplification never returns to a spec already held
    while True:
        smaller = synth.restricted(spec, set(ddmin(synth.removable(spec), restricted)))
        while (simpler := next((s for s in synth.simplified(smaller) if s not in visited and test(s)), None)):
            visited.add(simpler)
            smaller = simpler
        if smaller == spec:
            return spec
        spec = smaller


def same_failure(signature: str, optimizer: str | None, calls: int = CALLS) -> Callable:
    """Whether a spec's outcome has ``signature``, for at most ``calls`` evaluations (then no spec does)."""
    left = [calls]

    def fails(spec) -> bool:
        if left[0] == 0:
            return False
        left[0] -= 1
        return run.outcome_of(spec, optimizer).get("signature") == signature
    return fails


def _smallest(records: list[dict], bucket: dict) -> dict:
    members = [r for r in records if r["seed"] in bucket["seeds"] and "spec" in r]
    return min(members, key=lambda r: (len(synth.removable(synth.from_json(r["spec"]))), r["seed"]), default=None)


def minimal(task: tuple) -> dict:
    """One bucket's minimal repro, from its smallest module under the optimizer that met it most."""
    signature, bucket, record = task
    torch.set_num_threads(1)
    optimizer = max(sorted(bucket["optimizers"]), key=bucket["optimizers"].get, default=None)
    entry = {"signature": signature, "kind": bucket["kind"], "modules": len(bucket["seeds"]),
             "seeds": sorted(bucket["seeds"])[:10], "optimizers": dict(bucket["optimizers"]), "optimizer": optimizer}
    if record is None:      # the synthesizer itself failed: no spec to shrink
        return entry
    spec = synth.from_json(record["spec"])
    fails = same_failure(signature, optimizer)
    if fails(spec):         # a failure that does not reproduce is listed unshrunk, and says so
        spec = shrink(spec, fails)
    outcome = run.outcome_of(spec, optimizer, first_seed=2000) if bucket["kind"] == "miss" else run.outcome_of(
        spec, optimizer)
    return entry | {"spec": synth.to_json(spec), "describe": synth.describe(spec), "from_seed": record["seed"],
                    "reproduces": outcome.get("signature") == signature, "outcome": outcome}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--repro", help="a spec's JSON: print its outcome")
    parser.add_argument("--optimizer")
    args = parser.parse_args()
    if args.repro:
        spec = synth.from_json(args.repro)
        print(synth.describe(spec))
        print(json.dumps(run.outcome_of(spec, args.optimizer), indent=1))
    else:
        records = run.read(args.out)
        tasks = [(signature, bucket, _smallest(records, bucket))
                 for signature, bucket in report.buckets(records).items()]
        with multiprocessing.get_context("forkserver").Pool(args.jobs, maxtasksperchild=1) as pool:
            entries = list(pool.imap(minimal, tasks))
        (args.out / "buckets.json").write_text(json.dumps(entries, indent=1))
        for entry in entries:
            print(f"{entry['modules']:4d}  {entry['signature']}  reproduces={entry.get('reproduces')}")
