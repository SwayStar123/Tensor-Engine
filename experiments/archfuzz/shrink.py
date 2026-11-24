"""Shrink the failure buckets of a fuzz run (`run`, `metamorphic`) to minimal modules with the same signature.

    python -m experiments.archfuzz.shrink results/archfuzz/master --jobs 4 [--top 20]     # writes buckets.json
    python -m experiments.archfuzz.shrink --repro '<spec json>' --optimizer adam [--rewrite NAME]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from collections.abc import Callable
from pathlib import Path

import torch

from experiments.fuzz.shrink import ddmin

from . import metamorphic, report, run, synth

CALLS = 60                      # a shrink's budget of evaluations; past it the smallest module found so far stands
SHRUNK = ("crash", "miss", "mismatch", "asymmetry", "drifting")      # the bucket kinds worth a minimal module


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


def outcomes(spec, optimizer: str | None, rewrite: str | None = None, **referee) -> list[dict]:
    """The outcomes a bucket's signature is looked for in: the module's under ``optimizer`` (`run.outcome_of`), or,
    with ``rewrite``, those of each rewrite of that class the spec admits (`metamorphic.compare`)."""
    if rewrite is None:
        return [run.outcome_of(spec, optimizer, **referee)]
    original = metamorphic.writing(spec, (optimizer,) if optimizer else ())
    records = [metamorphic.compare(original, r) for r in synth.rewrites(spec) if r.name == rewrite]
    return [o for record in records for o in (record["model"], *record["optimizers"].values())]


def same_failure(signature: str, optimizer: str | None, rewrite: str | None, calls: int = CALLS) -> Callable:
    """Whether a spec's outcomes hold ``signature``, for at most ``calls`` evaluations (then no spec does)."""
    left = [calls]

    def fails(spec) -> bool:
        if left[0] == 0:
            return False
        left[0] -= 1
        return any(o.get("signature") == signature for o in outcomes(spec, optimizer, rewrite))
    return fails


def _smallest(records: list[dict], signature: str) -> dict | None:
    """The bucket's member with the fewest droppable parts."""
    members = [r for r in records if "spec" in r
               and any(o.get("signature") == signature for o in (r["model"], *r["optimizers"].values()))]
    return min(members, key=lambda r: (len(synth.removable(synth.from_json(r["spec"]))), r["seed"]), default=None)


def minimal(task: tuple) -> dict:
    """One bucket's entry: its minimal repro, from its smallest module under the optimizer that met it most. A repro
    is re-run at the end (a miss on fresh seeds): ``reproduces`` says whether the signature held."""
    signature, bucket, record, shrunk = task
    torch.set_num_threads(1)
    optimizer = max(sorted(bucket["optimizers"]), key=bucket["optimizers"].get, default=None)
    entry = {"signature": signature, "kind": bucket["kind"], "modules": len(bucket["seeds"]),
             "seeds": sorted(bucket["seeds"])[:10], "optimizers": dict(bucket["optimizers"]), "optimizer": optimizer}
    if record is None:      # the synthesizer itself failed: no spec
        return entry
    spec, rewrite = synth.from_json(record["spec"]), record.get("rewrite")
    fails = same_failure(signature, optimizer, rewrite)
    if shrunk and fails(spec):
        spec = shrink(spec, fails)
    referee = {"first_seed": 2000} if bucket["kind"] in ("miss", "drifting") else {}
    final = outcomes(spec, optimizer, rewrite, **referee)
    held = next((o for o in final if o.get("signature") == signature), None)
    return entry | {"spec": synth.to_json(spec), "describe": synth.describe(spec), "from_seed": record["seed"],
                    "shrunk": shrunk, "reproduces": held is not None, "findings": (held or final[0]).get("findings"),
                    "detail": (held or final[0]).get("detail")} | ({"rewrite": rewrite} if rewrite else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--top", type=int, default=20, help="shrink this many of the largest buckets; list the rest")
    parser.add_argument("--repro", help="a spec's JSON: print its outcomes")
    parser.add_argument("--optimizer")
    parser.add_argument("--rewrite")
    args = parser.parse_args()
    if args.repro:
        spec = synth.from_json(args.repro)
        print(synth.describe(spec))
        print(json.dumps(outcomes(spec, args.optimizer, args.rewrite), indent=1))
    else:
        records = run.read(args.out)
        found = [(signature, bucket) for signature, bucket in report.buckets(records).items()
                 if bucket["kind"] in SHRUNK]
        tasks = [(signature, bucket, _smallest(records, signature), rank < args.top)
                 for rank, (signature, bucket) in enumerate(found)]
        with multiprocessing.get_context("forkserver").Pool(args.jobs, maxtasksperchild=1) as pool, \
                open(args.out / "buckets.jsonl", "w") as log:
            entries = []
            for entry in pool.imap_unordered(minimal, tasks):
                entries.append(entry)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(f"{entry['modules']:4d}  {entry['signature']}  reproduces={entry.get('reproduces')}", flush=True)
        entries.sort(key=lambda e: (-e["modules"], e["signature"]))
        (args.out / "buckets.json").write_text(json.dumps(entries, indent=1))
