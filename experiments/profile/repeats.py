"""Count how much of a golden shard's work repeats: per-phase seconds and, for each hot function, the calls and seconds
whose input was seen before in the process. Wraps engine functions; changes no result (the golden is compared).

    python -m experiments.profile.repeats SHARD
"""
from __future__ import annotations

import collections
import functools
import hashlib
import sys
import time

import numpy as np

import tensor_engine
from tensor_engine import core, lp
from tensor_engine.defn import scalar
from tools import behaviour_dump

STATS = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])     # calls, repeats, seconds, seconds in repeats
SEEN = collections.defaultdict(set)
PHASES = []


def record(name, key, seconds):
    row = STATS[name]
    row[0] += 1
    row[2] += seconds
    if key in SEEN[name]:
        row[1] += 1
        row[3] += seconds
    SEEN[name].add(key)


def digest(*parts) -> bytes:
    h = hashlib.sha1()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode())
    return h.digest()


def lp_key(model):
    problem = model.getLp()
    matrix = problem.a_matrix_
    return digest(*(np.asarray(x).tobytes() for x in (problem.col_cost_, problem.col_lower_, problem.col_upper_,
                                                      problem.row_lower_, problem.row_upper_, matrix.start_,
                                                      matrix.index_, matrix.value_)))


def timed(owner, attribute, name, key):
    fn = getattr(owner, attribute)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        before = key(args, kwargs, None) if name == "HiGHS solve" else None
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        seconds = time.perf_counter() - start
        record(name, before if before is not None else key(args, kwargs, out), seconds)
        return out
    setattr(owner, attribute, wrapper)


def phase(attribute):
    fn = getattr(tensor_engine, attribute)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        PHASES.append((attribute, round(time.perf_counter() - start, 1)))
        return out
    setattr(tensor_engine, attribute, wrapper)


def main() -> None:
    shard = sys.argv[1]
    timed(lp, "highs_status", "HiGHS solve", lambda a, k, o: lp_key(a[0]))
    timed(core, "request", "core request", lambda a, k, o: digest(a[0]))
    timed(scalar, "_encode", "encode term for core", lambda a, k, o: digest(repr(o)))
    for attribute in ("trace", "derive_for", "parameterize"):
        phase(attribute)
    start = time.perf_counter()
    text = behaviour_dump.derivation_shards()[shard]()
    total = time.perf_counter() - start
    same = (behaviour_dump.DERIVATION / f"{shard}.txt").read_text(encoding="utf-8") == text
    print(f"SHARD {shard} {total:.1f} s golden_match={same}")
    print("PHASES", PHASES)
    for name, (calls, repeats, seconds, repeated) in STATS.items():
        print(f"REPEAT {name}: calls={calls} repeated={repeats} seconds={seconds:.1f} seconds_in_repeats={repeated:.1f}")


if __name__ == "__main__":
    main()
