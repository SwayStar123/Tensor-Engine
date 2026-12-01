"""Own-readings of a release derivation (no measurement), each with: wall, its stream solves / arrangements / cell LPs,
and how much of each repeats an earlier reading's (exact input keys). usage: python own_repeats.py MODEL AXIS OUT.tsv"""
import hashlib
import sys
import time

import tensor_engine.fixpoint as F
import tensor_engine._parametric_affine as P
from experiments.release_models import release
from tensor_engine.validate import _own_reading

model, axis, out = sys.argv[1:4]
current = ["derive"]
seen = {"solve": {}, "cells": {}, "lp": {}}       # kind -> key hash -> first reading
stats = {}


def note(kind, key, seconds):
    h = hashlib.sha1(repr(key).encode()).hexdigest()
    s = stats.setdefault(current[0], {})
    first = seen[kind].setdefault(h, current[0])
    tag = "new" if first == current[0] and s.get((kind, "hash", h)) is None else ("same" if first == current[0] else "earlier")
    s[(kind, "hash", h)] = 1
    s[(kind, tag, "n")] = s.get((kind, tag, "n"), 0) + 1
    s[(kind, tag, "t")] = s.get((kind, tag, "t"), 0.0) + seconds


orig_solve, orig_by_cells, orig_witness = F._stream_solve, F._by_cells, P._strict_witness_uncached


def solve(system, floor):
    t = time.time()
    try:
        return orig_solve(system, floor)
    finally:
        note("solve", (F._memo_key(system, floor) or (system, floor)), time.time() - t)


def by_cells(v, scale, variables, eliminated):
    t = time.time()
    try:
        return orig_by_cells(v, scale, variables, eliminated)
    finally:
        note("cells", (v, scale, tuple(sorted(variables)), tuple(eliminated)), time.time() - t)


def witness(inequalities):
    t = time.time()
    try:
        return orig_witness(inequalities)
    finally:
        note("lp", tuple(inequalities), time.time() - t)


F._stream_solve, F._by_cells, P._strict_witness_uncached = solve, by_cells, witness
d = release(model, cpu=True).derivation
with open(out, "w", buffering=1) as log:
    log.write("reading\tseconds\tstatus\t" + "\t".join(f"{k}_{tag}_{m}" for k in seen for tag in ("new", "same", "earlier")
                                                     for m in ("n", "t")) + "\n")
    for name in d.params:
        current[0] = name
        t = time.time()
        try:
            _own_reading(d, name, axis)
            status = "ok"
        except Exception as e:
            status = type(e).__name__
        s = stats.get(name, {})
        log.write(f"{name}\t{time.time() - t:.1f}\t{status}\t" + "\t".join(
            f"{s.get((k, tag, m), 0):.3g}" for k in seen for tag in ("new", "same", "earlier") for m in ("n", "t")) + "\n")
        print("OWN", name, round(time.time() - t, 1), status, flush=True)
