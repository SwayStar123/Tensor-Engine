"""Adaptive base-lr sweep (the referee's `demo_sweep.py` on variants): appends JSON lines to results/<KIND>.jsonl.

Octave grid 2^-12..2^-4 on seed 1, extended by octaves while the best point is at an edge, then the half-octave points
around the best and seeds 2..NSEEDS on the five half-octave points around the seed-1 best.
Usage: python sweep.py KIND NSEEDS WORKERS VARIANT [VARIANT ...]
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

KIND, NSEEDS, WORKERS, ARCHS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.join(HERE, "results")), f"{KIND}.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def done():
    if not os.path.exists(OUT):
        return {}
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    return {(r["arch"], round(math.log2(r["lr"]) * 2), r["seed"]): r for r in rows}


def metric(r):
    v = r.get("val_quad", r["val"]) if KIND == "F3B" else r["val"]
    return v if v is not None and math.isfinite(v) and not r.get("diverged") else float("inf")


def one(job):
    arch, h, seed = job
    p = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), KIND, arch, repr(2.0 ** (h / 2)), str(seed)],
                       capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if not line:
        line = [json.dumps(dict(kind=KIND, arch=arch, lr=2.0 ** (h / 2), seed=seed, val=float("inf"), diverged=True,
                                error=p.stderr[-300:]))]
    with open(OUT, "a") as f:
        f.write(line[0] + "\n")


def run(jobs):
    have = done()
    jobs = [j for j in dict.fromkeys(jobs) if j not in have]
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, jobs))


def best(arch, seed=1):
    rows = {k[1]: metric(v) for k, v in done().items() if k[0] == arch and k[2] == seed}
    return min(rows, key=rows.get), min(rows), max(rows)


run([(a, h, 1) for a in ARCHS for h in range(-24, -7, 2)])
for _ in range(4):
    ext = []
    for a in ARCHS:
        b, lo, hi = best(a)
        if b == lo:
            ext.append((a, lo - 2, 1))
        if b == hi:
            ext.append((a, hi + 2, 1))
    if not ext:
        break
    run(ext)
run([(a, best(a)[0] + o, 1) for a in ARCHS for o in (-1, 1)])
run([(a, best(a)[0] + o, s) for a in ARCHS for o in (-2, -1, 0, 1, 2) for s in range(2, NSEEDS + 1)])
print("done", KIND, ARCHS)
