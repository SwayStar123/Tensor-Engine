"""Pre-registered sweeps (PREREGISTRATION.md §4): a 5-point half-octave grid of log2 c around each point's centre, seeds
1-3, extended outward while the seed-mean minimum is on the edge; rows appended to results/ER.jsonl (longest jobs first).
Then `probe` runs one noise-scale probe per point at the grid point nearest its vertex (results/probe.jsonl).

    PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare> python sweep.py sweep|probe WORKERS [POINT ...]
"""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "absolute_lr_adam"))
from analyze import vertex  # noqa: E402

RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(RESULTS, "ER.jsonl")
PROBES = os.path.join(RESULTS, "probe.jsonl")
SEEDS = (1, 2, 3)
# reused replication rows (bit-identical code path): their variant names there
REUSED = {"b16_s400_cw": "dense", "b16_s1600_cw": "dense_s1600", "b64_s400_cw": "dense_b64"}
REUSED_FILES = [os.path.join(HERE, "..", d, "results", "ER.jsonl") for d in ("absolute_lr_adam", "model_kappa_replication")]
CENTRES = {"b16_s100_cw": -9.0, "b16_s6400_cw": -7.0, "b4_s400_cw": -9.5, "b256_s400_cw": -7.5, "b4_s6400_cw": -8.0,
           "b256_s100_cw": -7.0, **{f"{p}_{s}": c for s in ("cn", "kw")
                                     for p, c in (("b16_s400", -8.5), ("b16_s1600", -8.0), ("b64_s400", -7.5))}}


def cost(point):
    b, s, _ = point.split("_")
    return int(b[1:]) * int(s[1:])


def rows(point):
    """[(h = 2 log2 c, seed, val)] for the point, the reused replication rows included."""
    out = []
    files = [OUT] + (REUSED_FILES if point in REUSED else [])
    for path in files:
        if not os.path.exists(path):
            continue
        for line in open(path):
            r = json.loads(line)
            if r["arch"] == REUSED.get(point, point) or r["arch"] == point:
                v = r["val"] if math.isfinite(r["val"]) and not r.get("diverged") else float("inf")
                out.append((round(2 * math.log2(r["lr"])), r["seed"], v))
    return out


def curve(point):
    """{h: {seed: val}} (first row per (h, seed))."""
    c = {}
    for h, s, v in rows(point):
        c.setdefault(h, {}).setdefault(s, v)
    return c


def one(job):
    point, h, seed, kind = job
    p = subprocess.run([sys.executable, os.path.join(HERE, "regime.py"), kind, point, repr(h / 2), str(seed)],
                       capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode or not line:
        raise RuntimeError(f"regime.py {kind} {point} h{h} s{seed} failed: {p.stderr[-800:]}")
    with open(PROBES if kind == "probe" else OUT, "a") as f:
        f.write(line[0] + "\n")
    print(f"done {kind} {point} {h / 2} s{seed}", flush=True)


def run(jobs, workers):
    jobs = sorted(dict.fromkeys(jobs), key=lambda j: -cost(j[0]))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def missing(point, hs):
    have = curve(point)
    return [(point, h, s, "train") for h in hs for s in SEEDS if s not in have.get(h, {})]


def sweep(points, workers):
    run([j for p in points for j in missing(p, range(round(2 * CENTRES[p]) - 2, round(2 * CENTRES[p]) + 3))], workers)
    for _ in range(6):
        ext = []
        for p in points:
            c = {h: np.mean(list(v.values())) for h, v in curve(p).items() if len(v) == len(SEEDS)}
            best = min(c, key=c.get)
            if best == min(c):
                ext += missing(p, [best - 1])
            if best == max(c):
                ext += missing(p, [best + 1])
        if not ext:
            return
        run(ext, workers)
    raise RuntimeError(f"an optimum is still on its grid edge after 6 extensions: {points}")


def optimum(point):
    """Seed-mean vertex (log2 c), per-seed vertices and their SE, as `analyze.summary`."""
    c = curve(point)
    full = {h: v for h, v in c.items() if len(v) == len(SEEDS)}
    means = {h: float(np.mean(list(v.values()))) for h, v in full.items()}
    per_seed = []
    for s in SEEDS:
        cs = {h: v[s] for h, v in full.items()}
        per_seed.append(vertex(cs, min(cs, key=cs.get)))
    return dict(vertex=vertex(means, min(means, key=means.get)), per_seed=per_seed,
                se=float(np.std(per_seed, ddof=1) / math.sqrt(len(per_seed))), val=min(means.values()),
                curve={h / 2: round(m, 4) for h, m in sorted(means.items())})


def probe(points, workers):
    done = {json.loads(l)["arch"] for l in open(PROBES)} if os.path.exists(PROBES) else set()
    run([(p, round(2 * optimum(p)["vertex"]), 1, "probe") for p in points if p not in done], workers)


if __name__ == "__main__":
    cmd, workers, *points = sys.argv[1:]
    points = points or ([*CENTRES] if cmd == "sweep" else [*REUSED, *CENTRES])
    os.makedirs(RESULTS, exist_ok=True)
    {"sweep": sweep, "probe": probe}[cmd](points, int(workers))
