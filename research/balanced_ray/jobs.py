"""Job lists of the pre-registered protocol (`PREREG.md`), split into 4 shards per phase for 4 CPU workers.

    python jobs.py tune      # phase T: D scans on tuning seeds (re-run until it reports no edge extensions)
    python jobs.py eval      # phase E: held-out seeds at each arm's tuned D, plus the A/A null
"""
import json
import math
import os
import sys
from collections import defaultdict
from statistics import mean

import predict

HYBRID = ("gdn_prose", "gdn_code", "kda_prose", "kda_code")
DENSE = ("dense_prose", "dense_code")
PLANTED = ("gdn_prose", "kda_prose")
PLANTED_SCALE = 1 / 16
GRID = {c: (0.25, 0.5, 1, 2, 4, 8, 16, 32) for c in HYBRID} | {c: (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64) for c in DENSE}
PLANTED_GRID = (2, 8, 32)
TUNE_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10, 18))
AA_BATCH_OFFSET = 5000
HALF = math.sqrt(2)
MAX_EXT = 3
WORKERS = 4
HERE = os.path.dirname(os.path.abspath(__file__))


def arms():
    """(cell, arm name, job fields without D / seed)."""
    for c in HYBRID + DENSE:
        for m in GRID[c]:
            yield c, f"m={m}", {"m": m}
        yield c, "lambda_ray", {"lam": True}
    for c in PLANTED:
        for m in PLANTED_GRID:
            yield c, f"planted m={m}", {"m": m, "planted": PLANTED_SCALE}


def results():
    out = defaultdict(list)
    raw = os.path.join(HERE, "raw")
    for f in sorted(os.listdir(raw)) if os.path.isdir(raw) else ():
        for line in open(os.path.join(raw, f)):
            r = json.loads(line)
            out[json.dumps({k: r["job"][k] for k in sorted(r["job"]) if k != "tag"})].append(r["loss"])
    return out


def job(cell, fields, k, seed, **extra):
    """k: half-octave index of D around P132's uniform-ray optimum."""
    return {"cell": cell, **fields, "D": round(predict.p132_D(cell) * HALF ** k, 12), "k": k, "seed": seed, **extra}


def loss_of(res, j):
    v = res.get(json.dumps({k: j[k] for k in sorted(j) if k != "tag"}))
    return None if not v else (v[0] if math.isfinite(v[0]) else 99.0)


def tuned_k(res, cell, fields):
    """(best half-octave index by tuning-seed mean, indices still to run)."""
    ks = [-1, 0, 1]
    while True:
        means = {}
        for k in ks:
            ls = [loss_of(res, job(cell, fields, k, s)) for s in TUNE_SEEDS]
            if None in ls:
                return None, [k for k in ks]
            means[k] = mean(ls)
        best = min(means, key=means.get)
        if best == min(ks) and -min(ks) <= MAX_EXT:
            ks.append(min(ks) - 1)
        elif best == max(ks) and max(ks) <= MAX_EXT:
            ks.append(max(ks) + 1)
        else:
            return best, []


def write(name, jobs):
    os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
    jobs.sort(key=lambda j: (j["cell"].startswith("dense"), j["cell"], str(j)))   # hybrids first
    for w in range(WORKERS):
        json.dump(jobs[w::WORKERS], open(os.path.join(HERE, "jobs", f"{name}{w}.json"), "w"), indent=0)
    print(name, len(jobs), "jobs")


def main(phase):
    res = results()
    jobs = []
    for cell, _, fields in arms():
        best, todo = tuned_k(res, cell, fields)
        if phase == "tune":
            jobs += [job(cell, fields, k, s) for k in todo for s in TUNE_SEEDS
                     if loss_of(res, job(cell, fields, k, s)) is None]
        elif best is None:
            raise SystemExit(f"tuning incomplete: {cell} {fields}")
        else:
            jobs += [job(cell, fields, best, s) for s in EVAL_SEEDS]
            if fields == {"m": 1}:
                jobs += [job(cell, fields, best, s, batch_seed=AA_BATCH_OFFSET + s) for s in EVAL_SEEDS]
    write(phase, [j for j in jobs if loss_of(res, j) is None])


if __name__ == "__main__":
    main(sys.argv[1])
