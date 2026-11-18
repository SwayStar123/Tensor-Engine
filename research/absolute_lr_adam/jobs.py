"""Run explicit (kind, variant, half-octave h, seed) jobs not yet in results (lr = 2^(h/2)): appends to
results/<kind>.jsonl. Usage: python jobs.py WORKERS KIND:VARIANT:H:SEED ..."""
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results"))


def have(kind):
    path = os.path.join(RESULTS, f"{kind}.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
    return {(r["arch"], round(2 * math.log2(r["lr"])), r["seed"]) for r in rows}


def one(job):
    kind, arch, h, seed = job
    p = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), kind, arch, repr(2.0 ** (h / 2)), str(seed)],
                       capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
    line = line[0] if line else json.dumps(dict(kind=kind, arch=arch, lr=2.0 ** (h / 2), seed=seed,
                                                val=float("inf"), diverged=True, error=p.stderr[-300:]))
    with open(os.path.join(RESULTS, f"{kind}.jsonl"), "a") as f:
        f.write(line + "\n")


jobs = [(k, a, int(h), int(s)) for k, a, h, s in (j.split(":") for j in sys.argv[2:])]
jobs = [j for j in jobs if (j[1], j[2], j[3]) not in have(j[0])]
with ThreadPoolExecutor(int(sys.argv[1])) as ex:
    list(ex.map(one, jobs))
print("done jobs", len(jobs))
