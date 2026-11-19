"""Runs the PREREG.md grid, JOBS processes at a time, skipping runs already in OUT.

    python research/rho_width_batch/scan.py OUT [--jobs 4]
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
LOG2_LR = {"adam": -5.5, "sgd": -1.0}      # base lr at B0 = 32 (pilot, PREREG.md)


def grid():
    runs = [("adam", n, L, b, s) for n in (128, 64, 32) for L in (16, 4) for b in (8, 32) for s in SEEDS]
    return runs + [("sgd", 64, 4, 32, s) for s in SEEDS]


def key(r):
    return r["opt"], r["width"], r["depth"], r["batch"], r["seed"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    done = {key(json.loads(line)) for line in open(a.out)} if Path(a.out).exists() else set()
    todo = [r for r in grid() if r not in done]

    def run(r):
        opt, n, L, b, s = r
        cmd = [sys.executable, str(HERE / "train.py"), a.out, opt, str(n), str(L), str(b), str(LOG2_LR[opt]), str(s)]
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(r, out.stdout.strip().splitlines()[-1] if out.returncode == 0 else out.stderr[-2000:], flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(run, todo))


if __name__ == "__main__":
    main()
