"""Run (variant, log2 c, seed) jobs on W single-threaded workers, appending to results/<FILE>.jsonl; jobs already there
are skipped. Usage: python sweep.py FILE W VARIANT:LOG2C[,LOG2C...]:SEED[,SEED...] ..."""
import json
import math
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def job(args):
    variant, h, seed = args
    import run
    try:
        return run.run(variant, 2.0 ** h, seed)
    except Exception as error:      # recorded, never read as diverged (analyze refuses it)
        return dict(kind="U", arch=variant, lr=2.0 ** h, seed=seed, error=repr(error))


def main():
    name, workers, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    path = os.path.join(HERE, "results", f"{name}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["arch"], round(4 * math.log2(r["lr"])), r["seed"]))
    jobs = []
    for spec in specs:
        variant, hs, seeds = spec.split(":")
        jobs += [(variant, float(h), int(s)) for h in hs.split(",") for s in seeds.split(",")
                 if (variant, round(4 * float(h)), int(s)) not in done]
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    start = time.time()
    with mp.Pool(workers) as pool, open(path, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{time.time() - start:7.0f}s {json.dumps(r)}", flush=True)
    print(f"wall {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
