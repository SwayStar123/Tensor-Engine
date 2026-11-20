"""Run (cell, variant, h, seed) jobs on W single-threaded workers, appending to results/F.jsonl; jobs already there are
skipped. A job starts only while the worker CPU spent (every record's ``cpu``, plus results/controls.json's) plus
the in-flight jobs' expected CPU stays within the 4.0 CPU-h cap (PREREG §10).
Usage: python sweep.py W CELL:VARIANT:H[,H...]:SEED[,SEED...] ..."""
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "F.jsonl")
CONTROLS = os.path.join(HERE, "results", "controls.json")
CAP = 4.0 * 3600
EXPECTED = 40.0         # CPU s of one run before any has finished here


def job(args):
    import train
    try:
        return train.run(*args)
    except Exception as error:      # recorded, never read as diverged (analyze refuses it)
        cell, variant, h, seed = args
        return dict(cell=cell, arch=variant, h=h, lr=2.0 ** h, seed=seed, error=repr(error))


def records():
    return [json.loads(line) for line in open(RESULTS)] if os.path.exists(RESULTS) else []


def spent():
    controls = json.load(open(CONTROLS))["cpu"] if os.path.exists(CONTROLS) else 0.0
    return controls + sum(r.get("cpu", 0.0) for r in records())


def main():
    workers, specs = int(sys.argv[1]), sys.argv[2:]
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    done = {(r["cell"], r["arch"], round(2 * r["h"]), r["seed"]) for r in records() if "error" not in r}
    jobs = []
    for spec in specs:
        cell, variant, hs, seeds = spec.split(":")
        jobs += [(cell, variant, float(h), int(s)) for h in hs.split(",") for s in seeds.split(",")
                 if (cell, variant, round(2 * float(h)), int(s)) not in done]
    print(f"{len(jobs)} jobs on {workers} workers; {spent() / 3600:.3f} CPU-h spent", flush=True)
    start = time.time()
    cpus = [r["cpu"] for r in records() if "cpu" in r]
    used = spent()
    pending = []
    with mp.Pool(workers) as pool, open(RESULTS, "a") as f:
        while jobs or pending:
            expected = sum(cpus) / len(cpus) if cpus else EXPECTED
            while jobs and len(pending) < workers and used + (len(pending) + 1) * expected <= CAP:
                pending.append(pool.apply_async(job, (jobs.pop(0),)))
            if not pending:
                print(f"CAP: {len(jobs)} jobs not started ({used / 3600:.3f} CPU-h spent)", flush=True)
                break
            ready = [p for p in pending if p.ready()]
            if not ready:
                time.sleep(0.5)
                continue
            for p in ready:
                pending.remove(p)
                r = p.get()
                used += r.get("cpu", 0.0)
                if "cpu" in r:
                    cpus.append(r["cpu"])
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{time.time() - start:7.0f}s {used / 3600:.3f}h {r['cell']} {r['arch']} h={r['h']} "
                      f"seed={r['seed']} val={r.get('val', r.get('error'))}", flush=True)
    print(f"wall {time.time() - start:.0f} s; {used / 3600:.3f} CPU-h spent", flush=True)


if __name__ == "__main__":
    main()
