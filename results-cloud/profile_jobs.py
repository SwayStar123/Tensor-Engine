"""Scratch (never merged): cProfile named derivation jobs, one process each. Jobs: golden:<shard> (a derivation-golden
shard, compared with its golden) or coverage:<model> (tests.coverage_replica.derived). Writes results-cloud/out/."""
import cProfile
import io
import os
import pstats
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results-cloud" / "out"
sys.path.insert(0, str(REPO))


def run(job):
    job, _, env = job.partition("@")
    os.environ.update(dict(kv.split("=") for kv in env.split(",") if kv))
    kind, name = job.split(":")
    prof = cProfile.Profile() if os.environ.get("PROFILE", "1") == "1" else None
    if kind == "golden":
        from tools import behaviour_dump
        call = behaviour_dump.derivation_shards()[name]
    else:
        from tests import coverage_replica
        call = lambda: coverage_replica.derived(name)
    t = time.perf_counter()
    if prof:
        prof.enable()
    result = call()
    if prof:
        prof.disable()
    wall = time.perf_counter() - t
    same = ""
    if kind == "golden":
        from tools import behaviour_dump
        same = "SAME" if result == (behaviour_dump.DERIVATION / f"{name}.txt").read_text(encoding="utf-8") else "DIFF"
    tag = (job + env).replace(":", "_").replace("=", "").replace(",", "_")
    if prof:
        prof.dump_stats(OUT / f"{tag}.prof")
        for key in ("cumulative", "tottime"):
            s = io.StringIO()
            pstats.Stats(str(OUT / f"{tag}.prof"), stream=s).sort_stats(key).print_stats(70)
            (OUT / f"{tag}_{key}.txt").write_text(s.getvalue())
        (OUT / f"{tag}.prof").unlink()
    line = f"{wall:8.1f}s {same} {job}@{env}"
    with open(OUT / "jobs.txt", "a") as f:
        f.write(line + "\n")
    return line


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("PROF_WORKERS", "3")), max_tasks_per_child=1) as pool:
        for line in pool.map(run, sys.argv[1:]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
