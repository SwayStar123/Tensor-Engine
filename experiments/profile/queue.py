"""Profile each job (a golden shard or a scheduling unit) under py-spy, ``PARALLEL`` at a time.

    python -m experiments.profile.queue OUT shards|units [--parallel 3]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DONE_BY_HAND = ("replica_deepseek_v41_adam", "replica_kimi_k3_adam")
RATE = 20


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def jobs(kind: str) -> list[tuple[str, list[str], dict]]:
    if kind == "shards":
        sys.path.insert(0, str(ROOT))
        from tools import behaviour_dump
        return [(name, [sys.executable, "-m", "experiments.profile.run_shard", name], {})
                for name in behaviour_dump.derivation_shards() if name not in DONE_BY_HAND]
    times = json.loads((ROOT / "tests" / "file_times.json").read_text())["seconds"]
    top = sorted(times, key=lambda unit: -times[unit][0])[:15]
    return [(unit, [sys.executable, "-m", "pytest", unit.split("::")[0], "-q", "-p", "no:cacheprovider",
                    "-p", "experiments.profile.unit_select", "--durations=25",
                    f"--basetemp={Path(os.environ['PROFILE_TMP']) / slug(unit)}"], {"PROFILE_UNIT": unit})
            for unit in top]


def run(out: Path, job: tuple[str, list[str], dict], cap: float | None) -> dict:
    name, command, env = job
    start = time.perf_counter()
    with open(out / f"{slug(name)}.log", "w") as log:
        done = subprocess.Popen(["py-spy", "record", "-r", str(RATE), "--native", "--idle", "--format", "raw", "-o",
                                 str(out / f"{slug(name)}.raw"), "--", *command], cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)
        capped = False
        try:
            done.wait(cap)
        except subprocess.TimeoutExpired:       # SIGINT: py-spy writes what it sampled; then end its own group
            capped = True
            done.send_signal(signal.SIGINT)
            done.wait()
        try:
            os.killpg(done.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    row = {"name": name, "wall_s": round(time.perf_counter() - start, 1), "code": done.returncode, "rate": RATE,
           "capped": capped}
    with open(out / "jobs.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("kind", choices=("shards", "units"))
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--cap", type=float, help="stop a job after this many seconds, keeping its partial profile")
    ap.add_argument("--skip", nargs="*", default=(), help="job names already run")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.parallel) as pool:
        for row in pool.map(lambda job: run(out, job, args.cap), [j for j in jobs(args.kind) if j[0] not in args.skip]):
            print(row, flush=True)


if __name__ == "__main__":
    main()
