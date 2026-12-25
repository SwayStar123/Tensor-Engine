"""Run the quadrature-bound units with `quadlog`, ``PARALLEL`` at a time, each stopped after CAP seconds.

    python -m experiments.profile.quadrun OUT [--cap 900] [--parallel 3]
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.profile.queue import ROOT, jobs, slug

UNITS = ("feature_softmax.py", "test_conformance_cases.py::[feature_softmax]", "test_attend_init_moments",
         "test_final_gain_bend", "test_state_direction_bends", "test_spread_attention_check")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cap", type=float, default=900)
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["PROFILE_TMP"] = str(out)

    def run(job):
        name, command, env = job
        command = [*command, "-p", "experiments.profile.quadlog"]
        env = {**os.environ, **env, "QUAD_LOG": str(out / f"{slug(name)}.quad")}
        with open(out / f"{slug(name)}.log", "w") as log:
            done = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
            try:
                done.wait(args.cap)
                print(name, "finished", done.returncode, flush=True)
            except subprocess.TimeoutExpired:
                os.killpg(done.pid, signal.SIGKILL)
                print(name, "capped", flush=True)

    chosen = [job for job in jobs("units") if any(u in job[0] for u in UNITS)]
    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(run, chosen))


if __name__ == "__main__":
    sys.exit(main())
