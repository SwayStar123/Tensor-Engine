"""The engine-speed benchmark: a seeded sample of the suite's small units plus one heavy derivation shard, run in one
process (wall seconds; ``--profile OUT`` also writes a cProfile dump). Not a test: it measures engine derivation time.

    python tools/engine_bench.py [--profile OUT] [--list]

Units: `COUNT` drawn with seed `SEED` from the units under `SMALL` seconds of train 13's measured unit times (the file
`TIMES` at commit `TIMES_COMMIT`, which must be fetched; files and node ids, not `tests/schedule.py`'s parameter
groups), in their sorted order, then `SHARD`."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMES_COMMIT = "41b6b8686b133f60d9f541f087bb597d67e2dcf3"     # origin/cl-audit-reports
TIMES = "audits/real_unit_seconds_train13.json"
SEED, COUNT, SMALL = 20270101, 200, 20.0
SHARD = "tests/test_behaviour_dump.py::test_derivation_behaviour_matches_golden[replica_kimi_k3_hyperp]"


def units() -> list[str]:
    times = json.loads(subprocess.run(["git", "show", f"{TIMES_COMMIT}:{TIMES}"], cwd=ROOT, check=True,
                                      stdout=subprocess.PIPE, text=True).stdout)
    small = sorted(unit for unit, seconds in times.items() if seconds < SMALL and "::[" not in unit)    # a node id
    return sorted(random.Random(SEED).sample(small, COUNT)) + [SHARD]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", help="write a cProfile dump here")
    ap.add_argument("--list", action="store_true", help="print the units and exit")
    args = ap.parse_args()
    chosen = units()
    if args.list:
        print("\n".join(chosen))
        return
    profile = ["-m", "cProfile", "-o", args.profile] if args.profile else []
    start = time.perf_counter()
    done = subprocess.run([sys.executable, *profile, "-m", "pytest", "-q", "-p", "no:xdist", "-p", "no:cacheprovider",
                           *chosen], cwd=ROOT)
    print(f"engine_bench: {len(chosen)} units, {time.perf_counter() - start:.1f} s wall, exit {done.returncode}")
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
