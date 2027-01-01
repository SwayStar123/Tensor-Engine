"""The engine-speed benchmark (not a test): 200 small scheduling units (`tests/schedule.py`), a seeded choice among
train 13's units under 20 s (`audits/real_unit_seconds_train13.json` at commit `AUDIT`, branch cl-audit-reports), and
the Kimi K3 HyperP derivation-golden shard, each part run in one pytest process with the Lean tests skipped where
`lake` is missing (they time `lake`, not the engine); prints its pytest summary line and wall time, exits with pytest's
status.

``python tools/engine_bench.py units|golden [--profile FILE] [--list]``"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.schedule import unit_of  # noqa: E402

AUDIT = "41b6b86"       # origin/cl-audit-reports: train 13's per-unit seconds (12 workers, 16 vCPU)
UNITS, UNDER, SEED = 200, 20.0, 0
GOLDEN = "tests/test_behaviour_dump.py::test_derivation_behaviour_matches_golden[replica_kimi_k3_hyperp]"


def units() -> list[str]:
    seconds = json.loads(subprocess.run(["git", "show", f"{AUDIT}:audits/real_unit_seconds_train13.json"], cwd=ROOT,
                                        capture_output=True, text=True, check=True).stdout)
    return random.Random(SEED).sample(sorted(u for u, s in seconds.items() if s < UNDER), UNITS)


def node_ids(chosen: list[str]) -> list[str]:
    """The test ids of the ``chosen`` units, collected; refused unless every unit still has one."""
    files = sorted({unit.split("::", 1)[0] for unit in chosen})
    done = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *files],
                          cwd=ROOT, capture_output=True, text=True)
    wanted = set(chosen)
    ids = [nodeid for nodeid in done.stdout.splitlines() if "::" in nodeid and unit_of(nodeid) in wanted]
    if missing := wanted - {unit_of(nodeid) for nodeid in ids}:
        sys.exit(f"units not collected (pytest exit {done.returncode}): {sorted(missing)}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("units", "golden"))
    parser.add_argument("--profile", help="write a cProfile of the run here")
    parser.add_argument("--list", action="store_true", help="print the part's node ids and stop")
    args = parser.parse_args()
    ids = node_ids(units()) if args.part == "units" else [GOLDEN]
    if args.list:
        print("\n".join(ids))
        return
    profile = ["-m", "cProfile", "-o", args.profile] if args.profile else []
    start = time.perf_counter()
    done = subprocess.run([sys.executable, *profile, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p",
                           "no:randomly", *ids], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "TE_REQUIRE_LEAN": "0"})
    wall = time.perf_counter() - start
    print(done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr[-2000:])
    print(f"{args.part}: {wall:.1f} s wall")
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
