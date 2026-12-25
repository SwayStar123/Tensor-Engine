"""Run derivation-golden shards (`tools/behaviour_dump.py`) and print each one's wall time; check against the golden.

    python -m experiments.profile.run_shard SHARD... [--all]
"""
from __future__ import annotations

import sys
import time

from tools import behaviour_dump


def main() -> None:
    shards = behaviour_dump.derivation_shards()
    names = list(shards) if sys.argv[1:] == ["--all"] else sys.argv[1:]
    for name in names:
        start = time.perf_counter()
        text = shards[name]()
        golden = behaviour_dump.DERIVATION / f"{name}.txt"
        same = golden.exists() and golden.read_text(encoding="utf-8") == text
        print(f"SHARD {name} {time.perf_counter() - start:.1f} s golden_match={same}", flush=True)


if __name__ == "__main__":
    main()
