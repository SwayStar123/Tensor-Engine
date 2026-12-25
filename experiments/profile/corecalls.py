"""For the samples inside the verified core, the Python frames that called it (the innermost engine frames above
`core.py`), as seconds.

    python -m experiments.profile.corecalls STACKS [--rate 20]
"""
from __future__ import annotations

import argparse
import collections

from experiments.profile.analyze import parse, shorten, split_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stacks")
    ap.add_argument("--rate", type=float, default=20)
    args = ap.parse_args()
    paths, total = collections.Counter(), 0
    for stack, count in parse(args.stacks):
        frames = [split_frame(f) for f in stack]
        if not any("libtecore" in file or "tensor_engine/core.py" in file for _, file in frames):
            continue
        total += count
        callers = [f"{fn} ({shorten(file)})" for fn, file in frames
                   if "tensor_engine/" in file and "tensor_engine/core.py" not in file]
        paths[" < ".join(reversed(callers[-4:]))] += count
    print(f"in core: {total / args.rate:.0f} s")
    for name, count in paths.most_common(5):
        print(f"  {count / args.rate:7.0f}  {name}")


if __name__ == "__main__":
    main()
