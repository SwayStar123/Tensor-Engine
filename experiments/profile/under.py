"""Seconds under a frame, split by the next engine function called from it (`--raw` stacks).

    python -m experiments.profile.under STACKS FRAME_SUBSTRING [--rate 50]
"""
from __future__ import annotations

import argparse
import collections

from experiments.profile.analyze import parse, shorten, split_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stacks")
    ap.add_argument("frame")
    ap.add_argument("--rate", type=float, default=50)
    ap.add_argument("--depth", type=int, default=1)
    args = ap.parse_args()
    children, total = collections.Counter(), 0
    for stack, count in parse(args.stacks):
        at = next((i for i, f in enumerate(stack) if args.frame in f), None)
        if at is None:
            continue
        total += count
        below = [f for f in map(split_frame, stack[at + 1:]) if "tensor_engine/" in f[1]]
        children[" > ".join(f"{fn} ({shorten(file)})" for fn, file in below[:args.depth]) or "(self)"] += count
    print(f"under {args.frame}: {total / args.rate:.1f} s")
    for name, count in children.most_common(15):
        print(f"  {count / args.rate:8.1f}  {name}")


if __name__ == "__main__":
    main()
