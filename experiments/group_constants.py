"""Do per-group lr constants (tuned at one width) help, and do they transfer across width? (validation)

Compares the engine rules with one global base lr ("x1") against the same rules with per-group
multipliers found by `group_lr.py` at width 128, each over a small global lr grid, at two widths.

    python -m experiments.group_constants
"""
from __future__ import annotations

import argparse

import numpy as np

from tensor_engine import Adam, derive, parameterize
from tensor_engine.frontend import trace
from experiments.group_lr import train
from experiments.lr_transfer import gpt_task

TUNED = {"hidden": 2 ** -1.5, "embed": 2 ** 1.0, "vector": 2 ** -0.5}   # group_lr.py, width 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="128,512")
    ap.add_argument("--log2-lrs", default="-7,-6,-5,-4")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    task = gpt_task(488)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    rules = parameterize(derive(traced.graph), Adam())
    ks = [float(k) for k in args.log2_lrs.split(",")]
    print("median eval loss over seeds; columns: global base lr")
    print("width  constants  " + "  ".join(f"2^{k:<5g}" for k in ks))
    for w in (int(x) for x in args.widths.split(",")):
        for label, mult in (("x1", {}), ("tuned", TUNED)):
            row = [np.median([train(task, traced, rules, w, 2 ** k, s, mult) for s in range(args.seeds)]) for k in ks]
            print(f"{w:<6} {label:9s}  " + "  ".join(f"{v:7.4f}" for v in row) + f"   best {min(row):.4f}", flush=True)


if __name__ == "__main__":
    main()
