"""The structural class of each probed overload, read from the op as a black box (no name read): which existing core
decider its proposed facts would go to once the op is a term.

    python -m experiments.propose_certify.classify [--out results/propose_certify/classes.json]

The op is the map h -> y of the tracker's probe at width 8 x 11 with its other operands held. Classes, first match:
  movement              linear, and every output entry copies at most one input entry (an index map: `Core/AxisImage`,
                        `Core/Selection`)
  linear                additive and homogeneous of degree 1 (an index map with weights: `Core/Reads`, `Core/Moment`)
  pointwise homogeneous one output per input entry, homogeneous (a scalar law with a degree: `Core/Degree`)
  pointwise             one output per input entry (a scalar law: `Core/Scalar*`)
  scale-free            unchanged when h is scaled (reads a sign, a comparison or an order of h)
  homogeneous           homogeneous, not linear, not pointwise (a norm, a max, a sort: `Core/Degree` on its term)
  other                 none of these
Tested at distinct extents (batch 16, width 88), in float64, on random inputs: a measurement."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import operator
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

import torch

from .run_aten import BATCH, ROOT, WIDTHS, layout, tracker

TOL = 1e-8


class Held(torch.nn.Module):
    """Stands in for the probe's left layer: returns the held activation."""

    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, x):
        return self.h


def classify(cc, op) -> str:
    n = WIDTHS[0]
    _, ours = layout(cc, op, (*cc.WIDTHS, cc.frontend._third_value("width", *cc.WIDTHS)))
    cc.BATCH = BATCH
    torch.Tensor.float = lambda t: t.double()
    torch.manual_seed(0)
    model = cc.build(n, op, ours[n], {}).double()
    x = torch.randn(BATCH, n, dtype=torch.float64)
    state = torch.get_rng_state()

    def f(h):
        torch.set_rng_state(state)
        model.left = Held(h)
        with torch.no_grad():
            return model.body(x)[1].reshape(BATCH, -1)

    def close(a, b):
        scale = max(float(a.abs().max()), float(b.abs().max()), 1e-300)
        return a.shape == b.shape and bool(((a - b).abs() <= TOL * scale).all() or (a.isnan() & b.isnan()).all())

    h, g = torch.randn(BATCH, n, dtype=torch.float64), torch.randn(BATCH, n, dtype=torch.float64)
    y = f(h)
    if not y.isfinite().all():
        return "other"
    scaled = f(2.0 * h)
    norm = float(y.norm())
    degree = math.log(float(scaled.norm()) / norm, 2) if norm and float(scaled.norm()) else None
    homogeneous = degree is not None and close(scaled, 2.0 ** degree * y)
    linear = homogeneous and abs(degree - 1) < 1e-6 and close(f(h + g), y + f(g))
    if linear:
        ids = torch.arange(1, BATCH * n + 1, dtype=torch.float64).reshape(BATCH, n)
        image = f(ids)
        if bool((image == image.round()).all()) and bool(torch.isin(image, torch.cat([ids.reshape(-1), ids.new_zeros(1)])).all()):
            return "movement"
        return "linear"
    if y.numel() == h.numel():
        mask = torch.rand(BATCH, n) < 0.5
        moved = f(torch.where(mask, g, h))
        if bool((moved[~mask.reshape(moved.shape)] == y[~mask.reshape(y.shape)]).all()) and not close(moved, y):
            return "pointwise homogeneous" if homogeneous else "pointwise"
    if close(scaled, y):
        return "scale-free"
    return "homogeneous" if homogeneous else "other"


def isolated(target: str) -> str:
    """One overload in its own process: an op that kills the interpreter is a class, not the end of the run."""
    done = subprocess.run([sys.executable, "-m", "experiments.propose_certify.classify", "--worker", target],
                          cwd=ROOT, capture_output=True, text=True)
    lines = done.stdout.strip().splitlines()
    return lines[-1] if not done.returncode and lines else f"error: the process died (exit {done.returncode})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "propose_certify" / "classes.json")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    cc = tracker()
    if args.worker:
        try:
            print(classify(cc, operator.attrgetter(args.worker.removeprefix("aten."))(torch.ops.aten)))
        except cc.NoProbe:
            print("no probe")
        except Exception as error:      # an op the black-box tests cannot run on is its own class
            print(f"error: {type(error).__name__}")
        return
    targets = list(cc.universe())
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        out = dict(zip(targets, pool.map(isolated, targets)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(Counter(v.split(":")[0] for v in out.values()))


if __name__ == "__main__":
    main()
