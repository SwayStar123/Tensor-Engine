"""Which propagation reading is right, measured (todo P0.7.1): two readouts of one hidden state, one attached and one that
reads a stop-gradient copy (`tensor_engine.model_zoo.models.two_heads`).

For the attached head W_side the hidden state's change is built through W_side^T (its gradient flows back through it), so
the coherent reading is right and an init of n^-1/2 (the CLT reading) is unstable: the head's change grows with width.
For the detached head nothing is built through W_side^T, the CLT reading is right and its larger init is stable; the
coherent reading only costs it init scale. The engine derives each (`Assumptions.propagation`); a reading fixed for every
use gets one head wrong. Width slopes of the real computation after one step (`validate.measure`, CPU, float32):

    python -m experiments.propagation_pair [--seeds 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Assumptions, Mono, Propagation
from tensor_engine.validate import BASE_EPS, measure, seed_mean
from tensor_engine.model_zoo import models as M

BASE = {"in": 32, "hidden": 32, "out": 32}
RATIOS = (1, 2, 4, 8, 16)
READINGS = {"derived": None,
            "whole change built (operator-norm bound)": Assumptions(propagation=Propagation()),
            "side head: nothing built": Assumptions(propagation=Propagation((("W_main", Mono()),), default=None))}


def slopes(graph, optimizer, assumptions, seeds: int):
    """The derivation and the measured log-log slope along width of every quantity."""
    d, _, data, _ = measure(graph, optimizer.with_base(eps=BASE_EPS), "width", RATIOS, BASE, {}, batch=1, seq=1,
                            seeds=seeds,
                         assumptions=assumptions)
    x = np.log(np.array(RATIOS, dtype=float))
    out = {}
    for key in data[RATIOS[0]]:
        ys = [seed_mean(key[0], data[r][key]) if key in data[r] else None for r in RATIOS]
        if all(y is not None and y > 0 for y in ys):
            out[key] = float(np.polyfit(x, np.log(ys), 1)[0])
    return d, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    for detach in (False, True):
        for label, assumptions in READINGS.items():
            for opt in (ADAM, SGD):
                d, s = slopes(M.two_heads(detach=detach), opt, assumptions, args.seeds)
                print(f"{'detached' if detach else 'attached':8s} {label:42s} {opt.name:5s} "
                      f"init(W_side) {str(d.params['W_side'].sigma):9s} "
                      f"measured slope of the change of logits {s[('delta', 'logits')]:+.2f}, of W_side's output "
                      f"{s[('delta', 'W_side')]:+.2f} (stable: 0, engine: {d.delta['W_side']})")


if __name__ == "__main__":
    main()
