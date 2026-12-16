"""Negative and clean controls for `summed terms not anticorrelated` (`assumptions.NONCANCELLING_SUM_TERMS`).

`equicorrelated_sum`'s CLT term K v (the sqrt(K) reading of a feature reduction) is attained only where the summed
terms' off-diagonal products sum to >= 0. Each graph reduces a width-n vector (sum and mean) at init, in float64; the measured RMS
of the reduction is set against the engine's forward reading (a sum of n unit coordinates read at n^1/2 cannot be O(1):
infeasible, refused before and after this premise; a mean read at n^-1/2):

* `layer_norm`: LN(W x) without a gain sums to exactly 0 (fixed sums): decided, refused;
* `layer_norm_gain`: LN(W x) with its gain (ones at init) sums to 0 at init too: the premise is stated;
* `centred`: W x minus its coordinate mean, built from a reduction, an expand and an add (no norm): sums to 0, the
  premise is stated;
* `projection` (clean): W x, its coordinates uncorrelated by W's row flips: attained, the premise not stated.

    python -m experiments.premises.anticorrelated_sum
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments._context import default_dtype
from tensor_engine import CROSS_ENTROPY, ADAM, Graph, Mono, derive, parameterize
from tensor_engine.assumptions import NONCANCELLING_SUM_TERMS, NotDerived
from tensor_engine.graph import DENSE
from tensor_engine.solve import Infeasible
from tensor_engine.torch_model import GraphModel, Shape

BASE = {"in": 16, "width": 64, "one": 1, "out": 8}
RATIOS = (1, 4, 16)          # widths 64, 256, 1024
SEEDS = (0, 1, 2)
BATCH, SEQ = 16, 4


def graph(source: str, operation: str) -> Graph:
    g = Graph()
    width = g.dim("width", width=1)
    one = g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    if source in ("layer_norm", "layer_norm_gain"):
        h = g.norm(h, "ln", gain=source == "layer_norm_gain", kind="layer")
    elif source == "centred":
        mean = g.expand(g.feature_reduce(h, width, one, "m", "mean", (2,), True), (width,), "mx", new=())
        h = g.add(h, g.scale(mean, Mono.of(), "negm", base_factor=-1.0), "centred")
    r = g.feature_reduce(h, width, one, "red", operation, (2,), True)
    g.loss(g.linear(r, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def measured(g: Graph, rules, ratio: float, seed: int) -> float:
    torch.manual_seed(seed)
    model = GraphModel(g, None, rules, Shape(BASE, {"width": ratio}, {}))
    x = torch.randn(BATCH, SEQ, BASE["in"], generator=torch.Generator().manual_seed(100 + seed))
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": x})
    return rec["red"][0].pow(2).mean().sqrt().item()


def main():
    print("graph            op    refused  premise stated   predicted   measured RMS of the reduction at width "
          "64 / 256 / 1024 (mean of 3 seeds)   slope")
    for source in ("layer_norm", "layer_norm_gain", "centred", "projection"):
        for operation in ("sum", "mean"):
            g = graph(source, operation)
            try:
                d = derive(g)
            except Infeasible as e:
                refused, stated = f"infeasible: {str(e)[:110]}", None
            else:
                stated = NONCANCELLING_SUM_TERMS in d.stated
                refused = "; ".join(str(i) for i in d.issues if isinstance(i, NotDerived)
                                    and NONCANCELLING_SUM_TERMS.name in str(i))
            # the rules and reading: the graph's own, a gainless norm's those of its gain variant (the same init draws)
            ruled = graph("layer_norm_gain", operation) if source == "layer_norm" else g
            dr = derive(ruled)
            rules = parameterize(dr, ADAM)
            predicted = GraphModel(ruled, dr, rules, Shape(BASE, {"width": 1}, {})).forward_scale("red")
            rms = [sum(measured(g, rules, r, s) for s in SEEDS) / len(SEEDS) for r in RATIOS]
            slope = math.log(rms[-1] / rms[0]) / math.log(RATIOS[-1] / RATIOS[0])
            print(f"{source:16} {operation:5} {bool(refused)!s:8} {stated!s:16} {str(predicted):11} "
                  + "  ".join(f"{v:.3e}" for v in rms) + f"   {slope:+.2f}")
            if refused:
                print("    refused:", refused)


if __name__ == "__main__":
    with default_dtype(torch.float64):
        main()
