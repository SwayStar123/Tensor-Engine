"""The engine's own mHC conformance graph (`hyper_residual.conformance_graph`, its conformance case's sizes) along
depth on the GraphModel path: the Sinkhorn output's gradient ("grad", "B") and the null rows by window of three depths,
against the derivation's init reading.

    python minimal.py SEEDS RATIOS
"""
import sys

import numpy as np
import torch

from tensor_engine import ADAM
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.validate import Executed, _checks, measure

torch.set_num_threads(2)
seeds, ratios = int(sys.argv[1]), tuple(int(x) for x in sys.argv[2].split(","))
d, rules, data, executed = measure(conformance_graph(), ADAM, "depth", ratios, {"vocab": 64, "d": 32, "n": 4, "d_ff": 64},
                                   {"stream": 2}, batch=2, seq=4, seeds=seeds, init_independent_of=())
for i in range(len(ratios) - 2):
    window = ratios[i:i + 3]
    checks = _checks(d.graph, d, rules, "depth", window, {r: data[r] for r in window}, "init",
                     Executed(tuple(np.log(np.array(window, dtype=float))), executed.first_step), step=1)
    print("blocks", tuple(2 * r for r in window))
    for c in checks:
        if c.quantity in ("grad", "forward") and c.name in ("B", "res", "W_down", "stream", "C", "A", "read"):
            print("  ", c)
