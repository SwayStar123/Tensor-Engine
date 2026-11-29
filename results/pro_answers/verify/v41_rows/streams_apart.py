"""Depth slopes of the mixing's (B) and the write's (C) gradient at init on one multi-stream stack, through
`validate.measure` (GraphModel, ADAM, batch 2, seq 4, n 4, vocab 64, d_ff 2 d), depths 4..64.

    python streams_apart.py BRANCH START D SEEDS OUT.pkl [BASE_DEPTH]

BRANCH: mlp (`hyper_residual.conformance_graph`) or linear (one linear map, gates without biases but the write's and
the mixing's). START: copied or apart (a graph input per stream). BASE_DEPTH (default 2): the depth the rules' base
constants sit at (the residual factor is (depth / BASE_DEPTH)^-1), so a larger one is a larger write at every depth."""
import pickle
import sys

import numpy as np

from tensor_engine import Graph
from tensor_engine.calculus import ADAM
from tensor_engine.exponents import Mono
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.validate import fit, measure


def linear(copied):
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = (g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)) if copied
         else g.input("streams", (n, d), encoding="dense"))
    X = g.stream(X, "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    A = g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A")
    C = g.act(g.bias(g.linear(xh, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    B = g.sinkhorn(g.bias(g.linear(xh, (n, n), "W_res"), "S_res"), n, n, "B", eps=0.0)
    X = g.hyper_residual(X, B, C, g.linear(g.norm(g.mix(A, X, n, "read"), "ln"), d, "W"), "res")
    pre = g.act(g.linear(g.norm(X, "xf", gain=False), (n,), "W_head_pre"), "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"))
    return g


branch, start, d, seeds, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
copied = {"copied": True, "apart": False}[start]
graph = conformance_graph(copied=copied) if branch == "mlp" else linear(copied)
base_depth = int(sys.argv[6]) if len(sys.argv) > 6 else 2
ratios = tuple(depth // base_depth for depth in (4, 8, 16, 32, 64))
_, _, data, _ = measure(graph, ADAM, "depth", ratios, {"vocab": 64, "d": d, "n": 4, "d_ff": 2 * d}, {"stream": base_depth},
                        batch=2, seq=4, seeds=seeds, init_independent_of=())
rows = {name: [data[r][("grad", name)] for r in ratios] for name in ("B", "C")}
pickle.dump({"argv": sys.argv[1:], "depths": [base_depth * r for r in ratios], "grad": rows}, open(out, "wb"))
x = np.log(np.array(ratios, dtype=float))
for name, values in rows.items():
    whole = fit(x, values, 1, varying=False)       # the paired reading, as the committed tables were run
    doublings = [fit(x[i:i + 2], values[i:i + 2], 1, varying=False) for i in range(len(ratios) - 1)]
    print(f"{branch} {start} d={d} seeds={seeds} base depth {base_depth} grad {name}: 4..64 {whole.slope:+.3f} ± {whole.se:.3f}; doublings "
          + ", ".join(f"{f.slope:+.2f} ± {f.se:.2f}" for f in doublings), flush=True)
