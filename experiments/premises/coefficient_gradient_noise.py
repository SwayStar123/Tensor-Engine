"""Negative control for claims.COEFFICIENT_GRADIENT's init (CLT) reading at a mix weight: dw_i = s sum_r g_r x_ir reads
count/2 only where the values' noise is uncorrelated across the summed coordinates r. Values sharing one random scalar
per stream across r under an output gradient constant across r (a "value" objective summing the mix output) give
dw = D g x_i: count, not count/2. A projection's output is decided uncorrelated (`measurable.uncorrelated_over`): the
clean control. A LayerNorm-centred value row (sum_r x_ir = 0) under that gradient gives dw = 0 exactly: the claim's
attained noise term needs the hypothesis too. Prints, per graph, the engine's init reading of the weights' gradient,
its premise and the measured width exponent (3 seeds, 3 widths).

Run: python -m experiments.premises.coefficient_gradient_noise"""
import math

import torch

from tensor_engine import SGD, Graph, Mono, derive_for, onset, parameterize
from tensor_engine.objectives import Objective
from tensor_engine.torch_model import GraphModel, Shape

VALUE = Objective("value", "sum", "mean", "mean")      # dL/dy = 1 per coordinate: g constant across r
BASE, RATIOS, SEEDS, BATCH, INPUTS, STREAMS = 64, (1, 4, 16), (0, 1, 2), 256, 16, 4
PREMISE = "uncorrelated summed coordinates"
CASES = ("shared scalar", "projection", "centred")


def build(case: str) -> Graph:
    g = Graph()
    d_in, n, streams = g.dim("in"), g.dim("hidden", width=1), g.dim("streams")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    w = g.act(g.linear(h, (streams,), "Ww"), "sigmoid", "w")
    if case == "shared scalar":
        values = g.expand(g.linear(h, (streams,), "Ws"), (streams, n), "values", new=(1,))
    else:
        values = g.linear(h, (streams, n), "Wx")
        if case == "centred":
            values = g.norm(values, "values", gain=False, over=(n,), kind="layer")
    g.loss(g.mix(w, values, streams, "read"), VALUE)
    return g


def measured_rms(graph, d, ratio: int, seed: int) -> float:
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": INPUTS, "hidden": BASE, "streams": STREAMS},
                                                             {"width": ratio}, {})).double()
    x = torch.randn(BATCH, INPUTS, generator=torch.Generator().manual_seed(100 + seed), dtype=torch.double)
    (out,), record = model(None, inputs={"x": x}, record=True, retain_grad=True)
    w = record["w"][0]
    w.retain_grad()
    (out.sum() / BATCH).backward()
    return float(w.grad.pow(2).mean().sqrt())


def main():
    for case in CASES:
        graph = build(case)
        d = derive_for(graph, SGD)
        reading = onset.init_reading(d).grad["w"].get("width")
        stated = PREMISE in {s.name for s in d.stated}
        rms = [[measured_rms(graph, d, r, seed) for r in RATIOS] for seed in SEEDS]
        slopes = [math.log(row[-1] / row[0]) / math.log(RATIOS[-1] / RATIOS[0]) for row in rms]
        print(f"{case}: engine init reading width^{reading}, premise {'stated' if stated else 'not stated'}; "
              f"measured exponent per seed {', '.join(f'{s:+.3f}' for s in slopes)}; "
              f"rms at the largest width {', '.join(f'{row[-1]:.2e}' for row in rms)}")


if __name__ == "__main__":
    main()
