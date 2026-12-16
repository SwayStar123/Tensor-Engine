"""`orthogonal mixed terms` at the multi-stream residual's branch gradient db = K sum_k c_k g_k (claims.WEIGHTED_SUM_ORTHOGONAL,
read at init): the ratio E[(sum_k c_k g_k)^2] / E[sum_k (c_k g_k)^2], 1 where the terms are pairwise orthogonal, n
where they are aligned. Negative control: a positive write (a sigmoid gate) and one readout shared by the streams, which
start as copies, so the streams' gradients are near one vector and the terms add coherently. Clean control: a
mean-zero write (the gate's map without the sigmoid) keeps them orthogonal. No mix reads the streams, so the premise
can come only from the update's own backward; each init-scale derivation must state it.

    python -m experiments.premises.hyper_orthogonal
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import ORTHOGONAL_TERMS, Assumptions, GradientScale
from tensor_engine.exponents import Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _inputs, _ratios

SEEDS, BATCH, SEQ, VOCAB = (0, 1, 2), 4, 8, 64


def build(streams: int, width: int, positive: bool) -> Graph:
    """Copied streams, one multi-stream update whose branch reads the normed streams through a linear map, and one
    readout shared by the streams, each read out to the loss; the write a sigmoid gate (positive) or the gate's map
    alone (mean zero)."""
    g = Graph()
    vocab, d, n = g.dim("vocab", base_size=VOCAB), g.dim("d", base_size=width, width=1), g.dim("n", base_size=streams)
    d_ff = g.dim("d_ff", base_size=width, width=1)
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "stream",
                 depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        return g.bias(g.linear(xh, dims, "W_" + name), "S_" + name, zero_init=True)

    C = g.act(gate((n,), "post"), "sigmoid", name="C") if positive else gate((n,), "post")
    B = g.sinkhorn(gate((n, n), "res"), n, n, "B")
    branch = g.linear(g.act(g.linear(xh, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res")
    g.loss(g.linear(g.norm(X, "xf", gain=False), vocab, "head", over=(d,)), CROSS_ENTROPY)
    return g


def ratio(graph: Graph, derivation, rules, width: int, streams: int, seed: int) -> float:
    """E[(sum_k c_k g_k)^2] / E[sum_k (c_k g_k)^2] at init, over batch, positions and features."""
    torch.manual_seed(seed)
    shape = Shape({"vocab": VOCAB, "d": width, "n": streams, "d_ff": width}, _ratios("width", 1), {"stream": 1})
    model = GraphModel(graph, derivation, rules, shape)
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=_inputs(graph, shape, BATCH, SEQ))
    targets = torch.randint(0, VOCAB, (BATCH, SEQ, 1)).expand(-1, -1, streams)     # one target, read by every stream
    torch.nn.functional.cross_entropy(logits.flatten(0, 2), targets.flatten()).backward()
    c = rec[graph.tensors["res"].producer.inputs[2].name][0].detach()     # (batch, positions, n)
    terms = c.unsqueeze(-1) * rec["res"][0].grad                         # c_k g_k: (batch, positions, n, d)
    return float(terms.sum(2).pow(2).mean() / terms.pow(2).sum(2).mean())


def run(streams: int, width: int, positive: bool) -> tuple[list[float], bool]:
    graph = build(streams, width, positive)
    derivation = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT),
                            init_independent_of=("depth",))
    stated = ORTHOGONAL_TERMS in derivation.stated
    rules = parameterize(derivation, ADAM)
    return [ratio(graph, derivation, rules, width, streams, seed) for seed in SEEDS], stated


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print("orthogonal reading: ratio 1; aligned terms: ratio n")
    for positive, label in ((True, "negative (positive write, streams read alike)"), (False, "clean (mean-zero write)")):
        print(label)
        for streams, width in ((2, 64), (4, 64), (8, 64), (4, 32), (4, 128)):
            ratios, stated = run(streams, width, positive)
            print(f"  n={streams} width={width}: ratio {np.mean(ratios):.3f} +- {np.std(ratios):.3f} "
                  f"(seeds {', '.join(f'{r:.3f}' for r in ratios)}), premise stated: {stated}")


if __name__ == "__main__":
    main()
