"""Graphs carrying each kind with a term (`Primitive.defn`) beyond the derivation grid: the zoo's, attribute variants
(delta rule decays, routing bias and eps, masked attention, traced statistics) and the conformance graphs."""
import torch
from torch import nn

from tensor_engine import trace
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo import models
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases
from tensor_engine.primitives.keymask import conformance_graph as masked_keys
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.test_batch_norm_statistics import CASES as STATISTICS
from tests.test_batch_norm_statistics import _images

ZOO = {"mlp": models.mlp, "transformer": lambda: models.transformer(qk_norm=True, glu=True),
       "attention": models.attention_block, "deep": models.deep_transformer,
       "moe": lambda: models.topk_moe(False, normalize=True, top=2), "moe_unnormalized": lambda: models.topk_moe(True),
       "lookup": models.lookup_mlp, "tied": lambda: models.lookup_mlp(tied=True), "gpt": models.gpt}


def pair_rows(keys, sink=False):
    """Multi-axis contraction and fixed key counts, with a shared score table or a window and a sink."""
    g = Graph()
    d, a, b = g.dim("d", width=1), g.dim("a"), g.dim("b")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "embed")
    q, k = (g.linear(h, (a, b), name) for name in ("W_q", "W_k"))
    scores = g.contract(q, k, over=(a, b), name="scores", key_count=keys)
    if sink:
        window = g.keymask(scores, "window", "window", count=g.dim("span", base_size=2))
        probs = g.sink_softmax(window, "p", zero_init=False)
    else:
        index = tuple(tuple((i + j) % 2 for j in range(keys)) for i in range(keys))
        scores = g.score_bias(scores, "biased", g.dim("rows", base_size=2), index, zero_init=False)
        probs = g.softmax(scores, "p", mask="none", key_count=keys)
    g.loss(g.linear(g.attend(probs, h, "attended"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def empty_pool():
    g = Graph()
    d = g.dim("feature")
    x = g.input("x", d, encoding=DENSE)
    pooled = g.pool(x, x, g.dim("block", base_size=4), "pooled", bias=False)
    scores = g.contract(x, pooled, d, "scores")
    probs = g.sink_softmax(scores, "p")
    g.loss(g.attend(probs, pooled, "y"), MSE)
    return g


def single_key():
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding=DENSE)
    scores = g.contract(x, x, d, "scores", key_count=1)
    g.loss(g.attend(g.softmax(scores, "p"), x, "y"), MSE)
    return g


def per_head():
    g = Graph()
    dims = (g.dim("heads"), g.dim("feature"))
    x = g.input("x", dims, encoding=DENSE)
    g.loss(g.feature_softmax(x, dims[-1], "p"), MSE)
    return g


def grouped_rows(axis):
    g = Graph()
    d = g.dim("feature")
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.seq, d) if axis == 1 else (g.seq, "batch", d)
    g.loss(g.group_softmax(x, axis, (0, 2, 0, 1, 2, 2), "p"), MSE)
    return g


def head_selection():
    g = Graph()
    d, heads = g.dim("d"), g.dim("heads")
    x = g.input("x", (heads, d), encoding=DENSE)
    scores = g.contract(x, x, over=d, name="scores", key_count=g.dim("keys", base_size=5))
    shown = g.keymask(scores, "shown", "topk", selector=scores, count=g.dim("n", base_size=2))
    g.loss(g.softmax(shown, "p", mask="none"), MSE)
    return g


def delta_rule(decay, beta, erase):
    """A delta-rule read (`delta_rule.conformance_graph`'s) with a per-channel, per-head or no decay, with or without a
    write strength, erasing or not."""
    g = Graph()
    d, heads, dk, dv, out = g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    b = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None
    a = None if decay is None else g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_decay"),
                                         "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, a, b, "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def route(selection_bias, eps):
    """`models.topk_moe`'s routing with a selection bias or a normaliser's eps."""
    g = Graph()
    d, experts, ff = g.dim("d_model", width=1), g.dim("experts", base_size=4), g.dim("ff", width=1)
    vocab = g.dim("vocab")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "up"), "relu", "hidden"), experts, d, "down")
    routed = g.route(scores, values, experts, g.dim("topk", base_size=2), "routed", selection_bias=selection_bias,
                     eps=eps, buffer="routed_bias" if selection_bias else None)
    g.loss(g.linear(routed, vocab, "head"), CROSS_ENTROPY)
    return g


class Strided(nn.Module):
    """A stride-2 convolution whose windows need not cover its input, pooled to a readout."""
    def __init__(self, width):
        super().__init__()
        self.conv, self.fc = nn.Conv2d(3, width, 3, stride=2, bias=False), nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean((2, 3)))


def scalar_maps():
    """A fixed gain, a clamped root and the activation shapes not needed by the replicas."""
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W")
    x = g.norm(x, "fixed", kind="l2", gain=False, constant_gain=0.5, clamp=True, eps=1e-5)
    x = g.act(x, "leaky_relu", negative_slope=0.125)
    for name in ("identity", "gelu_tanh", "sin", "abs", "relu6", "hardswish", "hardsigmoid", "tanh", "exp", "sqrt"):
        x = g.act(x, name, name)
    g.loss(g.linear(x, g.dim("out"), "head"), MSE)
    return g


def dim_lead():
    """A norm, an activation and a matrix applied across a dim laid out as a lead axis
    (``test_a_dim_lead_axis_counts_its_base_size``'s)."""
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.seq, group, d)
    g.loss(g.linear(g.act(g.norm(x, "h"), "relu", "a"), g.dim("out"), "W"), MSE)
    return g


def drawn(seq):
    return lambda model: draw_inputs(model, 2, seq)


def biased(model):
    """`drawn` with every fixed buffer (a selection bias) loaded with draws."""
    for (name, _), storage in model._fixed_buffer_names.items():
        op = next(op for op in model.graph.ops if op.attrs.get("buffer") == name)
        setattr(model, storage, torch.randn(model.ctx.size(op.inputs[0].dims[0]), dtype=torch.float64))
    return draw_inputs(model, 2, 5)


def traced(build_, example, widths, layout, objective):
    """A traced module's case: its graph at its own base sizes, run on its example input."""
    module = build_((widths or AXES["width"])[0])
    return (lambda: trace(build_, example, widths, {"x": layout}, axes=AXES if widths is None else None,
                          objective=objective).graph, None, lambda model: {"x": example(module)[0].double()})


VARIANTS = {**{f"delta_rule_{decay}_{beta}_{erase}": (lambda decay=decay, beta=beta, erase=erase: delta_rule(
                   decay, beta, erase), {"heads": 2, "dk": 4, "dv": 3, "hv": 6}, drawn(5))
               for decay, beta, erase in (("channel", True, True), ("head", False, True), (None, True, False),
                                          ("channel", False, False))},
            "softmax_one": (single_key, {}, drawn(1)),
            "softmax_all": (lambda: pair_rows(4), {}, drawn(4)),
            "sink_empty": (empty_pool, {}, drawn(3)),
            "sink_window": (lambda: pair_rows(5, sink=True), {}, drawn(5)),
            "group_rows": (lambda: grouped_rows(1), {}, drawn(6)),
            "group_columns": (lambda: grouped_rows(0), {}, lambda model: draw_inputs(model, 6, 2)),
            "per_head": (per_head, {}, drawn(5)),
            "head_selection": (head_selection, {}, drawn(5)),
            "partial_group": (masked_keys, {"block": 2}, drawn(5)),
            "scalar_maps": (scalar_maps, {}, drawn(3)),
            "linear_dim_lead": (dim_lead, {"group": 3, "d": 4, "out": 2}, drawn(5)),
            "route_bias": (lambda: route(True, 0.0), {}, biased), "route_eps": (lambda: route(False, 1e-6), {}, drawn(5)),
            "attention_window": traced(lambda width: MaskedAttention(width, "sdpa", "window"), attention_example, None,
                                       "BTF", MSE),
            **{f"traced_{name}": traced(*STATISTICS[name][:2], (16, 32), STATISTICS[name][2], CROSS_ENTROPY)
               for name in ("batch_norm_1d", "batch_norm_2d", "l2_over_batch", "layer_norm", "group_norm")},
            "traced_strided_conv": traced(Strided, _images(2), (16, 32), "BCHW", CROSS_ENTROPY)}
"""name -> (graph, base sizes (None: the graph's own), its inputs for the model)."""


def graph(make):
    graph = make()
    return graph[0] if isinstance(graph, tuple) else graph


def corpus(kinds) -> dict:
    """name -> (graph, base sizes, inputs): the zoo's graphs, the variants, and each conformance graph with an op of
    ``kinds``."""
    cases = {name: (make, {"heads": 3, "head_dim": 2}, drawn(5)) for name, make in ZOO.items()} | VARIANTS
    for kind, case in sorted(conformance_cases().items()):
        kwargs = dict(case.kwargs)
        if any(op.kind in kinds for op in graph(case.graph).ops):
            cases[f"conformance_{kind}"] = (case.graph, kwargs.get("base", {}), drawn(kwargs.get("seq", 5)))
    return cases
