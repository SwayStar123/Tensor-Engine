"""Graphs carrying each kind with a term (`Primitive.defn`) beyond the derivation grid: the zoo's, attribute variants
(delta rule decays, routing bias and eps, masked attention, traced statistics) and the conformance graphs."""
import torch
from torch import nn

from tensor_engine import trace
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo import models
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.test_batch_norm_statistics import CASES as STATISTICS
from tests.test_batch_norm_statistics import _images
from tests.test_streammix import _indexer_graph

ZOO = {"mlp": models.mlp, "transformer": lambda: models.transformer(qk_norm=True, glu=True),
       "attention": models.attention_block, "deep": models.deep_transformer,
       "moe": lambda: models.topk_moe(False, normalize=True, top=2), "moe_unnormalized": lambda: models.topk_moe(True),
       "lookup": models.lookup_mlp, "tied": lambda: models.lookup_mlp(tied=True), "gpt": models.gpt}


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


def dim_lead():
    """A norm, an activation and a matrix applied across a dim laid out as a lead axis
    (``test_a_dim_lead_axis_counts_its_base_size``'s)."""
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.seq, group, d)
    g.loss(g.linear(g.act(g.norm(x, "h"), "relu", "a"), g.dim("out"), "W"), MSE)
    return g


def grouped_conv(stride):
    from tests.test_frontend import GroupedCNN

    def build(width):
        model = GroupedCNN(width, 2, 2)
        model.conv.stride = (stride, stride)
        return model
    return traced(build,
                  lambda m: (torch.randn(2, m.conv.in_channels, 5, 6),), (8, 16), "BCHW", CROSS_ENTROPY)


def mix_targets():
    g = Graph()
    d, n, m = g.dim("d", width=1), g.dim("n"), g.dim("m")
    x = g.input("x", d, encoding=DENSE)
    weights = g.sinkhorn(g.linear(x, (n, m), "logits"), n, m, "weights", iters=1, eps=0.01)
    mixed = g.mix(weights, g.linear(x, (n, d), "values"), n, "mixed")
    g.loss(g.linear(mixed, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def growing_taps():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", (g.dim("h"), d), encoding=DENSE)
    y = g.shortconv(x, g.dim("taps", length=1), "conv")
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def reduced_axes():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    x = g.input("x", (d, n, n), encoding=DENSE)
    x.layout = ("batch", g.seq, n, d, n)
    y = g.feature_reduce(x, (n, n), d, "sum", "sum", (-1, 2), False)
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def permuted_mix():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    values = g.input("v", (n, d), encoding=DENSE)
    values.layout = ("batch", n, g.seq, d)
    y = g.mix(g.input("w", n, encoding=DENSE), values, n, "mix")
    y.producer.attrs["values_order"] = (0, 2, 1, 3)
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


def transposed(name, axis):
    def inputs(model):
        xs = draw_inputs(model, 2, 5)
        xs[name] = xs[name].transpose(2, axis)
        return xs
    return inputs


def grouped_lookup():
    g = Graph()
    d, group = g.dim("d", width=1), g.dim("group")
    x = g.grouped(g.input("tokens", g.dim("vocab")), group, d, "embed")
    g.loss(g.linear(x, g.dim("out"), "head"), CROSS_ENTROPY)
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
            "grouped_conv": grouped_conv(1),
            "grouped_strided": grouped_conv(2),
            "grouped_lookup": (grouped_lookup, {"group": 3}, drawn(5)),
            "mix_targets": (mix_targets, {"n": 3, "m": 3}, drawn(5)),
            "mix_keys": (_indexer_graph, {"heads": 3, "hd": 4}, drawn(5)),
            "mix_permuted": (permuted_mix, {"n": 3}, transposed("v", 1)),
            "shortconv_growing": (growing_taps, {"h": 2, "taps": 7}, drawn(5)),
            "feature_reduce_axes": (reduced_axes, {"n": 3}, transposed("x", 3)),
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
