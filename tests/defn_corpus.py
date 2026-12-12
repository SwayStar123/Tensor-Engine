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


def feature_moves():
    g = Graph()
    d, half, pair = g.dim("d", base_size=6), g.dim("half", base_size=3), g.dim("pair", base_size=2)
    x = g.input("x", d, encoding=DENSE)
    x = g.rope(x, "fixed", d, inverse=True, frequencies=(1., .3, .025), position_scale=0.25)
    x = g.rope(x, "buffered", d, buffer="angles")
    x = g.rope(x, "identity", d, position_scale=0)
    x = g.expand(x, (pair, g.dim("double", base_size=12)), "copies", new=(0,))
    x = g.slice(x, (pair, d), "middle", select={1: (0.25, 0.75)})
    y = g.reshape(x, (pair, d), "perm", order=(0, 2, 1, 3))
    y = g.rope(y, "rotated", d, base=16)
    y = g.reshape(y, (pair, d), "back", order=(0, 2, 1, 3))
    y = g.slice(y, (d,), "second")
    y.producer.attrs["physical_index"] = (2, 1)
    first = g.slice(y, (half,), "first", select={0: (0, 0.5)}, position_index=(1, slice(None, None, 2)))
    last = g.slice(y, (half,), "last", select={0: (0.5, 1)}, position_index=(1, [1, 3, 0]))
    joined = g.concat([first, last], (d,), "joined")
    z = g.concat([joined, y], (d,), "tokens", along="positions", physical_axis=-2)
    g.loss(g.linear(g.slice(z, (d,), "pick", position_index=(1, -1)), g.dim("out"), "W"), MSE)
    return g


def rotary_inputs(model):
    setattr(model, model._fixed_buffer_names["angles", 0], torch.tensor([.1, .2, .4], dtype=torch.float64))
    return draw_inputs(model, 2, 5)


def spatial_moves():
    g = Graph()
    c, taps, flat = g.dim("c", base_size=3), g.dim("taps", base_size=4), g.dim("flat", base_size=12)
    x = g.input("x", c, encoding=DENSE)
    image = g.reshape(x, (c,), "image")
    image.producer.attrs.update(physical_shape=("batch", c, 5, 4), source_batch_axis=0)
    cropped = g.spatial_transform(image, "crop", ("pad", (-1, 0, 0, -1), 0.))
    resized = g.spatial_transform(cropped, "nearest", ("interpolate", (1.5, 2)))
    y = g.unfold(resized, (c, taps), "patches", dict(kind="spatial", kernel_size=2, stride=2, padding=1, dilation=2))
    y = g.reshape(y, (flat,), "packed")
    y.producer.attrs.update(physical_identity=True)
    y.layout = ("batch", flat, 9)
    y = g.reshape(y, (flat,), "rows", order=(0, 2, 1))
    g.loss(g.linear(y, g.dim("out"), "W"), MSE)
    y = g.unfold(x, (c, taps), "windows", dict(kind="tensor", dimension=1, size=4, step=3))
    g.loss(g.linear(y, g.dims["out"], "V"), MSE)
    for i, config in enumerate((dict(kind="avg", kernel_size=3, padding=1, stride=2, count_include_pad=False),
                                dict(kind="avg", kernel_size=2, stride=2, ceil_mode=True),
                                dict(kind="avg", kernel_size=2, divisor_override=3),
                                dict(kind="max", kernel_size=2, padding=1, dilation=2, stride=2, ceil_mode=True),
                                dict(kind="adaptive_avg", output_size=(None, 3)),
                                dict(kind="adaptive_max", output_size=(3, 2)))):
        pooled = g.spatial_pool(image, f"pool{i}", config)
        z = g.reshape(pooled, (c,), f"tokens{i}")
        z.producer.attrs.update(physical_shape=("batch", "infer", c), source_batch_axis=0)
        g.loss(g.linear(z, g.dims["out"], f"W{i}"), MSE)
    return g


def pair_moves():
    g = Graph()
    d, h = g.dim("d"), g.dim("h")
    x = g.input("x", (h, d), encoding=DENSE)
    scores = g.contract(x, x, over=d, name="scores")
    joined = g.concat([scores, scores], scores.dims, "keys", along="positions")
    rows = g.slice(joined, (h,), "queries", position_index=(1, slice(1, None)))
    keys = g.slice(rows, (h,), "even", position_index=(2, slice(None, None, 2)))
    pick = g.slice(keys, (h,), "value", position_index=(2, 0))
    g.loss(g.linear(pick, g.dim("out"), "W"), MSE)
    return g


def broadcast_join():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    y = g.concat([x, first], (g.dim("joint", base_size=6),), "broadcast")
    g.loss(g.linear(y, g.dim("out"), "W"), MSE)
    return g


def grid_moves():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    rows = g.reshape(x, (d,), "rows")
    rows.producer.attrs.update(physical_shape=("batch", 2, 3, d), source_batch_axis=0)
    joined = g.concat([rows, rows], (d,), "columns", along="positions", physical_axis=2)
    column = g.slice(joined, (d,), "column", position_index=(2, 1))
    batches = g.concat([column, column], (d,), "batches", along="positions", physical_axis=0)
    g.loss(g.linear(g.slice(batches, (d,), "same"), g.dim("out"), "W"), MSE)
    return g


VARIANTS = {"grid_moves": (grid_moves, None, drawn(6)),
            "feature_moves": (feature_moves, None, rotary_inputs),
            "spatial_moves": (spatial_moves, None, drawn(20)),
            "pair_moves": (pair_moves, {}, drawn(5)),
            "broadcast_join": (broadcast_join, None, drawn(5)),
            **{f"delta_rule_{decay}_{beta}_{erase}": (lambda decay=decay, beta=beta, erase=erase: delta_rule(
                   decay, beta, erase), {"heads": 2, "dk": 4, "dv": 3, "hv": 6}, drawn(5))
               for decay, beta, erase in (("channel", True, True), ("head", False, True), (None, True, False),
                                          ("channel", False, False))},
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
