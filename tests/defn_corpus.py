"""Graphs carrying each kind with a term (`Primitive.defn`) beyond the derivation grid: the zoo's, attribute variants
(delta rule decays, routing bias and eps, masked attention, traced statistics) and the conformance graphs."""
from fractions import Fraction

import torch
from torch import nn

from tensor_engine import Mono, trace
from tensor_engine.exponents import ONE
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo import models
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.keymask import conformance_graph as masked_keys
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.test_batch_norm_statistics import CASES as STATISTICS
from tests.test_batch_norm_statistics import _images
from tests.test_streammix import _indexer_graph

ZOO = {"mlp": models.mlp, "transformer": lambda: models.transformer(qk_norm=True, glu=True),
       "attention": models.attention_block, "deep": models.deep_transformer,
       "moe": lambda: models.topk_moe(False, normalize=True, top=2), "moe_unnormalized": lambda: models.topk_moe(True),
       "lookup": models.lookup_mlp, "tied": lambda: models.lookup_mlp(tied=True), "gpt": models.gpt}


def coordinatewise():
    """Parameters varying on a non-trailing dim, a suffix and no dim, and the back half of a packed bias."""
    g = Graph()
    heads, d, packed = g.dim("heads"), g.dim("d", width=1), g.dim("packed", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), (heads, d), "embed")
    a = g.gain(h, "a", (heads,))
    b = g.bias(h, "b", (d,), zero_init=False, param_slice=(Fraction(1, 2), Fraction(1)), param_dims=(packed,))
    y = g.lerp(a, b, "lerp", "weight", (d,))
    y = g.lerp(g.gain(y, "scalar", ()), h, "skip", "alpha")
    y = g.dropout(y, per="example", name="path")
    y = g.dropout(y, name="mask")
    y.producer.attrs["attention_layout"] = True
    g.loss(g.linear(y, g.dim("out"), "read"), MSE)
    return g


def tables():
    """A fixed row per position, divided, multiplied and added."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1), "embed")
    table = [[[1.0], [2.0], [1.0]]]
    h = g.offset(h, "fixed", value=0.5)
    h = g.offset(h, "shift", table="position")
    h.producer.attrs.update(table_value=table, table_rows=2)
    for divide in (False, True):
        h = g.scale(h, ONE, f"scale_{divide}", base_factor=2.0)
        h.producer.attrs.update(table_value=table, table_rows=2, table_divide=divide)
    g.loss(g.linear(h, g.dim("out"), "read"), MSE)
    return g


def loaded_tables():
    """Runtime selection, loaded tables on a position and a channel, and an inverse square root."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "embed")
    h = g.offset(h, "selected", table="rows")
    crop = (("getitem", (slice(None, ("input", "x", 1)),)), ("unsqueeze", (0,)))
    h.producer.attrs.update(buffer="rows", table_selection=crop, table_rows=4)
    h = g.scale(h, ONE, "gain")
    h.producer.attrs.update(buffer="channel", buffer_axis=2, physical_rank=3, buffer_rsqrt_shift=0.1)
    h = g.offset(h, "shift", table="channel")
    h.producer.attrs.update(buffer="channel", physical_rank=3, buffer_order=(0, 1, 2), buffer_negate=True)
    g.loss(g.linear(h, g.dim("out"), "read"), MSE)
    return g


def with_tables(model):
    for (name, _), storage in model._fixed_buffer_names.items():
        shape = (4, 1) if name == "rows" else (6,)
        setattr(model, storage, torch.rand(shape, dtype=torch.float64))
    return draw_inputs(model, 2, 3)


def channels():
    """A physical channel before the positions, including a shift from a slice of storage."""
    g = Graph()
    d = g.dim("channels", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", d, g.seq)
    h = g.gain(x, "gain", (d,), channel_axis=1)
    y = g.bias(h, "bias", zero_init=False, param_slice=(Fraction(0), Fraction(1, 2)),
               param_dims=(g.dim("packed", base_size=6),), channel_axis=1)
    g.loss(y, MSE)
    return g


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


class Lookup(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.table = nn.Embedding(7, width, padding_idx=0, scale_grad_by_freq=True)

    def forward(self, tokens):
        return self.table(tokens)


def lookup():
    tokens = torch.tensor([[0, 1, 1, 2], [1, 3, 0, 1]])
    return trace(Lookup, lambda _: (tokens,), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY).graph


class Strided(nn.Module):
    """A stride-2 convolution whose windows need not cover its input, pooled to a readout."""
    def __init__(self, width):
        super().__init__()
        self.conv, self.fc = nn.Conv2d(3, width, 3, stride=2, bias=False), nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean((2, 3)))


def pooling():
    g = Graph()
    d, doubled = g.dim("d"), g.dim("double")
    x = g.input("x", g.dim("in"), encoding=DENSE)
    for i, (block, overlap, bias) in enumerate(((1, False, False), (2, False, True), (2, True, False))):
        channels = doubled if overlap else d
        v, z = (g.linear(x, channels, f"{key}{i}") for key in ("v", "z"))
        y = g.pool(v, z, g.dim(f"block{i}", base_size=block), f"pooled{i}", overlap=overlap,
                   bias=bias, out=d, zero_init=False)
        g.loss(y, MSE)
    return g


def reductions():
    g = Graph()
    x = g.input("x", g.dim("d"), encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, *x.dims)
    g.loss(g.position_reduce(x, "mean", (1, -2), keepdim=True), MSE)
    g.loss(g.position_reduce(x, "sum", (-2,), operation="sum"), MSE)
    g.loss(g.position_reduce(x, "drop_first", (1,), operation="sum"), MSE)
    table = ((0, 0.5, 1), (2, 0, 0))
    for axis in (1, 2):
        g.loss(g.position_reduce(x, f"table{axis}", (axis,), operation="table", table=table), MSE)
        g.loss(g.scan(x, f"prefix{axis}", "sum", axis), MSE)
    g.loss(g.scan(x, "product", "prod", -1), MSE)
    return g


def growing():
    size = Mono.of(seq=1)
    g = Graph(seq=size, positions=size)
    g.loss(g.position_reduce(g.input("x", g.dim("d"), encoding=DENSE), "mean"), MSE)
    return g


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


def gains():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x = g.norm(x, "a", kind="l2", eps=0.25, clamp=True, constant_gain=-0.7)
    x = g.norm(x, "b", kind="rms", default_eps=True, gain=False, constant_gain=0.3)
    g.loss(g.linear(x, g.dim("out"), "W"), MSE)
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
    y = g.slice(y, (d,), "second", physical_index=(2, 1))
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
    g.loss(g.spatial_transform(image, "pure_crop", ("pad", (-1, 0), 0.25)), MSE)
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


def copied_sum(length, traced=False, uses=ONE):
    """The first position passes through an alias before broadcasting back into every row."""
    g = Graph(seq=length, positions=length, uses=uses)
    d = g.dim("d", width=1)
    data = g.input("data", g.dim("in"), encoding=DENSE)
    if traced:
        g.position_extents["data", 1] = (2, length)
        data.layout = ("batch", ("input", "data", 1), *data.dims)
    x = g.linear(data, d, "x")
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    y = g.add(x, g.act(first, "identity", "alias"), "sum")
    g.loss(g.linear(y, g.dim("out"), "readout"), MSE)
    return g


def scalar_read():
    """A sum with a copied position and a contraction with no free output feature."""
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    score = g.linear(g.add(x, first), (), "score")
    g.loss(g.expand(score, (d,), "copies", new=(0,)), MSE)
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
            "scalar_read": (scalar_read, None, drawn(5)),
            **{f"delta_rule_{decay}_{beta}_{erase}": (lambda decay=decay, beta=beta, erase=erase: delta_rule(
                   decay, beta, erase), {"heads": 2, "dk": 4, "dv": 3, "hv": 6}, drawn(5))
               for decay, beta, erase in (("channel", True, True), ("head", False, True), (None, True, False),
                                          ("channel", False, False))},
            "coordinatewise": (coordinatewise, {"heads": 2, "packed": 12}, drawn(5)),
            "tables": (tables, {}, drawn(3)),
            "normalized": (lambda: models.deep_transformer(stream="normalized"), {"heads": 3, "head_dim": 2}, drawn(5)),
            "loaded_tables": (loaded_tables, {}, with_tables),
            "channels": (channels, None, lambda model: {"x": torch.randn(2, 3, 5, dtype=torch.float64)}),
            "grouped_conv": grouped_conv(1),
            "grouped_strided": grouped_conv(2),
            "grouped_lookup": (grouped_lookup, {"group": 3}, drawn(5)),
            "mix_targets": (mix_targets, {"n": 3, "m": 3}, drawn(5)),
            "mix_keys": (_indexer_graph, {"heads": 3, "hd": 4}, drawn(5)),
            "mix_permuted": (permuted_mix, {"n": 3}, transposed("v", 1)),
            "shortconv_growing": (growing_taps, {"h": 2, "taps": 7}, drawn(5)),
            "feature_reduce_axes": (reduced_axes, {"n": 3}, transposed("x", 3)),
            "softmax_one": (single_key, {}, drawn(1)),
            "softmax_all": (lambda: pair_rows(4), {}, drawn(4)),
            "sink_empty": (empty_pool, {}, drawn(3)),
            "sink_window": (lambda: pair_rows(5, sink=True), {}, drawn(5)),
            "group_rows": (lambda: grouped_rows(1), {}, drawn(6)),
            "group_columns": (lambda: grouped_rows(0), {}, lambda model: draw_inputs(model, 6, 2)),
            "per_head": (per_head, {}, drawn(5)),
            "head_selection": (head_selection, {}, drawn(5)),
            "partial_group": (masked_keys, {"block": 2}, drawn(5)),
            "depth_random": (lambda: attnres_graph(zero_init=False), {"heads": 3, "head_dim": 2}, drawn(5)),
            "pool_slots": (pooling, {"double": 12}, drawn(5)),
            "reductions": (reductions, {}, lambda model: {"x": torch.randn(2, 3, 3, 6, dtype=torch.float64)}),
            "growing_mean": (growing, {}, drawn(5)),
            "scalar_maps": (scalar_maps, {}, drawn(3)),
            "embedding_options": (lookup, None, drawn(4)),
            "norm_gains": (gains, {}, drawn(5)),
            "linear_dim_lead": (dim_lead, {"group": 3, "d": 4, "out": 2},
                                lambda model: {"x": torch.randn(2, 5, 3, 4, dtype=torch.float64)}),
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
