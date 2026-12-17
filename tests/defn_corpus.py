"""Graphs carrying each kind with a term (`Primitive.defn`) beyond the derivation grid: the zoo's, attribute variants
(delta rule decays, routing bias and eps, masked attention, traced statistics) and the conformance graphs."""
from fractions import Fraction

import torch
from torch import nn

from tensor_engine import Mono, trace
from tensor_engine.exponents import ONE
from tensor_engine.graph import DENSE, Count, Graph, Reduction
from tensor_engine.model_zoo import models
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives import conformance_cases
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.keymask import conformance_graph as masked_keys
from tensor_engine.validate import draw_inputs
from tests.frontend_cases_layout import AXES, MaskedAttention, attention_example
from tests.test_batch_norm_statistics import CASES as STATISTICS
from tests.test_batch_norm_statistics import _images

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
    """A plain multiple, then a fixed row per position, divided, multiplied and added."""
    g = Graph()
    h = g.scale(g.linear(g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1), "embed"), ONE, "plain",
                base_factor=2.0)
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
    x.layout = ("batch", d, g.counts.seq)
    h = g.gain(x, "gain", (d,), channel_axis=1)
    y = g.bias(h, "bias", zero_init=False, param_slice=(Fraction(0), Fraction(1, 2)),
               param_dims=(g.dim("packed", base_size=6),), channel_axis=1)
    g.loss(y, MSE)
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
    x.layout = ("batch", g.counts.seq, d) if axis == 1 else (g.counts.seq, "batch", d)
    g.loss(g.group_softmax(x, axis, (0, 2, 0, 1, 2, 2), "p"), MSE)
    return g


def head_selection(count=2):
    g = Graph()
    d, heads = g.dim("d"), g.dim("heads")
    x = g.input("x", (heads, d), encoding=DENSE)
    scores = g.contract(x, x, over=d, name="scores", key_count=g.dim("keys", base_size=5))
    shown = g.keymask(scores, "shown", "topk", selector=scores, count=g.dim("n", base_size=count))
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


class Grouped(nn.Module):
    """A padded convolution in three groups, so its input and output channels are packed per group."""
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, 3 * width, 3, padding=1, groups=3, bias=False)
        self.fc = nn.Linear(3 * width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean((2, 3)))


def dim_lead():
    """A norm, an activation and a matrix applied across a dim laid out as a lead axis
    (``test_a_dim_lead_axis_counts_its_base_size``'s)."""
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, group, d)
    g.loss(g.linear(g.act(g.norm(x, "h"), "relu", "a"), g.dim("out"), "W"), MSE)
    return g


def broadcast_add():
    """A sum of a stream and its first position, broadcast along the positions."""
    g = Graph()
    w = g.dim("w", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), w, "W_in")
    g.loss(g.linear(g.add(h, g.slice(h, (w,), "token", position_index=(1, slice(0, 1)))), g.dim("out"), "W_out"), MSE)
    return g


class PositionFirst(nn.Module):
    """`GPT`'s embeddings summed with the position table first: the operand lacking the batch axis leads."""
    def __init__(self, width):
        super().__init__()
        self.wte, self.wpe, self.head = nn.Embedding(64, width), nn.Embedding(16, width), nn.Linear(width, 64)

    def forward(self, idx):
        return self.head(self.wpe(torch.arange(idx.shape[1])) + self.wte(idx))


def outer_positions():
    """A sum of a row and a column of positions: two position axes, each one operand's singleton."""
    g = Graph()
    d = g.dim("d", width=1)
    a, b = g.input("a", d, encoding=DENSE), g.input("b", d, encoding=DENSE)
    a.layout, b.layout = ("batch", 1, g.counts.seq, d), ("batch", g.counts.seq, 1, d)
    g.loss(g.linear(g.add(a, b), g.dim("out"), "W"), CROSS_ENTROPY)
    return g


def folded_inner_position():
    """A slice without coordinates of an input with two position axes, regrouping features of one extent."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1)
    x = g.input("x", a, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, a)
    g.loss(g.linear(g.slice(x, (b,), "s"), g.dim("out"), "W"), MSE)
    return g


def moves():
    """Pools (padded, dilated, ceil-mode, adaptive), resizes, window gathers, reductions over a feature and a position
    axis (a fixed table too), repeated and new feature axes: the variants the conformance graphs lack."""
    g = Graph()
    width, out = g.dim("width", width=1), g.dim("out")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 3, 4), source_batch_axis=0)
    one = {"kind": "adaptive_avg", "output_size": 1}

    def head(t, name):
        pooled = g.spatial_pool(t, name + "_one", one, input_shape=t.physical_layout)
        tokens = g.reshape(pooled, t.dims, name + "_tokens")
        tokens.producer.attrs.update(physical_shape=("batch", 1, width), source_batch_axis=0)
        g.loss(g.linear(tokens, out, "W_" + name), CROSS_ENTROPY)

    shape = ("batch", width, 3, 4)
    pools = {"max": {"kind": "max", "kernel_size": 2, "stride": 2, "padding": 1, "dilation": 2, "ceil_mode": True},
             "avg": {"kind": "avg", "kernel_size": 3, "stride": 2, "padding": 1, "ceil_mode": True,
                     "count_include_pad": False},
             "divided": {"kind": "avg", "kernel_size": (2, 3), "divisor_override": 4},
             "adaptive_avg": {"kind": "adaptive_avg", "output_size": (2, None)},
             "adaptive_max": {"kind": "adaptive_max", "output_size": (2, 3)}}
    for name, config in pools.items():
        head(g.spatial_pool(spatial, name, config, input_shape=shape), name)
    transforms = {"fractional": ("interpolate", (1.5, 2.5)), "doubled": ("interpolate", 2),
                  "padded": ("pad", (1, 0, 0, 2), -0.5)}
    for name, transform in transforms.items():
        head(g.spatial_transform(spatial, name, transform, input_shape=shape), name)
    taps, span = g.dim("taps"), g.dim("span")
    config = {"kind": "spatial", "kernel_size": (2, 3), "dilation": (2, 1), "padding": (1, 0), "stride": (2, 1)}
    g.unfold(spatial, (width, taps), "packed", config)
    patches = g.unfold(spatial, (width, taps), "patches", {**config, "split_taps": True})
    tokens = g.reshape(patches, patches.dims, "patch_tokens", order=(0, 3, 1, 2))
    tokens.layout = ("batch", ONE, width, taps)
    g.loss(g.linear(g.position_reduce(tokens, "patch_mean", keepdim=True), out, "W_patches"), CROSS_ENTROPY)
    rows = g.reshape(h, h.dims, "rows")
    rows.producer.attrs.update(physical_shape=("batch", 12, width), source_batch_axis=0)
    rows.layout = ("batch", g.counts.seq, width)
    windows = g.unfold(rows, (width, span), "windows", {"kind": "tensor", "dimension": 1, "size": 3, "step": 2})
    g.loss(g.linear(windows, out, "W_windows"), CROSS_ENTROPY)
    for operation in ("sum", "mean"):
        total = g.position_reduce(rows, "rows_" + operation, axes=(1,), keepdim=operation == "mean",
                                  operation=operation)
        g.loss(g.linear(total, out, "W_rows_" + operation), CROSS_ENTROPY)
    fixed = g.reshape(h, h.dims, "fixed")
    fixed.layout = ("batch", Mono(), width)
    table = [[float(i % 3) for i in range(12)], [0.5] * 12]
    mapped = g.position_reduce(fixed, "mapped", operation="table", table=table)
    g.loss(g.linear(mapped, out, "W_mapped"), CROSS_ENTROPY)
    kv, scalar = g.dim("kv_heads", base_size=2), g.dim("scalar", base_size=1)
    d, queries, copies = g.dim("head_dim", base_size=3), g.dim("heads", base_size=4), g.dim("copies", base_size=3)
    shared = g.linear(h, (kv, d), "W_kv")
    repeated = g.expand(shared, (queries, d), "repeated", new=())
    g.loss(g.linear(g.expand(repeated, (copies, queries, d), "copies", new=(0,)), out, "W_copies"), CROSS_ENTROPY)
    g.loss(g.linear(g.feature_reduce(repeated, d, queries, "over_d", "sum", (3,), False), out, "W_over_d"),
           CROSS_ENTROPY)
    both = g.feature_reduce(shared, (kv, d), (scalar, scalar), "over_both", "mean", (2, 3), True)
    g.loss(g.linear(both, out, "W_over_both"), CROSS_ENTROPY)
    return g


def joins():
    """Feature parts of unequal dims, a feature part read at one position and joined along every position, and
    positions parts with an appended zero slot."""
    g = Graph()
    a, b, out = g.dim("a", width=1), g.dim("b", width=1), g.dim("out")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), a, "W_in")
    first = g.slice(h, h.dims, "first", position_index=(1, slice(0, 1)))
    wide = g.concat([h, g.linear(h, b, "W_b")], (g.dim("ab", width=1),), "unequal")
    held = g.concat([g.linear(h, a, "W_a"), g.linear(first, b, "W_first")], (g.dim("held", width=1),), "broadcast")
    appended = g.concat([h, g.zero(first, "slot")], h.dims, "appended", along="positions")
    for t in (wide, held, appended):
        g.loss(g.linear(t, out, "W_" + t.name), CROSS_ENTROPY)
    return g


def rotary():
    """Rotations by the default, a changed base, recorded and loaded frequencies, a scaled position, inverse or not, and
    a position scale of zero (the identity)."""
    g = Graph()
    heads, d = g.dim("heads", width=1), g.dim("head_dim", base_size=4)
    x = g.linear(g.input("x", g.dim("in"), encoding=DENSE), (heads, d), "W")
    x = g.rope(g.rope(x, "plain", over=d), "inverse", over=d, inverse=True, base=100.0)
    x = g.rope(x, "recorded", over=d, position_scale=0.5, frequencies=(1.0, 0.1))
    x = g.rope(x, "loaded", over=d, buffer="freqs")
    g.loss(g.linear(g.rope(x, "still", over=d, position_scale=0), g.dim("out"), "head"), MSE)
    return g


def with_frequencies(model):
    for (name, _), storage in model._fixed_buffer_names.items():
        setattr(model, storage, torch.tensor([0.7, 0.05], dtype=torch.float64))
    return draw_inputs(model, 2, 5)


def pools():
    """Pools without a bias, with a random one, overlapped with one, and (``block`` of base size 1) of one slot each."""
    g = Graph()
    d, d2, block = g.dim("d", width=1), g.dim("d2", width=1), g.dim("block", compression=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in")
    plain = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z"), block, "unbiased", bias=False)
    biased = g.pool(g.linear(h, d, "V_v"), g.linear(h, d, "V_z"), block, "biased", zero_init=False)
    doubled = g.pool(g.linear(h, d2, "U_v"), g.linear(h, d2, "U_z"), block, "overlapped", overlap=True, out=(d,),
                     zero_init=False)
    g.loss(g.linear(g.add(g.add(plain, biased, "two"), doubled, "three"), g.dim("out"), "W_out"), MSE)
    return g


def contractions():
    """Scores over two contracted dims at the default scale, and over one at an engine-derived scale."""
    g = Graph()
    a, b, heads = g.dim("a", width=1), g.dim("b", width=1), g.dim("heads")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1), "W_in")
    q, k = (g.linear(h, (heads, a, b), name) for name in ("W_q", "W_k"))
    g.loss(g.softmax(g.contract(q, k, (a, b), "pair"), "p"))
    g.loss(g.softmax(g.contract(q, k, b, "single", scale=None, free_axes=("width",)), "p_single"), MSE)
    return g


def drawn(seq):
    return lambda model: draw_inputs(model, 2, seq)


def biased(model):
    """`drawn` with every fixed buffer (a selection bias) loaded with draws."""
    for (name, _), storage in model._fixed_buffer_names.items():
        op = next(op for op in model.graph.ops if op.attrs.get("buffer") == name)
        setattr(model, storage, torch.randn(model.ctx.size(op.inputs[0].dims[0]), dtype=torch.float64))
    return draw_inputs(model, 2, 5)


def scans():
    """Prefix sums along each position axis of a two-position-axis input, and a prefix product."""
    g = Graph()
    x = g.input("x", g.dim("d"), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, *x.dims)
    for axis in (1, 2):
        g.loss(g.scan(x, f"prefix{axis}", "sum", axis), MSE)
    g.loss(g.scan(x, "product", "prod", -1), MSE)
    return g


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
            "sink_window": (lambda: pair_rows(5, sink=True), {}, drawn(5)),
            "group_rows": (lambda: grouped_rows(1), {}, drawn(6)),
            "group_columns": (lambda: grouped_rows(0), {}, lambda model: draw_inputs(model, 6, 2)),
            "per_head": (per_head, {}, drawn(5)),
            "head_selection": (head_selection, {}, drawn(5)),
            "head_selection_one": (lambda: head_selection(1), {}, drawn(5)),
            "head_selection_over": (lambda: head_selection(8), {}, drawn(5)),
            "partial_group": (masked_keys, {"block": 2}, drawn(5)),
            "coordinatewise": (coordinatewise, {"heads": 2, "packed": 12}, drawn(5)),
            "tables": (tables, {}, drawn(3)),
            "normalized": (lambda: models.deep_transformer(stream="normalized"), {"heads": 3, "head_dim": 2}, drawn(5)),
            "loaded_tables": (loaded_tables, {}, with_tables),
            "channels": (channels, None, lambda model: {"x": torch.randn(2, 3, 5, dtype=torch.float64)}),
            "scalar_maps": (scalar_maps, {}, drawn(3)),
            "norm_gains": (gains, {}, drawn(5)),
            "linear_dim_lead": (dim_lead, {"group": 3, "d": 4, "out": 2}, drawn(5)),
            "slice_two_positions": (folded_inner_position, {"a": 4, "b": 4, "out": 2},
                                    lambda model: {"x": torch.randn(2, 3, 5, 4, dtype=torch.float64)}),
            "add_outer_positions": (outer_positions, {"d": 4, "out": 2},
                                    lambda model: {"a": torch.randn(2, 1, 3, 4, dtype=torch.float64),
                                                   "b": torch.randn(2, 3, 1, 4, dtype=torch.float64)}),
            "add_broadcast": (broadcast_add, {"w": 4, "in": 3, "out": 2}, drawn(5)),
            "traced_position_first": (lambda: trace(PositionFirst, lambda module: (torch.randint(0, 64, (2, 16)),),
                                                    (32, 64), {"idx": "BT"}, objective=CROSS_ENTROPY).graph,
                                      None, drawn(16)),
            "traced_gpt": (lambda: trace(GPT, lambda module: (torch.randint(0, 64, (2, 16)),), (32, 64),
                                         {"idx": "BT"}, objective=CROSS_ENTROPY).graph, None, drawn(16)),
            "depth_random": (lambda: attnres_graph(zero_init=False), {"heads": 3, "head_dim": 2}, drawn(5)),
            "scans": (scans, {}, lambda model: {"x": torch.randn(2, 3, 3, 6, dtype=torch.float64)}),
            "joins": (joins, {"in": 4, "a": 3, "b": 5, "ab": 8, "held": 8, "out": 2}, drawn(5)),
            "moves": (moves, {"in": 4, "width": 6, "out": 3, "taps": 6, "span": 3}, drawn(12)),
            "rotary": (rotary, {"heads": 3}, with_frequencies),
            "pool_blocks": (pools, {"in": 3, "d": 4, "d2": 8, "out": 2, "block": 2}, drawn(6)),
            "pool_one_slot": (pools, {"in": 3, "d": 4, "d2": 8, "out": 2, "block": 1}, drawn(6)),
            "contract_over_two": (contractions, {"in": 3, "d": 4, "a": 2, "b": 3, "heads": 3}, drawn(5)),
            "parallel_block": (models.parallel_block, {"heads": 3, "kv_heads": 1, "head_dim": 2}, drawn(5)),
            "modern": (lambda: models.deep_transformer(modern=True), {"heads": 3, "head_dim": 2}, drawn(5)),
            "route_bias": (lambda: route(True, 0.0), {}, biased), "route_eps": (lambda: route(False, 1e-6), {}, drawn(5)),
            "attention_window": traced(lambda width: MaskedAttention(width, "sdpa", "window"), attention_example, None,
                                       "BTF", MSE),
            **{f"traced_{name}": traced(*STATISTICS[name][:2], (16, 32), STATISTICS[name][2], CROSS_ENTROPY)
               for name in ("batch_norm_1d", "batch_norm_2d", "l2_over_batch", "layer_norm", "group_norm")},
            "traced_strided_conv": traced(Strided, _images(2), (16, 32), "BCHW", CROSS_ENTROPY),
            "traced_grouped_conv": traced(Grouped, _images(2), (16, 32), "BCHW", CROSS_ENTROPY)}
"""name -> (graph, base sizes (None: the graph's own), its inputs for the model)."""


def write_fold(op):
    """The residual write of ``op`` as a fold over its blocks: the stream plus the engine's factor times the branch."""
    from tensor_engine.defn import term
    labels = (term.B, term.P, *term.features(op.output.dims))
    stream, branch = term.Input(labels, 0), term.Input(labels, 1)
    step = term.co("add", stream, term.co("mul", branch, term.Fac()))
    return term.Defn(term.Fold(labels, step, stream, op.attrs["depth"]))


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


def _draw(*shape):
    return torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(len(shape)))


def _norm_over_one_position_axis():
    """A norm over axis 2 of (batch, positions, positions, d): the statistic of a row of the second position axis,
    one row zero (eps 0: its divisor is zero)."""
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, d)
    over = Reduction.of(g, (Count(ONE, 2),), "row", ((2,), 4))
    rows = torch.tensor([[[[0.0], [0.0]], [[3.0], [4.0]]]], dtype=torch.float64)
    return g.norm(x, "n", gain=False, over=over, eps=0.0).producer, [rows], None


def _norm_over_positions(shape: tuple, axes: tuple, counts: int, gain: bool = False):
    """A norm over ``counts`` position axes (and, if ``axes`` has more, the channel before them) at executed ``axes`` of
    an input of ``shape``, eps 0: the channel's axis is recorded by the reduction, else the layout (batch, positions,
    c) places c (a traced module's tensor records the reduction's axes alone, which place no unreduced feature)."""
    g = Graph()
    channel = len(axes) > counts
    c = g.dim("c", base_size=shape[axes[0]] if channel else shape[-1])
    x = g.input("x", c, encoding=DENSE)
    x.layout = None if channel else ("batch", *[g.counts.seq] * (len(shape) - 2), c)
    over = Reduction.of(g, (*([c] if channel else []), *[Count(ONE, 2)] * counts), "n", (axes, len(shape)))
    op = g.norm(x, "n", gain=gain, over=over, eps=0.0, **({"gain_dims": (c,)} if gain else {})).producer
    return op, [_draw(*shape)], _draw(c.base_size) if gain else None


def _norm_with_a_trailing_position_axis():
    """A norm over d at executed axis 2 of (batch, positions, d, positions): the last axis is a position axis that
    stays."""
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, d, g.counts.seq)
    return g.norm(x, "n", gain=False, over=Reduction.of(g, (d,), "n", ((2,), 4))).producer, [_draw(1, 2, 3, 2)], None


def _norm_between_position_axes():
    """A norm over d of (batch, positions, c, positions, d), its reduction naming the five executed axes."""
    g = Graph()
    c, d = g.dim("c", base_size=3), g.dim("d", base_size=4)
    x = g.input("x", (c, d), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, c, g.counts.seq, d)
    return g.norm(x, "n", gain=False, over=Reduction.of(g, (d,), "n", ((4,), 5)), eps=0.0).producer, [_draw(1, 2, 3, 2, 4)], None


def _norm_of_a_tensor_without_its_size_one_axes():
    """A norm over d of (batch, d): a module's tensor without the layout's size-1 position axis."""
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, d)
    over = Reduction.of(g, (d,), "n", ((1,), 2))
    return g.norm(x, "n", gain=False, over=over, eps=0.0).producer, [_draw(3, 4)], None


def _norm_over_repeated_dim():
    """A gain norm over the last of a repeated dim (eps 0)."""
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    op = g.norm(x, "n", over=(d,), gain_dims=(d,), eps=0.0).producer
    rows, gain = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]]), torch.tensor([1.0, 2.0])
    return op, [rows.double()], gain.double()


def _attend_repeated_dim():
    """Values (d, d) read by probabilities over d: one head axis and one value axis of the same dim."""
    g = Graph()
    d = g.dim("d", base_size=2, width=1)
    x = g.input("x", (d, d), encoding=DENSE)
    op = g.attend(g.softmax(g.contract(x, x, d, "scores"), "p", mask="none"), x, "attend").producer
    return op, [_draw(1, 2, 2, 2).softmax(2), _draw(1, 2, 2, 2)], None


def _route_repeated_dim():
    """Members (n) with values (n, d, d)."""
    g = Graph()
    d, n = g.dim("d", base_size=2, width=1), g.dim("n", base_size=3)
    op = g.route(g.input("s", n, encoding=DENSE), g.input("v", (n, d, d), encoding=DENSE), n, n, "route",
                 normalize=False).producer
    return op, [_draw(1, 1, 3), _draw(1, 1, 3, 2, 2)], None


def _delta_rule_repeated_dim():
    """A read of heads (d, d) with key and value dims d."""
    g = Graph()
    d = g.dim("d", base_size=2)
    q, k, v = (g.input(name, (d, d, d), encoding=DENSE) for name in "qkv")
    return g.delta_rule(q, k, v, None, None, "delta", erase=False).producer, [_draw(1, 3, 2, 2, 2) for _ in "qkv"], None


def _linear_over_repeated_dim():
    """A matrix over two position axes and a repeated input dim."""
    g = Graph()
    d, e = g.dim("d", base_size=2), g.dim("e", base_size=3)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, d, d)
    return g.linear(x, e, "W").producer, [_draw(1, 2, 2, 2, 2)], _draw(3, 2, 2)


def _act_over_repeated_dim():
    """An activation over two position axes and a repeated dim."""
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, d, d)
    return g.act(x, "tanh", "a").producer, [_draw(1, 2, 2, 2, 2)], None


def _embedding_with_options():
    """A lookup with torch's padding row and gradient scaling by token frequency."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=4), g.dim("d", base_size=3)
    op = g.linear(g.input("tokens", vocab), d, "E").producer
    op.attrs["embedding"] = {"padding_idx": 1, "scale_grad_by_freq": True}
    return op, [torch.eye(4, dtype=torch.float64)[[1, 2, 2, 0]][None]], _draw(3, 4)


def _zero_row():
    op, xs, w = _norm_over_positions((1, 2, 2, 1), (2,), 1)
    xs[0] = torch.tensor([[[[0.0], [0.0]], [[3.0], [4.0]]]], dtype=torch.float64)
    return op, xs, w


ADVERSARIAL = {"norm_between_position_axes_by_layout": _norm_between_position_axes,
               "norm_dropping_the_size_one_axes": _norm_of_a_tensor_without_its_size_one_axes,
               "norm_one_of_two_position_axes": _norm_over_one_position_axis, "norm_before_a_position_axis":
               _norm_with_a_trailing_position_axis, "norm_zero_row_of_a_position_axis":
               _zero_row, "norm_first_of_two_position_axes":
               lambda: _norm_over_positions((2, 3, 2, 4), (1,), 1), "norm_middle_position_axes_of_five":
               lambda: _norm_over_positions((1, 2, 3, 2, 4), (2, 3), 2),
               "norm_channel_and_positions_without_a_layout": lambda: _norm_over_positions((2, 3, 2, 2), (1, 2, 3), 2),
               "norm_repeated_dim": _norm_over_repeated_dim, "attend_repeated_dim": _attend_repeated_dim,
               "route_repeated_dim": _route_repeated_dim, "delta_rule_repeated_dim": _delta_rule_repeated_dim,
               "linear_repeated_dim": _linear_over_repeated_dim, "act_repeated_dim": _act_over_repeated_dim,
               "embedding_options": _embedding_with_options}
"""name -> () -> (op, its inputs, its parameter as used): ops whose term has two position axes, a repeated dim, a zero
divisor or a custom backward, run by `tests/test_defn.py` against their kernels."""


def _channel_first_default_reduction():
    """The default reduction (the trailing dim) of a channel-first (batch, c, 4), whose last axis is not c."""
    g = Graph()
    c = g.dim("c")
    x = g.input("x", c, encoding=DENSE)
    x.layout = ("batch", c, 4)
    return g.norm(x, "ln")


REFUSING = {"channel_first_default_reduction": (_channel_first_default_reduction, "does not hold")}
"""name -> (a builder of a norm, the message of its refusal): a norm refused at build that no plant in
`tests/plants/defn.py` covers."""
