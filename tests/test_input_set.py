"""`input_set`: the distinct values a tensor takes per step at one position, from lookup inputs through position-wise
ops, tables read by position, positions concats and constants."""
import pytest
import torch

from tensor_engine import Mono
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.index_maps import POSITION_WISE, extents, position_map
from tensor_engine.input_set import distinct_inputs, use_bound
from tensor_engine.param_geometry import is_lookup_input, param_geometry
from tensor_engine.parameterization import Rule, Status
from tensor_engine.primitives import of
from tensor_engine.roles import parameter_roles
from tensor_engine.torch_model import GraphModel, Shape


def _set(*dims):
    """The bound of lookup inputs over ``dims``: the product of their sizes."""
    size, base = ONE, 1
    for dim in dims:
        size, base = size + dim.size, base * dim.base_size
    return size, base


def _embedded(g, vocab, d):
    return g.linear(g.input("tokens", vocab), d, "embed")


def test_lookup_chain_is_bounded_by_the_vocab():
    g = Graph()
    vocab, d, ff = g.dim("vocab", base_size=16, vocab=1), g.dim("d", base_size=32, width=1), g.dim("ff", width=1)
    h = g.act(g.linear(g.norm(_embedded(g, vocab, d), "ln"), ff, "W_up"), "gelu", "act")
    y = g.bias(g.linear(h, d, "W_down"), "b_down")
    bounds = distinct_inputs(g)
    for t in ("tokens", "embed", "ln", "W_up", "act", "W_down", "b_down"):
        assert bounds[t] == _set(vocab), t
    assert bounds[y.name] == _set(vocab)
    assert use_bound(g.tensors["W_up"].producer, bounds) == _set(vocab)


def test_token_and_position_sum_is_bounded_by_their_product():
    g = Graph()
    vocab, ctx, d = g.dim("vocab", base_size=16), g.dim("ctx", base_size=8, seq=1), g.dim("d", width=1)
    positions = g.input("positions", ctx, encoding="position_index")
    x = g.add(_embedded(g, vocab, d), g.linear(positions, d, "pos_embed"), "embed+pos")
    out = g.linear(g.norm(x, "ln"), d, "W")
    skip = g.add(x, g.linear(x, d, "W_skip"), "skip")        # reaches each input twice: counts it once
    bounds = distinct_inputs(g)
    assert bounds[x.name] == bounds["ln"] == bounds[out.name] == bounds[skip.name] == _set(vocab, ctx)


def test_unknown_base_size_keeps_the_growth():
    g = Graph()
    vocab, d = g.dim("vocab", vocab=1), g.dim("d", width=1)
    embed = _embedded(g, vocab, d)
    assert distinct_inputs(g)[embed.name] == (vocab.size, None)


def _attention(g, a, heads, head_dim, d):
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    probs = g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs")
    return g.linear(g.reshape(g.attend(probs, v, "attn"), (d,), "merge"), d, "W_o")


def test_attention_and_position_reductions_unbound():
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", width=1)
    heads, head_dim = g.dim("heads", base_size=2), g.dim("head_dim", width=1)
    o = _attention(g, g.norm(_embedded(g, vocab, d), "ln"), heads, head_dim, d)
    bounds = distinct_inputs(g)
    assert bounds["W_q"] == _set(vocab)
    for t in ("scores", "probs", "attn", "merge", o.name):
        assert bounds[t] is None, t
    assert use_bound(o.producer, bounds) is None
    g = Graph()                     # a fixed position count: a reduction with trained parameters upstream
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", width=1)
    pooled = g.position_reduce(g.norm(_embedded(g, vocab, d), "ln"), "pooled", operation="mean")
    out = g.linear(pooled, d, "W")
    bounds = distinct_inputs(g)
    assert bounds["ln"] == _set(vocab) and bounds[pooled.name] is None and bounds[out.name] is None


def test_dense_input_and_dropout_unbound():
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    dropped = g.dropout(g.norm(_embedded(g, vocab, d), "ln"), 0.1, "drop")
    mapped = g.linear(x, d, "W_x")
    bounds = distinct_inputs(g)
    assert bounds[x.name] is None and bounds[mapped.name] is None
    assert bounds["ln"] == _set(vocab) and bounds[dropped.name] is None


def test_a_stream_carries_every_blocks_writes():
    """The stream at a typical layer holds earlier blocks' writes: an attention write after the MLP in the graph's op
    order still unbounds the MLP's input; an MLP-only stream stays bounded."""
    def block(attention: bool):
        g = Graph(seq=Mono.of(seq=1))
        vocab, d, ff = g.dim("vocab", base_size=16), g.dim("d", width=1), g.dim("ff", width=1)
        h = g.stream(_embedded(g, vocab, d), "stream", depth=Mono.of(depth=1))
        up = g.act(g.linear(g.norm(h, "ln_mlp"), ff, "W_up"), "gelu", "act")
        h = g.residual(h, g.linear(up, d, "W_down"), "res_mlp")
        if attention:
            heads, head_dim = g.dim("heads", base_size=2), g.dim("head_dim", width=1)
            h = g.residual(h, _attention(g, g.norm(h, "ln_attn"), heads, head_dim, d), "res_attn")
        g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
        return g, vocab

    g, vocab = block(attention=False)
    bounds = distinct_inputs(g)
    assert bounds["stream"] == bounds["ln_mlp"] == bounds["ln_f"] == _set(vocab)
    g, _ = block(attention=True)
    bounds = distinct_inputs(g)
    assert bounds["embed"] == _set(vocab)
    for t in ("stream", "ln_mlp", "act", "res_mlp", "ln_f"):
        assert bounds[t] is None, t


@pytest.mark.parametrize("depth_stack", [False, True])
def test_depth_and_hyper_residual_streams_carry_their_writes(depth_stack):
    """A hyper-residual stream and a depth stack read the lookup bound through their blocks' writes; an attention write
    unbounds them."""
    def build(attention: bool):
        g = Graph(seq=Mono.of(seq=1))
        vocab, d, n = g.dim("vocab", base_size=16), g.dim("d", width=1), g.dim("n", base_size=2)
        x = _embedded(g, vocab, d)
        if depth_stack:
            stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1))
            write = g.linear(x, d, "W_partial")
            if attention:
                heads, head_dim = g.dim("heads", base_size=2), g.dim("head_dim", width=1)
                write = g.add(write, _attention(g, g.norm(g.depth_read(stack, "read"), "ln_read"), heads, head_dim, d),
                              "write+attn")
            g.loss(g.depth_push(stack, write, "push"), CROSS_ENTROPY)
            return g, vocab, ("stack", "push")
        hyper = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "hyper", depth=Mono.of(depth=1))
        xh = g.norm(hyper, "xh", gain=False)
        mixing = g.sinkhorn(g.bias(g.linear(xh, (n, n), "W_mix"), "S_mix"), n, n, "mixing")
        gate = g.act(g.bias(g.linear(xh, (n,), "W_write"), "S_write"), "sigmoid", "gate")
        branch = g.linear(g.norm(g.mix(gate, hyper, n, "read_in"), "ln_in"), d, "W_branch")
        if attention:
            heads, head_dim = g.dim("heads", base_size=2), g.dim("head_dim", width=1)
            branch = g.add(branch, _attention(g, g.norm(branch, "ln_attn"), heads, head_dim, d), "branch+attn")
        g.loss(g.hyper_residual(hyper, mixing, gate, branch, "res", scale=Mono.of(depth=-1)), CROSS_ENTROPY)
        return g, vocab, ("hyper", "xh", "mixing", "gate", "res")

    g, vocab, tensors = build(attention=False)
    bounds = distinct_inputs(g)
    for t in tensors:
        assert bounds[t] == _set(vocab), t
    g, _, tensors = build(attention=True)
    bounds = distinct_inputs(g)
    for t in tensors:
        assert bounds[t] is None, t


def test_matrix_use_bound_counts_its_extra_input_dims():
    """A per-head map's x_u is one head's slice: heads x the input's count; a grouped batched member's is its own
    slice; a convolution's patch spans positions."""
    g = Graph()
    vocab, heads, head_dim = g.dim("vocab", base_size=16), g.dim("heads", base_size=4), g.dim("hd", width=1)
    x = g.reshape(_embedded(g, vocab, g.dim("d", width=1)), (heads, head_dim), "split")
    bounds = distinct_inputs(g)
    per_head = g.linear(x, head_dim, "W_head", over=(head_dim,)).producer
    grouped = g.grouped(x, heads, head_dim, "W_group").producer
    conv = g.conv(g.input("tokens2", vocab), head_dim, g.dim("kernel", base_size=3), "W_conv").producer
    assert use_bound(per_head, bounds) == _set(vocab, heads)
    assert use_bound(grouped, bounds) == _set(vocab)
    assert distinct_inputs(g)["tokens2"] == _set(vocab) and use_bound(conv, distinct_inputs(g)) is None
    with pytest.raises(ValueError, match="not a matrix use"):
        use_bound(g.norm(x, "n").producer, bounds)


def test_traced_embedding_chain_is_bounded_by_its_vocab():
    import torch
    from torch import nn

    from tensor_engine import trace

    vocab = 12

    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed, self.ln, self.fc = nn.Embedding(vocab, width), nn.LayerNorm(width), nn.Linear(width, width)

        def forward(self, idx):
            return self.fc(self.ln(self.embed(idx)))

    traced = trace(Net, lambda m: (torch.randint(0, vocab, (2, 5)),), widths=(8, 16), layouts={"idx": "BT"},
                   objective=CROSS_ENTROPY)
    g = traced.graph
    lookups = [t for t in g.tensors.values() if is_lookup_input(t)]
    assert len(lookups) == 1
    expected = _set(*lookups[0].dims)
    assert expected[1] == vocab                          # the trace records the embedding's table size as the base
    fc = next(op for op in g.ops if of(op).applies_matrix(op) and not is_lookup_input(op.inputs[0]))
    bounds = distinct_inputs(g)
    assert use_bound(fc, bounds) == bounds[fc.inputs[0].name] == expected


def test_a_cycle_leaves_its_tensors_unread_and_a_matrix_use_of_them_refused():
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=32, width=1)
    value = _embedded(g, vocab, d)
    product = g.mul(value, value, "product")
    activated = g.act(product, "relu", "activated")
    product.producer.inputs = (value, activated)        # product reads activated, produced after it
    readout = g.linear(activated, d, "W_out")
    bounds = distinct_inputs(g)
    assert bounds["embed"] == _set(vocab)
    assert not {"product", "activated", "W_out"} & set(bounds)
    with pytest.raises(ValueError, match="W_out: its input activated is read before it is produced"):
        use_bound(readout.producer, bounds)


def _distinct_rows(g, tokens, inputs=None):
    """Per tensor, the distinct values it takes over the executed (batch, position) slots of one step."""
    rules = {name: Rule(name, "check", Mono(), Mono(), Mono(), Mono(), role=role, stock=None,
                        status=Status.STEPPED)
             for name, role in parameter_roles(g).items()}
    base = {d.name: d.base_size for d in g.dims.values()}
    torch.manual_seed(0)
    model = GraphModel(g, None, rules, Shape(base, {"width": 1.0, "depth": 1.0}, {})).double()
    _, recorded = model(tokens, inputs=inputs, record=True)
    return {name: len(torch.unique(values[0].flatten(0, 1).flatten(1).round(decimals=9), dim=0))
            for name, values in recorded.items()}


def _table_rows(table):
    return len({tuple(row) for row in table[0]})


def test_tables_read_by_position_multiply_by_their_rows():
    """A recorded table read by position adds a factor of its distinct rows (over features: a row counted once); two
    tables multiply. Executed with every token at every position, the tensors take exactly the bound's values."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=3), g.dim("d", base_size=4, width=1)
    positions = 6
    tables = {"scaled": [[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0]] * (positions // 2)],
              "shifted": [[[0.0], [0.0], [1.0], [1.0], [2.0], [2.0]]]}
    x = g.offset(g.scale(_embedded(g, vocab, d), Mono(), "scaled"), "shifted", table="positions")
    for name, table in tables.items():
        g.tensors[name].producer.attrs["table_value"] = table
    out = g.linear(g.norm(x, "ln"), d, "W")
    g.loss(out, CROSS_ENTROPY)
    rows = {name: _table_rows(table) for name, table in tables.items()}
    bounds = distinct_inputs(g)
    assert bounds["scaled"] == (vocab.size, 3 * rows["scaled"])
    assert bounds["ln"] == use_bound(out.producer, bounds) == (vocab.size, 3 * rows["scaled"] * rows["shifted"])
    executed = _distinct_rows(g, torch.arange(3).repeat_interleave(positions).reshape(3, positions))
    assert all(executed[t] == bounds[t][1] for t in ("embed", "scaled", "shifted", "ln", "W"))


def test_traced_position_tables_count_their_buffers_rows():
    """A traced model multiplying and offsetting by fixed per-position buffers: their rows multiply the vocab."""
    from torch import nn

    from tensor_engine import trace

    vocab, positions = 12, 5
    mask, shift = torch.tensor([1.0, 2.0, 1.0, 2.0, 3.0]), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])

    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed, self.fc = nn.Embedding(vocab, width), nn.Linear(width, width)
            self.register_buffer("mask", mask.reshape(positions, 1))
            self.register_buffer("shift", shift.reshape(positions, 1))

        def forward(self, idx):
            return self.fc(self.embed(idx) * self.mask + self.shift)

    g = trace(Net, lambda m: (torch.randint(0, vocab, (2, positions)),), widths=(8, 16), layouts={"idx": "BT"},
              objective=CROSS_ENTROPY).graph
    fc = next(op for op in g.ops if of(op).applies_matrix(op) and not is_lookup_input(op.inputs[0]))
    (lookup,) = (t for t in g.tensors.values() if is_lookup_input(t))
    assert use_bound(fc, distinct_inputs(g)) == (lookup.size, vocab * len(set(mask.tolist())) * len(set(shift.tolist())))


def test_a_positions_concat_sums_its_parts():
    """Its values at a position are one part's at some position: the sum of the parts' counts, a repeated part
    counted once; executed with every token present, exactly that many."""
    g = Graph()
    v1, v2, d = g.dim("v1", base_size=3), g.dim("v2", base_size=5), g.dim("d", base_size=4, width=1)
    e1 = _embedded(g, v1, d)
    e1b = g.act(e1, "tanh", "other")
    e2 = g.linear(g.input("tokens2", v2), d, "embed2")
    joined = g.concat([e1, e2], (d,), "joined", along="positions")
    out = g.linear(g.norm(joined, "ln"), d, "W")
    g.loss(out, CROSS_ENTROPY)
    g.loss(g.concat([e1, e1], (d,), "repeated", along="positions"), CROSS_ENTROPY)
    g.loss(g.concat([e1, e1b], (d,), "two_maps", along="positions"), CROSS_ENTROPY)
    bounds = distinct_inputs(g)
    assert bounds["joined"] == bounds["ln"] == use_bound(out.producer, bounds) == (ONE, 3 + 5)
    assert bounds["repeated"] == (ONE, 3) and bounds["two_maps"] == (ONE, 3 + 3)
    ids = torch.arange(5).reshape(1, 5)
    executed = _distinct_rows(g, ids % 3, {"tokens2": torch.nn.functional.one_hot(ids, 5).double()})
    assert all(executed[t] == bounds[t][1] for t in ("joined", "ln", "W", "repeated", "two_maps"))


def test_a_positions_concat_of_growing_parts_takes_the_largest_exponent_per_axis():
    g = Graph()
    d = g.dim("d", width=1)
    v1, v2 = g.dim("v1", base_size=4, width=1), g.dim("v2", base_size=8, depth=1)
    parts = [g.linear(g.input(f"t{i}", v), d, f"e{i}") for i, v in enumerate((v1, v2))]
    joined = g.concat(parts, (d,), "joined", along="positions")
    unbounded = g.concat([parts[0], g.input("x", d, encoding="dense")], (d,), "unbounded", along="positions")
    bounds = distinct_inputs(g)
    assert bounds[joined.name] == (Mono.from_dict({"width": 1, "depth": 1}), 4 + 8)
    assert bounds[unbounded.name] is None


def test_a_constant_takes_one_value():
    """A zero output takes one value whatever its input, a dense one included; it adds nothing to a sum."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=3), g.dim("d", base_size=4, width=1)
    zeroed = g.zero(g.input("x", d, encoding="dense"), "zeroed")
    summed = g.add(zeroed, _embedded(g, vocab, d), "summed")
    out = g.linear(zeroed, d, "W")
    g.loss(out, CROSS_ENTROPY)
    g.loss(summed, CROSS_ENTROPY)
    bounds = distinct_inputs(g)
    assert bounds["x"] is None and bounds["zeroed"] == use_bound(out.producer, bounds) == (ONE, 1)
    assert bounds["summed"] == (ONE, 3)
    executed = _distinct_rows(g, torch.arange(3).reshape(1, 3), {"x": torch.randn(1, 3, 4, dtype=torch.float64)})
    assert executed["zeroed"] == 1 and executed["summed"] == 3


def test_tied_embedding_and_head_sum_their_uses_bounds():
    """A tied embedding and head: the lookup use reads the vocab's ids, the head the hidden state they map to."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16, width=1), g.dim("d", base_size=32, width=1)
    head = g.linear(g.norm(_embedded(g, vocab, d), "ln"), vocab, "head", shared="embed")
    g.loss(head, CROSS_ENTROPY)
    bounds = distinct_inputs(g)
    uses = [use_bound(op, bounds) for op in g.ops if op.param is not None and op.param.name == "embed"]
    assert uses == [(vocab.size, 16)] * 2
    assert param_geometry(g)["embed"].input_set == (vocab.size, 2 * 16)


@pytest.mark.parametrize("sliced", [True, False])
def test_traced_position_buffers_count_their_rows(sliced):
    """``x + pe[:, :T]`` (a sinusoidal buffer growing with the width, loaded per scale) and ``x * gate[:, :T]`` (a
    fixed recorded one), selected at the runtime length (or whole, at a fixed length): each one's rows over the slots,
    the buffer's position extent (recorded by the frontend) and the gate's distinct rows. Executed over every token at every position, the sum
    takes every one of its rows' values, the product at most its bound."""
    import math

    from torch import nn

    from tensor_engine import trace
    from tensor_engine.frontend import _build_check_graph

    vocab, length = 5, 8

    def sinusoid(width):
        angle = torch.arange(length)[:, None] * torch.exp(torch.arange(0, width, 2) * (-math.log(100.0) / width))
        return torch.stack((angle.sin(), angle.cos()), -1).reshape(1, length, width)

    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed, self.fc = nn.Embedding(vocab, width), nn.Linear(width, width)
            self.register_buffer("pe", sinusoid(width))
            self.register_buffer("gate", torch.tensor([1.0, 2.0] * (length // 2)).reshape(1, length, 1))

        def forward(self, idx):
            steps = idx.shape[1]
            pe, gate = (self.pe[:, :steps], self.gate[:, :steps]) if sliced else (self.pe, self.gate)
            return self.fc((self.embed(idx) + pe) * gate)

    example = (2, 5 if sliced else length)
    traced = trace(Net, lambda m: (torch.randint(0, vocab, example),), widths=(8, 16), layouts={"idx": "BT"},
                   objective=CROSS_ENTROPY)
    g, model = traced.graph, Net(8).double()
    shifted, gated = (op for op in g.ops if op.kind in ("offset", "scale"))
    rows = {"pe": model.pe.shape[1], "gate": len(torch.unique(model.gate.flatten()))}
    assert position_map(shifted).rows == rows["pe"] and position_map(gated).rows == rows["gate"]
    fc = next(op for op in g.ops if of(op).applies_matrix(op) and not is_lookup_input(op.inputs[0]))
    (lookup,) = (t for t in g.tensors.values() if is_lookup_input(t))
    bounds = distinct_inputs(g)
    assert bounds[shifted.output.name] == (lookup.size, vocab * rows["pe"])
    assert use_bound(fc, bounds) == (lookup.size, vocab * rows["pe"] * rows["gate"])
    engine, _ = _build_check_graph(traced, model)
    ids = torch.arange(vocab)[:, None].expand(vocab, length)
    _, recorded = engine(None, inputs={lookup.name: torch.nn.functional.one_hot(ids, vocab).double()}, record=True)
    executed = {name: len(torch.unique(values[0].flatten(0, 1).round(decimals=9), dim=0))
                for name, values in recorded.items()}
    assert executed[shifted.output.name] == bounds[shifted.output.name][1]
    assert executed[gated.output.name] <= bounds[gated.output.name][1]


def test_reshapes_selecting_or_moving_positions_gather_one_slot():
    """A batch / position axis order, a position selection and a feature unbind: each output slot holds entries of one
    input slot, so it takes at most the input's values; executed, exactly those of the slots it keeps."""
    g = Graph()
    vocab, heads, head_dim = g.dim("vocab", base_size=3), g.dim("heads", base_size=2), g.dim("hd", base_size=4)
    x = g.reshape(_embedded(g, vocab, g.dim("d", base_size=8)), (heads, head_dim), "split")
    moved = g.reshape(x, (heads, head_dim), "moved", order=(1, 0, 2, 3))
    selected = g.slice(x, (heads, head_dim), "selected", position_index=(1, slice(0, 1)))
    unbound = g.slice(x, (head_dim,), "unbound")
    unbound.producer.attrs["physical_index"] = (2, 0)
    for t in (moved, selected, unbound):
        if t is unbound:
            assert position_map(t.producer) == POSITION_WISE  # only a feature axis is removed
        else:
            assert position_map(t.producer).gathers and position_map(t.producer).rows is None
        g.loss(g.linear(g.norm(t, f"ln_{t.name}"), head_dim, f"W_{t.name}", over=(head_dim,)))
    bounds = distinct_inputs(g)
    for t in (moved, selected, unbound):
        assert bounds[t.name] == bounds[f"ln_{t.name}"] == (ONE, 3), t.name
    executed = _distinct_rows(g, torch.arange(3)[:, None].expand(3, 4))
    assert all(executed[t.name] == 3 for t in (moved, selected, unbound))


def test_splitting_positions_and_joining_features_do_not_gather_one_input_row():
    """A row after a split contains a tuple of tokens. A feature join can pair independent tokens."""
    g = Graph()
    d = g.dim("d", base_size=3)
    x = _embedded(g, g.dim("vocab", base_size=3), d)
    rows = g.reshape(x, (d,), "rows")
    rows.producer.attrs.update(physical_shape=("batch", 2, 3, d), source_batch_axis=0)
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    joined = g.concat([x, first], (g.dim("joint", base_size=6),), "joined")
    g.loss(rows, CROSS_ENTROPY)
    g.loss(joined, CROSS_ENTROPY)
    tokens = torch.tensor([[0, 0, 1, 0, 1, 2], [1, 1, 2, 1, 2, 0], [2, 2, 0, 2, 0, 1]])
    actual = _distinct_rows(g, tokens)
    bounds = distinct_inputs(g)
    for t in (rows, joined):
        assert actual[t.name] > (1 if t is rows else 2) * actual[x.name]
        assert bounds[t.name] is None


def test_a_batch_join_does_not_keep_the_input_position_tuple():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    joined = g.concat([x, x], (d,), "batches", along="positions", physical_axis=0)
    op = joined.producer
    data = torch.ones(2, 2, 3)
    assert of(op).run(op, [data, data], None, None).shape[:2] == (4, 2)
    positions = position_map(op)
    assert not positions.keeps and positions.of is None and positions.rows is None
    assert not extents(g)[joined].sequence


def test_a_position_join_cannot_broadcast_away_an_unplaced_part():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", 2, d)
    part = g.slice(x, (d,), "gather", position_index=(1, [0, 1, 1]))
    joined = g.concat([x, part], (d,), "joined", along="positions")
    spans = extents(g)
    assert spans[x].axis == 2 and spans[part].axis is None
    assert spans[joined].axis is None
