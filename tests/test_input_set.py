"""`input_set`: the distinct values a tensor takes per step at one position, from lookup inputs through position-wise
ops."""
import pytest

from tensor_engine import Mono
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.input_set import distinct_inputs, use_bound
from tensor_engine.param_geometry import is_lookup_input
from tensor_engine.primitives import of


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
            g.loss(g.depth_push(stack, write, "push"))
            return g, vocab, ("stack", "push")
        hyper = g.stream(g.expand(x, (n, d), "copies"), "hyper", depth=Mono.of(depth=1))
        xh = g.norm(hyper, "xh", gain=False)
        mixing = g.sinkhorn(g.bias(g.linear(xh, (n, n), "W_mix"), "S_mix"), n, n, "mixing")
        gate = g.act(g.bias(g.linear(xh, (n,), "W_write"), "S_write"), "sigmoid", "gate")
        branch = g.linear(g.norm(g.mix(gate, hyper, n, "read_in"), "ln_in"), d, "W_branch")
        if attention:
            heads, head_dim = g.dim("heads", base_size=2), g.dim("head_dim", width=1)
            branch = g.add(branch, _attention(g, g.norm(branch, "ln_attn"), heads, head_dim, d), "branch+attn")
        g.loss(g.hyper_residual(hyper, mixing, gate, branch, "res", scale=Mono.of(depth=-1)))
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

    traced = trace(Net, lambda m: (torch.randint(0, vocab, (2, 5)),), widths=(8, 16), layouts={"idx": "BT"})
    g = traced.graph
    lookups = [t for t in g.tensors.values() if is_lookup_input(t)]
    assert len(lookups) == 1
    expected = _set(*lookups[0].dims)
    assert expected[1] == vocab                          # the trace records the embedding's table size as the base
    fc = next(op for op in g.ops if of(op).applies_matrix and not is_lookup_input(op.inputs[0]))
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
