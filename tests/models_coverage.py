"""Small graphs that reach rule branches the other reference architectures never do, so the rule model's coverage gate
(`tests/test_rulecheck.py`, which counts the branches the differential test's queries run) has a query for each:
operands that are coherent at init through weight sharing, a mask injecting into a noise channel that is not its own,
an op whose input never changes."""
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import Graph, Mono
from tensor_engine.exponents import ONE


def shared_qk_attention() -> Graph:
    """Attention whose keys come from the query projection (W_k shares W_q): q and k are different tensors with the
    same values, so their score is a coherent sum at init (claims.CONTRACT_SELF_DIAGONAL), by weight reuse rather than
    by being one tensor."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q = g.linear(a, (heads, head_dim), "W_q")
    k = g.linear(a, (heads, head_dim), "W_k", shared="W_q")
    v = g.linear(a, (heads, head_dim), "W_v")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def fixed_heads_attention(memory_values: bool = False, tempered: bool = False) -> Graph:
    """Unmasked attention over a fixed number of heads: its contraction and its attend sum whole pairs (`whole_pairs`
    true). ``memory_values``: the values are a memory input's, whose position axis has no recorded extent, so the
    attend's key axes are not derived at one scale (`axes_match` false). ``tempered``: a fixed scale reads the scores
    before the softmax, so neither sums whole pairs (`base.consume`)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    values = a
    if memory_values:
        values = g.input("memory", d, encoding="dense")
        values.layout = ("batch", ("input", "memory", 1), d)
    q, k, v = (g.linear(x, (heads, head_dim), f"W_{name}") for name, x in (("q", a), ("k", a), ("v", values)))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None)
    if tempered:
        scores = g.scale(scores, Mono(), "tempered")
    o = g.reshape(g.attend(g.softmax(scores, "probs", mask="none"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def dropout_both_kinds(p: float = 0.1) -> Graph:
    """A bias-free relu MLP with a per-coordinate mask after the first hidden layer and a per-example mask after the
    second: each noise channel is also called on the other mask's op, whose own channel it is not."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in, encoding="dense")
    h = g.dropout(g.act(g.linear(h, n, "W_in"), "relu", name="h0"), p, name="drop_coord", ratio=ONE, per="coordinate")
    h = g.dropout(g.act(g.linear(h, n, "W_h1"), "relu", name="h1"), p, name="drop_example", ratio=ONE, per="example")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def rope_on_fixed_input() -> Graph:
    """A rotation applied to the (fixed) input before the first weight: it never changes, so the rope op has no change
    to pass on in any channel."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    g.loss(g.linear(g.rope(x, "rot", over=d_in), d_out, "W"))
    return g
