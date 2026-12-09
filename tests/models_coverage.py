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


def scalar_gain_stack(*, recurrent=True) -> Graph:
    """A scalar gain on a residual branch over a frozen stack: its lr follows the init write's depth sum."""
    graph = Graph()
    width = graph.dim("hidden", width=1)
    features = graph.dim("features")
    depth = Mono.of(depth=1)
    x = graph.linear(graph.input("x", features, encoding="dense"), width, "input")
    stream = graph.stream(x, "stream", depth)
    branch = graph.linear(stream if recurrent else x, width, "branch")
    gain = graph.gain(branch, "gain", ())
    graph.loss(graph.linear(graph.residual(stream, gain, "res", scale=-depth / 2), features, "readout"), CROSS_ENTROPY)
    graph.freeze("input", "branch", "readout")
    return graph


def kept_axis_self_attention() -> Graph:
    """Block causality on contract(h, h) over (heads, d), h a map of dense (heads, feats) keeping the heads axis: a
    contracted coordinate of the map's input (`overlap.contracted` None), the Gram underived."""
    from tensor_engine.graph import DENSE
    g = Graph()
    heads, feats, d = g.dim("heads"), g.dim("feats"), g.dim("d", width=1)
    h = g.linear(g.input("x", (heads, feats), encoding=DENSE), d, "W_in", over=(feats,))
    m = g.keymask(g.contract(h, h, over=(heads, d), name="scores"), "mask", "blocks", block=g.dim("block"))
    g.loss(g.linear(g.attend(g.sink_softmax(m, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def self_masked_attention(mode: str = "blocks", ids: bool = True, grown: bool = True) -> Graph:
    """Scores contract(h, h) of one fresh map's output h masked by ``mode`` ("window" keeps each query's own position,
    "blocks" hides it, "topk" selects by a separate selector), a sink softmax and values h; the input: token ids or
    dense features, of a size growing with width (``grown``) or fixed."""
    from tensor_engine.graph import DENSE
    g = Graph()
    d = g.dim("d", width=1)
    size = {"width": 1} if grown else {}
    x = g.input("tokens", g.dim("vocab", **size)) if ids else g.input("x", g.dim("feats", **size), encoding=DENSE)
    h = g.linear(x, d, "W_in")
    scores = g.contract(h, h, over=d, name="scores")
    if mode == "blocks":
        masked = g.keymask(scores, "mask", "blocks", block=g.dim("block"))
    elif mode == "window":
        masked = g.keymask(scores, "mask", "window", count=4)
    else:
        selector = g.contract(g.linear(x, d, "W_qs"), g.linear(x, d, "W_ks"), over=d, name="selector")
        masked = g.keymask(scores, "mask", "topk", selector=selector, count=2)
    g.loss(g.linear(g.attend(g.sink_softmax(masked, "probs"), h, "att"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g
