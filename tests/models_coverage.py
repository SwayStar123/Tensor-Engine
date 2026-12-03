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


CLAMP_EPS = 1e-6       # a clamped l2 norm's eps: |x|^2 <= eps^2 under a fixed multiplier of base value 1e-8


def floor_bound_graph() -> Graph:
    """Each norm kind, and a clamped l2 norm with and without a gain, fed below its eps at the base build (a fixed
    multiplier of base value 1e-8): its rules read the floor-bound branch (`primitives.base.floor_bound`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1, base_size=32), g.dim("out")
    s = h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono(), "small", base_factor=1e-8)
    norms = [g.norm(h, f"{kind}_norm", kind=kind, gain=gain) for kind, gain in (("rms", True), ("l2", False),
                                                                                 ("layer", True))]
    norms += [g.norm(h, name, kind="l2", gain=gain, clamp=True, eps=CLAMP_EPS)
              for name, gain in (("clamp_norm", True), ("clamp_plain_norm", False))]
    for norm in norms:
        s = g.add(s, norm, f"with_{norm.name}")
    g.loss(g.linear(s, d_out, "W_out"))
    return g
