"""Small numerical graph shared by the elementary primitives' conformance cases."""
from __future__ import annotations

from ..exponents import Mono
from ..graph import Graph


def elementary_graph() -> Graph:
    """A compact transformer-shaped graph plus elementwise and concatenation side paths."""
    g = Graph()
    inp, d = g.dim("in"), g.dim("d", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    x = g.linear(g.input("x", inp, encoding="dense"), d, "W_in")
    h = g.stream(x, "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "norm")
    q = g.rope(g.reshape(g.linear(a, d, "W_q"), (heads, head_dim), "split_q"), "q_rope", head_dim)
    k = g.rope(g.reshape(g.linear(a, d, "W_k"), (heads, head_dim), "split_k"), "k_rope", head_dim)
    v0 = g.reshape(g.linear(a, head_dim, "W_v"), (head_dim,), "v_base")
    v = g.expand(v0, (heads, head_dim), "v_expand")
    scores = g.contract(q, k, head_dim, "scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    o = g.reshape(o, (d,), "merge")
    branch = g.dropout(g.act(g.bias(g.linear(o, d, "W_o"), "bias"), "gelu", "act"), name="drop")
    branch = g.scale(g.offset(g.gain(branch, "gain", (d,)), "offset", value=1.0), name="scaled")
    product = g.mul(branch, g.act(g.linear(a, d, "W_gate"), "sigmoid", "gate"), "product")
    combined = g.add(branch, product, "sum")
    interpolated = g.lerp(combined, product, "interpolated", "mix_weight")
    h = g.residual(h, interpolated, "residual", scale=Mono.of(depth=-1))
    left = g.linear(h, d, "W_left")
    right = g.linear(h, d, "W_right")
    joined = g.concat([left, right], (g.dim("joined", width=1),), "joined")
    g.loss(g.linear(g.norm(joined, "out_norm", gain=False), g.dim("out"), "W_out"))
    return g


def elementary_case():
    from ..validate import ConformanceCase
    return ConformanceCase(elementary_graph, kwargs=(("ratios", (1, 2, 4)),
        ("base", {"in": 16, "d": 32, "heads": 2, "head_dim": 16, "joined": 64, "out": 16}),
        ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 4), ("seeds", 2),
        ("gradient_scale", "init")), tol=0.35,
        expected=((("param", "mix_weight"),
            "the interpolation endpoints share a branch, so their difference cancels its leading component"),))
