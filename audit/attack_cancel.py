"""Cancelling forward terms feeding a norm (divisor). Usage: python audit/attack_cancel.py NAME..."""
import sys

from tensor_engine import Graph, Mono
from tensor_engine.exponents import ONE
from tensor_engine.objectives import CROSS_ENTROPY

sys.path.insert(0, "audit")
from attack_lib import fields, ops, run, whatif  # noqa: E402


def base_zero_bias():
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    delta = g.bias(g.linear(g.norm(x, "ln", gain=False), d, "w"), "b", zero_init=True)
    g.loss(g.linear(g.norm(g.add(x, delta, "res"), "ln_res", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def neg_cancel():
    """norm(h + (-1)*h) + small: h = W h0 hidden; the sum is exactly the small term."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    y = g.add(h, g.scale(h, ONE, "negh", base_factor=-1.0), "diff")
    g.loss(g.linear(g.norm(g.add(y, x, "res"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def neg_cancel_pure():
    """norm(h - h): exactly zero."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    y = g.add(h, g.scale(h, ONE, "negh", base_factor=-1.0), "diff")
    g.loss(g.linear(g.norm(y, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def shared_weight_cancel():
    """W a - W a via a shared weight and a -1 scale, plus a smaller hidden term W2 a / sqrt-ish."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    a = g.norm(x, "ln0", gain=False)
    h1 = g.linear(a, d, "W1")
    h2 = g.linear(a, d, "W2", shared="W1")
    y = g.add(h1, g.scale(h2, ONE, "neg", base_factor=-1.0), "diff")
    g.loss(g.linear(g.norm(g.add(y, x, "res"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


GRAPHS = {k: v for k, v in globals().items() if callable(v) and k[0] != "_" and k not in ("run", "ops", "fields", "whatif",
                                                                                          "Graph", "Mono")}


def cancel_small():
    """norm over heads of (H - H) + mean_hd(Q): the engine reads H's scale (1); the sum is the mean's, n^-1/2."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    a = g.norm(x, "ln0", gain=False)
    h = g.linear(a, heads, "W")
    diff = g.add(h, g.scale(h, ONE, "negh", base_factor=-1.0), "diff")
    z = g.feature_reduce(g.linear(a, (heads, hd), "Q"), (hd,), (heads,), "z", "mean", (-1,), False)
    g.loss(g.linear(g.norm(g.add(diff, z, "y"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def small_only():
    """Control: norm over heads of mean_hd(Q) alone."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    a = g.norm(x, "ln0", gain=False)
    z = g.feature_reduce(g.linear(a, (heads, hd), "Q"), (hd,), (heads,), "z", "mean", (-1,), False)
    g.loss(g.linear(g.norm(z, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


GRAPHS.update(cancel_small=cancel_small, small_only=small_only)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        g = GRAPHS[name]()
        ops(g)
        out = run(name, GRAPHS[name])
        if out:
            fields(out[1])
            whatif(name, out[1])
