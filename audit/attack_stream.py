"""Repeated blocks whose stream at later layers is below its start's scale. Usage: attack_stream.py NAME..."""
import sys

from tensor_engine import Graph, Mono
from tensor_engine.objectives import CROSS_ENTROPY

sys.path.insert(0, "audit")
from attack_lib import fields, ops, run, whatif  # noqa: E402


def shrink_map():
    """s_{l+1} = mean_hd(Q norm(s_l)): layer 0's norm divides by the embedding (1), later ones by n^-1/2."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, heads, hd = g.dim("vocab"), g.dim("heads", width=1), g.dim("head_dim", width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), heads, "wte"), "stream", depth=Mono.of(depth=1))
    z = g.feature_reduce(g.linear(g.norm(s, "ln", gain=False), (heads, hd), "Q"), (hd,), (heads,), "z", "mean",
                         (-1,), False)
    s = g.stream_map(s, z, "next")
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def keep_map():
    """Control: s_{l+1} = W norm(s_l) (same scale every layer)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, heads = g.dim("vocab"), g.dim("heads", width=1)
    s = g.stream(g.linear(g.input("tokens", vocab), heads, "wte"), "stream", depth=Mono.of(depth=1))
    s = g.stream_map(s, g.linear(g.norm(s, "ln", gain=False), heads, "W"), "next")
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def small_start(scale=None):
    """A residual stream starting at n^-1/2 (a mean over a grown axis) whose branches are Theta(1)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, heads, hd = g.dim("vocab"), g.dim("heads", width=1), g.dim("head_dim", width=1)
    z = g.feature_reduce(g.linear(g.input("tokens", vocab), (heads, hd), "wte"), (hd,), (heads,), "z", "mean",
                         (-1,), False)
    s = g.stream(z, "stream", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(g.norm(s, "ln", gain=False), heads, "W"), "res", scale=scale)
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def small_start_one():
    return small_start(Mono())


GRAPHS = {"shrink_map": shrink_map, "keep_map": keep_map, "small_start": small_start,
          "small_start_one": small_start_one}
if __name__ == "__main__":
    for name in sys.argv[1:] or GRAPHS:
        try:
            g = GRAPHS[name]()
        except Exception as e:
            print(f"[{name}] BUILD FAILED {type(e).__name__}: {e}")
            continue
        ops(g)
        out = run(name, GRAPHS[name])
        if out:
            print(f"[{name}] forward: { {k: str(v) for k, v in out[0].forward.items()} }")
            fields(out[1])
            whatif(name, out[1])
