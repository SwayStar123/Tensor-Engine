"""(c) along depth: the differential of differential.py with the norm's moment moving along the depth axis."""
import sys
from fractions import Fraction
from tensor_engine import ADAM, LION, SGD
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from differential import compare


def stem_norm(order, bf):
    """tokens -> E -> scale(depth^order) -> ln0 -> stream of L pre-norm blocks -> ln_f -> U"""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", width=1, base_size=32)
    e = g.scale(g.linear(g.input("tokens", vocab), n, "E"), Mono.of(depth=Fraction(order)), "scaled", base_factor=bf)
    s = g.stream(g.norm(e, "ln0", eps=1e-6), "s", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(g.norm(s, "ln", eps=1e-6), n, "W"), "res")
    g.loss(g.linear(g.norm(s, "ln_f", eps=1e-6), vocab, "U"))
    return g


def branch_norm(order, bf):
    """the block's write normalised after a depth-scaled fixed multiplier: s + ln_b(scale(W ln(s)))"""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=64), g.dim("d", width=1, base_size=32)
    s = g.stream(g.linear(g.input("tokens", vocab), n, "E"), "s", depth=Mono.of(depth=1))
    w = g.scale(g.linear(g.norm(s, "ln", eps=1e-6), n, "W"), Mono.of(depth=Fraction(order)), "scaled",
                base_factor=bf)
    s = g.residual(s, g.norm(w, "ln_b", eps=1e-6), "res")
    g.loss(g.linear(g.norm(s, "ln_f", eps=1e-6), vocab, "U"))
    return g


if __name__ == "__main__":
    total = 0
    for name, build in (("stem_norm", stem_norm), ("branch_norm", branch_norm)):
        for opt in (ADAM, LION, SGD):
            for order in (-1, 1):
                total += compare(name, build, order, opt)
    print("TOTAL UNFLAGGED", total)
