"""Print the engine's derived rules for the O22 fixture (zero-init W_down) and its control (non-zero W_down)."""
import sys

from tensor_engine import Graph, derive_for, parameterize
from tensor_engine.calculus import ADAM
from tensor_engine.objectives import CROSS_ENTROPY


def fixture(zero: bool) -> Graph:
    g = Graph()
    n = g.dim("n", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), n, "W_in"), "h", gain=False, kind="l2")
    y = g.add(h, g.linear(g.act(g.linear(h, n, "W_up"), "relu", name="a"), n, "W_down", zero_init=zero), "y")
    g.loss(g.linear(y, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


if __name__ == "__main__":
    for zero in (True, False):
        d = derive_for(fixture(zero), ADAM)
        print(f"## zero_init={zero}")
        for name in ("h", "a", "y", "W_up", "W_down", "W_out"):
            print("forward", name, d.forward.get(name), "| delta", getattr(d, "delta", {}).get(name))
        for name, rule in parameterize(d, ADAM).items():
            print(name, "init", rule.init_std, "mult", rule.multiplier, "lr", rule.lr, "eps", rule.eps)
