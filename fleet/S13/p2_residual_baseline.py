"""Baseline: a plain residual whose branch is computed before the stream (identical write) vs inside."""
from common import *

def graph(outside):
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    emb = g.linear(g.input("tokens", vocab), d, "embed")
    pre = g.norm(emb, "pre", gain=False)
    out_branch = g.linear(g.act(g.linear(pre, d, "U_up"), "relu", name="uact"), d, "U_down")
    X = g.stream(emb, "stream", depth=Mono.of(depth=1))
    h = g.norm(X, "ln")
    in_branch = g.linear(g.act(g.linear(h, d, "W_up"), "relu", name="act"), d, "W_down")
    X = g.residual(X, out_branch if outside else in_branch, "res", scale=None)
    g.loss(g.linear(g.norm(X, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g

for outside in (False, True):
    d = derive_for(graph(outside), ADAM)
    print("outside" if outside else "inside")
    show(d, ("U_down",) if outside else ("W_down",), ("res",))
    print("  depth_tied:", d.assumptions.depth_tied)
