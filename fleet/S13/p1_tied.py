"""Probe: hyper_residual writes whose branch is identical in every block (computed before the stream)."""
import sys
from common import *

def graph(branch_outside, mixing_outside=False, eps=0.0):
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    emb = g.linear(g.input("tokens", vocab), d, "embed")
    pre = g.norm(emb, "pre", gain=False)
    outside = g.linear(g.act(g.linear(pre, d, "U_up"), "relu", name="uact"), d, "U_down")
    pre_n = g.norm(g.expand(emb, (n, d), "copies0", new=(0,)), "pre_n", gain=False)
    out_logits = g.linear(pre_n, (n, n), "W_res_out")
    X = g.stream(g.expand(emb, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    A = g.act(g.bias(g.linear(xh, (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    C = g.act(g.bias(g.linear(xh, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    logits = out_logits if mixing_outside else g.bias(g.linear(xh, (n, n), "W_res"), "S_res")
    B = g.sinkhorn(logits, n, n, "B", eps=eps)
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    inside = g.linear(g.act(g.linear(h, d, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, outside if branch_outside else inside, "res", scale=None)
    xf = g.norm(X, "xf", gain=False)
    hp = g.act(g.bias(g.linear(xf, (n,), "W_hp"), "S_hp"), "sigmoid", name="hp")
    g.loss(g.linear(g.norm(g.mix(hp, X, n, "collapse"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g

for kw in ({"branch_outside": False}, {"branch_outside": True}, {"branch_outside": False, "mixing_outside": True}):
    print(kw)
    try:
        d = derive_for(graph(**kw), ADAM)
    except Exception as e:
        print("  RAISED", type(e).__name__, str(e)[:400])
        continue
    pp = [p for p in ("W_res", "W_res_out", "W_down", "U_down", "W_post") if p in d.params]
    show(d, pp, ("res", "B"))
    print("  depth_tied:", d.assumptions.depth_tied, stated(d, "mixing independent of the writes"))
    print("  write_means:", d.write_means)
