"""Probe: scan over positions; cumsum then per-position readout, tied weights across positions."""
from common import *
from tensor_engine.graph import DENSE

def graph(fn, scanned):
    g = Graph()
    width, out = g.dim("width", width=1), g.dim("out")
    x = g.input("x", g.dim("in"), encoding=DENSE)
    h = g.linear(x, width, "W_in")
    if fn == "prod":
        h = g.act(h, "sigmoid", "gate")
    y = g.scan(h, "scan", fn, 1) if scanned else h
    g.loss(g.linear(y, out, "W_out"), CROSS_ENTROPY)
    return g

for fn in ("sum", "prod"):
    for scanned in (False, True):
        try:
            d = derive_for(graph(fn, scanned), ADAM)
        except Exception as e:
            print(fn, scanned, "RAISED", type(e).__name__, str(e)[:300]); continue
        print(fn, "scanned" if scanned else "plain")
        show(d, ("W_in", "W_out"), ("scan",) if scanned else ())
        print("  stated:", [s.name for s in d.stated][:40])
