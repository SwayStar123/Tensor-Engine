"""F200-S08 finding 1: Graph.offset(value=0.0) is read as a Theta(1) constant, unstated and unrefused.
Run: python fleet/S08/repro_offset_zero.py"""
import warnings
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, format_table, parameterize
from tensor_engine.exponents import Mono


def build(zero_offset: bool):
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.scale(g.linear(g.input("x", g.dim("in")), n, "W1"), Mono.of(width=-1), name="s")   # Theta(n^-1)
    if zero_offset:
        h = g.offset(h, "c", value=0.0)      # x + 0.0: the identity
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g, h


for zero_offset in (True, False):
    g, h = build(zero_offset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = derive_for(g, ADAM)
    print("got (offset value=0.0)" if zero_offset else "expected (same function, no offset)")
    print(format_table(parameterize(d, ADAM)))
    print("  forward of W_out's input:", d.forward[h.name], "| issues:", d.issues)
    print("  offset/addend premises stated:", sorted(s.name for s in d.stated if "offset" in s.name or "addend" in s.name))
