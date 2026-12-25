"""F200-S17 repros: each line prints got vs expected. Run: python fleet/S17/repro.py (after pip install -e '.[torch,dev]')."""
from fractions import Fraction as F
from types import SimpleNamespace

from tensor_engine import lp, uniqueness
from tensor_engine.exponents import ONE, Affine, Envelope, Mono, Var, normal
from tensor_engine.graph import Graph


def show(tag, got, expected):
    try:
        got = got()
    except Exception as error:      # the repro's point is sometimes the crash
        got = f"RAISES {type(error).__name__}: {error}"
    print(f"{tag}\n    got      {got!r}\n    expected {expected}")


# 1 (W) a float exponent is read as its binary expansion, silently
show("1a Graph.dim('h', width=0.1).size == Mono.of(width='1/10')",
     lambda: (Graph().dim("h", width=0.1).size, Graph().dim("h", width=0.1).size == Mono.of(width="1/10")),
     "n^(1/10) and True, or a refusal of the inexact float")
show("1b Mono.of(width=0.1) * 3 == Mono.of(width=0.3)", lambda: Mono.of(width=0.1) * 3 == Mono.of(width=0.3),
     "True (3/10 both), or a refusal")
show("1c Affine.var(v) * 0.1", lambda: Affine.var(Var("sigma", "W")) * 0.1, "1/10*sigma[W], or a refusal")

# 2 (P) Mono's constructor takes any power list; the arithmetic assumes sorted, distinct, nonzero Fractions
a, b = Mono.of(a=1), Mono.of(b=1)
zero = Mono((("a", F(0)),))
show("2a Mono((('a', 0),)).max(ONE)", lambda: zero.max(ONE), "1 (got the empty envelope, -infinity)")
show("2b zero == ONE, with le both ways", lambda: (zero == ONE, zero.le(ONE), ONE.le(zero)), "(True, True, True)")
unsorted = Mono((("b", F(1)), ("a", F(1))))
show("2c unsorted b·a + a·b", lambda: unsorted + Mono.of(a=1, b=1), "a^2 b^2")
show("2d Mono((('a', 0.5),)).le(a)", lambda: Mono((("a", 0.5),)).le(a), "True, or a refusal at construction")

# 3 (P) empty and unreduced envelopes are constructible and returned
show("3a normal([])", lambda: normal([]), "None (as mono_max([])) or a refusal; got an Envelope with no groups")
show("3b normal([]).at({'a': 1})", lambda: normal([]).at({"a": F(1)}), "a refusal naming the empty envelope")
single = Envelope(((a,),))
show("3c Envelope(((a,),)) == a, le both ways, same hash",
     lambda: (single == a, single.le(a), a.le(single), hash(single) == hash(a)), "(True, True, True, True)")

# 4 (P) Affine addition is not commutative on a repeated variable (left: last coefficient; right: sum)
v, x = Var("sigma", "W"), Affine.var(Var("mu", "W"))
repeated = Affine(ONE, ((v, F(1)), (v, F(1))))
show("4 x + r, r + x, -r for r = sigma + sigma", lambda: (x + repeated, repeated + x, -repeated),
     "mu + 2*sigma twice and -2*sigma, or a refusal at construction")

# 5 (P) uniqueness._face: a reported quantity unbounded over the optimal face crashes instead of reporting it
rows = [({0: F(1)}, F(1)), ({1: F(-1)}, F(0))]          # sigma <= 1, mu >= 0; maximise sigma: mu is free above
cert = lp.Certificate("c", ["sigma[W]", "mu[W]"], ["r0", "r1"], rows, [], [F(1), F(0)], [(0, {0: F(1)})],
                      objectives=[0])
show("5a lp.verify(cert)", lambda: lp.verify(cert), "[] (a valid certificate of the maximum)")
call = SimpleNamespace(variables=[Var("sigma", "W"), Var("mu", "W")])
show("5b uniqueness._face(Space(cert), call)", lambda: uniqueness._face(uniqueness.Space(cert), call)[0],
     "mu[W]: (0, unbounded) reported as not face-unique, or a named refusal")

# 6 (P) lp.verify reads a negative multiplier index as a row from the end
show("6 lp.verify with dual {-2: 1} (no row -2)",
     lambda: lp.verify(lp.Certificate("c", ["sigma[W]", "mu[W]"], ["r0", "r1"], rows, [], [F(1), F(0)],
                                      [(0, {-2: F(1)})], objectives=[0])),
     "a problem naming the out-of-range row (Lean's rows are indexed by naturals)")
