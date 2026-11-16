"""Break-it #280: streams X_j = C_j b + s e, near the refused copies-up-to-scale (s = 0: gains exactly 0) and the
passing control (s = 1). Small s keeps the streams' correlation 1 - O(s^2), outside the 1e-9 guard: does the latent's
reading follow execution?"""
import sys
import numpy as np
from tensor_engine import Graph
from tensor_engine.exponents import ONE
from tests import test_first_step_mhc as T

s, name = float(sys.argv[1]), sys.argv[2]


def graph():
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    C = g.act(g.bias(g.linear(e, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    X = g.mul(g.expand(C, (n, d), "Cx", new=(1,)), g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)), "write")
    small = g.scale(g.expand(e, (n, d), "copies", new=(0,)), ONE, name="small", base_factor=s)
    X = g.add(X, small, "X")
    A = g.act(g.bias(g.linear(g.norm(X, "xh", gain=False), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(A, X, n, "read"), "ln", gain=False), vocab, "head"))
    return g


case = f"near_copies_{s:g}"
T.CASES[case] = (graph, T.BASE, {})
try:
    p = T._predict(case, name)
except Exception as e:
    print(f"{case} {name}: REFUSED {type(e).__name__}: {str(e)[:300]}")
    sys.exit()
print(f"{case} {name}: DERIVES, max SE {max(p.quadrature_error.values()):.4f}")
measured = T._measured(case, name)
total = sum(g.mean() for g in measured.values())
for k, gains in sorted(measured.items()):
    m, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
    pred = p.params[k].gain if k in p.params else 0.0
    print(f"  {k[0]:>8}: pred {pred:.4g} meas {m:.4g} (SE {se / abs(m) if m else 0:.1%}, share {abs(m) / total:.1e})"
          + (f" ratio {pred / m:.3f}" if m else ""))
print("misses:", T._misses(case, name, p))
