"""F200-S08 findings 2-3 (W): premises the graph refutes stay merely stated; h - h (control) is refuted.
Run: python fleet/S08/repro_stated_but_decidable.py"""
import warnings
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, format_table, parameterize
from tensor_engine.exponents import ONE, Mono


def stem(g, name):
    n = g.dims.get("hidden") or g.dim("hidden", width=1)
    x = g.tensors["x"] if "x" in g.tensors else g.input("x", g.dim("in"))
    return g.linear(x, n, name)


def small(g, name):
    return g.scale(stem(g, name), Mono.of(width=-1), name="s_" + name)        # Theta(n^-1), mean zero


def neg(g, t):
    return g.scale(t, ONE, name="neg", base_factor=-1.0)


def control(g):                 # h - h: refuted today (`affine_lineage.identically_zero`)
    u = stem(g, "W1")
    return g.add(u, neg(g, u))


def disjoint_supports(g):       # relu(u) * relu(-u) = 0 identically
    u = stem(g, "W1")
    return g.mul(g.act(u, "relu"), g.act(neg(g, u), "relu"))


def constants_cancel(g):        # (1 + s1) - (1 + s2) = s1 - s2 = Theta(n^-1)
    a, b = g.offset(small(g, "W1"), "p", value=1.0), g.offset(small(g, "W2"), "q", value=1.0)
    return g.add(a, neg(g, b))


def offsets_cancel(g):          # (s + 1) - 1 = s = Theta(n^-1)
    return g.offset(g.offset(small(g, "W1"), "p", value=1.0), "m", value=-1.0)


WATCH = ("correlated operands do not cancel", "orthogonal addends", "offset mean not cancelled")
TRUE = {"control": "0", "disjoint_supports": "0", "constants_cancel": "n^-1", "offsets_cancel": "n^-1"}
for case in (control, disjoint_supports, constants_cancel, offsets_cancel):
    g = Graph()
    h = case(g)
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = derive_for(g, ADAM)
    print(f"== {case.__name__}: got forward {d.forward[h.name]}, expected {TRUE[case.__name__]}")
    print(format_table(parameterize(d, ADAM)))
    print("  stated:", [s.name for s in d.stated if s.name in WATCH])
    print("  decided:", [(str(k), str(v.outcome) if hasattr(v, 'outcome') else str(v)) for k, v in getattr(d, 'decided', {}).items()
                         if any(w in str(k) for w in WATCH)] if isinstance(getattr(d, 'decided', None), dict) else getattr(d, 'decided', None))
    print("  issues:", d.issues)
