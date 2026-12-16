import pickle, math, collections
from tensor_engine import validate
out = pickle.load(open("/tmp/claude-0/s/828641313035/scratchpad/c_all.pkl", "rb"))
for key in ("pooled3", "powered"):
    cs = out[key]
    print("=====", key, len(cs), "checks; types", collections.Counter(type(c).__name__ for c in cs))
    print("quantities", collections.Counter(c.quantity for c in cs))
    for al in (0.25, 0.3):
        f, u = validate.gate(cs, al)
        print(f"allowance {al}: failing {len(f)} unresolved {len(u)}")
        for s in f: print("  FAIL", s)
        for s in u[:40]: print("  UNRES", s)
    print("uncalibrated:", [(c.quantity, c.name, c.uncalibrated) for c in cs if getattr(c, "uncalibrated", None)])
    print("undetermined:", [(c.quantity, c.name, c.undetermined) for c in cs if getattr(c, "undetermined", None)])
    print("refuted:", [(c.quantity, c.name, c.refuted) for c in cs if getattr(c, "refuted", None)])

print("\n##### TABLE")
P = out["powered"]
by = {(c.quantity, c.name): c for c in P}
single = {s: {(c.quantity, c.name): c for c in out[("single", s)]} for s in (0, 1, 2)}
pooled3 = {(c.quantity, c.name): c for c in out["pooled3"]}
def fmt(q, n):
    c = by.get((q, n))
    if c is None: return f"{q}:{n}=NA"
    s = "/".join(f"{single[k][(q, n)].measured:+.2f}" for k in (0, 1, 2))
    lo, hi = c.band(0.3)
    m = c.margin(validate.ERROR_RATE / validate.n_tests(P))
    return f"{q:6s}{n:9s} exp {c.engine:+.2f} seeds0/1/2 {s} pooled3 {pooled3[(q,n)].measured:+.2f} pooled23 {c.measured:+.2f}±{c.se:.3f} band[{lo:+.2f},{hi:+.2f}]±{m:.2f} err {c.error:+.2f} {'FAIL' if c.failure(0.3, validate.ERROR_RATE/validate.n_tests(P)) else 'ok'}"
names = sorted({n for q, n in by if q in ("param","update","own")}, key=lambda s: s)
for n in names:
    for q in ("forward","param","update","own","delta","damped"):
        if (q, n) in by: print(fmt(q, n))
print("scores rows:")
for n in ("scores0","scores1"):
    for q in ("forward","grad","delta"):
        if (q,n) in by: print(fmt(q,n))
print("# no check for:", [n for q,n in by if q=="grad" and ("param", n) not in by][:80])
