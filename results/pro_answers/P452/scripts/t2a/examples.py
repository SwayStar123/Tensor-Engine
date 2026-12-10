"""Worked examples: exact certificates (primal delta, dual y) and ODE / Euler confirmation. Deterministic (no randomness)."""
import math
from fractions import Fraction as Fr
from onsetlib import *

def show_cert(name, S, Z=frozenset()):
    s, dl, y, rows, w = exact_certificate(S, Z)
    print(f"  [{name}] Z={sorted(Z)} sigma={s}  delta={[str(x) for x in dl]}  y(pairs {rows})={[str(v) for v in y]}  w={[str(v) for v in w]}")
    return s

def slopes(Ts, ns):
    return [round(math.log(Ts[k + 1] / Ts[k]) / math.log(ns[k + 1] / ns[k]), 4) for k in range(len(ns) - 1)]

print("== E1: N=1, xdot = x^2 + n^-1, d=3.  sigma*=1/2, exact T -> (pi/2) n^(1/2)")
S = System([3], [(0, [2], 0, 1), (0, [0], 1, 1)])
s = show_cert("E1", S)
ns = [1e2, 1e4, 1e6, 1e8]
Ts = [ode_times(S, n)[0] for n in ns]
print("  ODE T/n^0.5:", [round(T / n ** 0.5, 5) for T, n in zip(Ts, ns)], " pi/2 =", round(math.pi / 2, 5), " slopes", slopes(Ts, ns))
ns = [1e2, 1e4, 1e6]
Te = [euler_times(S, n)[0] for n in ns]
print("  Euler(eta=1) T/n^0.5:", [round(T / n ** 0.5, 4) for T, n in zip(Te, ns)], " slopes", slopes(Te, ns))

print("== E2: x1' = x2^2 ; x2' = x1 + n^-1 (A=[[0,2],[1,0]] plus forcing), d=(2,2)")
S0 = System([2, 2], [(0, [0, 2], 0, 1), (1, [1, 0], 0, 1)])
S2 = System([2, 2], [(0, [0, 2], 0, 1), (1, [1, 0], 0, 1), (1, [0, 0], 1, 1)])
print("  single-monomial (no forcing):"); show_cert("E2-no-forcing", S0)
al = np.linalg.solve(np.array([[0, 2], [1, 0]]) - np.eye(2), np.ones(2)); print("  alpha =", al, " min d/alpha =", min(np.array([2, 2]) / al))
print("  with forcing term:"); show_cert("E2", S2)
ns = [1e2, 1e4, 1e6, 1e8]
for nm, SS in (("no-forcing", S0), ("forcing", S2)):
    Ts = [ode_times(SS, n, capped=False)[0:2] for n in ns]; Tm = [min(t) for t in Ts]
    print(f"  ODE first onset {nm}: slopes", slopes(Tm, ns), "T/n^s:", [round(t / n ** float(exact_certificate(SS)[0]), 4) for t, n in zip(Tm, ns)])

print("== E3 (capped): x1' = x1^2, x2' = n^-3 x1, d=(1,2): sigma*=1 but L=(1,3), T_max exponent 3")
S3 = System([1, 2], [(0, [2, 0], 0, 1), (1, [1, 0], 3, 1)])
show_cert("E3 Z={}", S3)
L, cache = L_exponents(S3)
print("  L_i =", [str(Fr(x).limit_denominator(1000)) for x in L], " tau from gfp bisection:", [round(x, 4) for x in tau_from_gfp(S3)])
for Z, v in cache.items(): print("   sigma(Z=%s) = %.4f" % (sorted(Z), v))
show_cert("E3 Z={1}", S3, frozenset({0}))
ns = [1e2, 1e3, 1e4, 1e5]
Ts = [ode_times(S3, n) for n in ns]
print("  capped ODE T_1/n:", [round(t[0] / n, 4) for t, n in zip(Ts, ns)], " T_2/n^3:", [round(t[1] / n ** 3, 4) for t, n in zip(Ts, ns)])
ns = [10.0, 30.0, 100.0]
Te = [euler_times(S3, n) for n in ns]
print("  capped Euler T_1/n:", [round(t[0] / n, 4) for t, n in zip(Te, ns)], " T_2/n^3:", [round(t[1] / n ** 3, 4) for t, n in zip(Te, ns)])
print("  uncapped ODE (x1 blows up), T_2 first onset of max:", [ode_times(S3, n, capped=False)[0] / n for n in [1e2, 1e3]])

print("== E4: P450 counterexample A=[[0,0,2],[1,0,2],[0,1,0]], d=(1,10,10), plus a sum term n^-2 x1 x3 on row 3")
S4 = System([1, 10, 10], [(0, [0, 0, 2], 0, 1), (1, [1, 0, 2], 0, 1), (2, [0, 1, 0], 0, 1), (2, [1, 0, 1], 2, 1)])
show_cert("E4", S4)
S4b = System([1, 10, 10], [(0, [0, 0, 2], 0, 1), (1, [1, 0, 2], 0, 1), (2, [0, 1, 0], 0, 1)])
show_cert("E4 (no sum term)", S4b)

ns = [1e2, 1e3, 1e4, 1e5]
for nm, SS in (("sum term (sigma*=3)", S4), ("no sum term (sigma*=11/3)", S4b)):
    sg = float(exact_certificate(SS)[0])
    Ts = [min(ode_times(SS, n, capped=False)) for n in ns]
    print(f"  ODE {nm}: slopes", slopes(Ts, ns), " T/n^s:", [round(t / n ** sg, 4) for t, n in zip(Ts, ns)], " T/(n^s ln n):", [round(t / n ** sg / math.log(n), 4) for t, n in zip(Ts, ns)])
