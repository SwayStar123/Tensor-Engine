"""Exact (sympy) checks of the algebra in S/out/abstract.md. Nodes t = 2h, h, h/2 (h = 1/V)."""
import sympy as sp

h, t, R, M, eps, s = sp.symbols("h t R M eps s", positive=True)
nodes = [2 * h, h, h / 2]


def lagrange0(ns):
    return [sp.simplify(sp.prod([m / (m - n) for m in ns if m != n])) for n in ns]


lam = lagrange0(nodes)
assert lam == [sp.Rational(1, 3), -2, sp.Rational(8, 3)]
print("weights", lam, "sum|lam| =", sum(abs(x) for x in lam))

# A1: T - F(0) = F'''/6 * h^3 for a cubic, zero for quadratics.
a0, a1, a2, a3 = sp.symbols("a0:4")
F = a0 + a1 * t + a2 * t**2 + a3 * t**3
T = sum(l * F.subs(t, n) for l, n in zip(lam, nodes))
assert sp.simplify(T - a0 - a3 * h**3) == 0

# Peano kernel of T - F(0) for order 3: K(s) = sum lam_i (t_i - s)_+^2 / 2 ; nonnegative, mass h^3/6.
K = sum(l * sp.Piecewise(((n - s) ** 2 / 2, s < n), (0, True)) for l, n in zip(lam, nodes))
mass = sp.integrate(K.subs(h, 1), (s, 0, 2))
assert mass == sp.Rational(1, 6)
import numpy as np
ss = np.linspace(0, 2, 4001)
Kn = sp.lambdify(s, K.subs(h, 1), "numpy")(ss)
assert Kn.min() > -1e-14
print("order-3 Peano kernel >= 0, mass h^3/6: ok")

# two-node rule Q1 = 2F(h/2) - F(h):  Q1 - F(0) = -F''/2 * h^2/2
Q1 = 2 * F.subs(t, h / 2) - F.subs(t, h)
assert sp.simplify((Q1 - a0).subs(a3, 0) + a2 * h**2 / 2) == 0
# T = Q1 + D0/3, D0 = d0 - 2 d1 = (3/2) h^2 [h/2,h,2h]F
x_m1, x_0, x_1 = [F.subs(t, n) for n in nodes]
d0, d1 = x_m1 - x_0, x_0 - x_1
D0 = d0 - 2 * d1
assert sp.simplify(T - Q1 - D0 / 3) == 0
dd2 = ((x_m1 - x_0) / h - (x_0 - x_1) / (h / 2)) / (2 * h - h / 2)
assert sp.simplify(D0 - sp.Rational(3, 2) * h**2 * dd2) == 0
# D0 = h^2 * int beta F'' with hat beta; weighted mean point 7h/6
assert sp.simplify(D0 - (sp.Rational(3, 4) * h**2 * (2 * a2 + 6 * a3 * sp.Rational(7, 6) * h))) == 0
print("T = Q1 + D0/3, D0 = (3/4) h^2 F''(7h/6) for cubics: ok")

# B2 sharpness: F''' = -M const, F''(0) = m:  |T-L|/|D0| = (2h/9) Lam/(1 - 7 h Lam/6), Lam = M/m
m = sp.symbols("m", positive=True)
Fc = a0 + a1 * t + m / 2 * t**2 - M / 6 * t**3
Tc = sum(l * Fc.subs(t, n) for l, n in zip(lam, nodes))
D0c = (Fc.subs(t, 2 * h) - Fc.subs(t, h)) - 2 * (Fc.subs(t, h) - Fc.subs(t, h / 2))
Lam = M / m
assert sp.simplify((a0 - Tc) / D0c - (2 * h / 9) * Lam / (1 - 7 * h * Lam / 6)) == 0
print("Lambda_0 bound attained by the cubic: ok")

# A4: divided difference of R/(R-t) at 0 and the nodes -> T - F(0) = h^3/prod(R - t_i)
G = R / (R - t)
TG = sum(l * G.subs(t, n) for l, n in zip(lam, nodes))
assert sp.simplify(TG - 1 - h**3 / sp.prod([R - n for n in nodes])) == 0
# e_k = sum lam_i (t_i/h)^k  in (0, 2^k/3) for k >= 3
for k in range(3, 40):
    ek = sum(l * (n / h) ** k for l, n in zip(lam, nodes))
    assert 0 < ek < sp.Rational(2**k, 3)
print("analytic majorant extremal 1/(1-t/R): T - F(0) = x^3/((1-2x)(1-x)(1-x/2)): ok")

# E: the cubic negative control F = 1 + eps (x-2)(x-1)(x-1/2), x = t/h
x = t / h
Fe = 1 + eps * (x - 2) * (x - 1) * (x - sp.Rational(1, 2))
assert [sp.simplify(Fe.subs(t, n)) for n in nodes] == [1, 1, 1]
assert sp.simplify(Fe.subs(t, 0) - (1 - eps)) == 0
assert sp.simplify(sp.diff(Fe, t, 3) - 6 * eps / h**3) == 0
F2 = sp.diff(Fe, t, 2)
assert sp.simplify(F2.subs(t, 0) + 7 * eps / h**2) == 0 and sp.simplify(F2.subs(t, 7 * h / 6)) == 0
# remainder after its own quadratic is eps x^3 -> M_X = eps V^3
assert sp.simplify(Fe - ((1 - eps) + sp.Rational(7, 2) * eps * x - sp.Rational(7, 2) * eps * x**2) - eps * x**3) == 0
print("cubic: F(4h) =", sp.simplify(Fe.subs(t, 4 * h)), " F(h/4) =", sp.simplify(Fe.subs(t, h / 4)))
# third divided difference with 4th node (either side) equals eps/h^3
def dd(ns, f):
    if len(ns) == 1:
        return f.subs(t, ns[0])
    return sp.simplify((dd(ns[1:], f) - dd(ns[:-1], f)) / (ns[-1] - ns[0]))
for extra in (4 * h, h / 4):
    assert sp.simplify(dd([extra] + nodes, Fe) - eps / h**3) == 0
print("cubic: Delta3 = eps V^3 on either 4-width design; T - h^3 Delta3 = 1 - eps exactly")

# four-node weights and noise amplification
for ns in ([4 * h, 2 * h, h, h / 2], [2 * h, h, h / 2, h / 4], [4 * h, 2 * h, h, h / 2, h / 4]):
    w = lagrange0(ns)
    print("nodes/h", [n / h for n in ns], "weights", w, "sum|w|", sum(abs(v) for v in w),
          "prod t/k! /h^k", sp.prod(ns) / sp.factorial(len(ns)) / h ** len(ns))

# Blaschke counterexample (half-plane): b(w) = prod (w - w_i)/(w + w_i), -> 1, zero at the widths
w = sp.symbols("w", positive=True)
V = sp.symbols("V", positive=True)
b = sp.prod([(w - wi) / (w + wi) for wi in (V / 2, V, 2 * V)])
assert sp.limit(b, w, sp.oo) == 1 and all(b.subs(w, wi) == 0 for wi in (V / 2, V, 2 * V))
print("Blaschke half-plane counterexample: ok")

# astra vs Lambda_0: eta = 2 h Lam/3 route gives 8 eta/(3-15 eta); ours (2hLam/9)/(1-7hLam/6)
L = sp.symbols("L", positive=True)
eta = 2 * h * L / 3
print("astra-from-M3 multiplier:", sp.simplify(8 * eta / (3 - 15 * eta)), " ours:", sp.simplify((2 * h * L / 9) / (1 - 7 * h * L / 6)))
