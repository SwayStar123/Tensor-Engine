# Item 2: small-sigma expansion (59)-(61): A, J*, remainder bound; numeric (evaluator) + sympy symbolic Taylor.
from asym_common import *
from math import comb, prod, exp

def AJ(n, C, B, l, e, wrong=None):
    D = C + B; T = n + D; a = 1 / T; L = sum(l); m = L + e; S2 = sum(x * x for x in l)
    A = S2 - 2 * m * L * a + m * (m + 1) * n * a * a - m * n * a
    K = 2 * L * a + 2 * (m + 1) * a - 2 * (m + 1) * n * a * a - 1 + n * a
    F = 1 - (n + 2) * a + 2 * n * a * a
    G = 4 - (2 * n + 8) * a + 6 * n * a * a
    J = (A * A + 2 * m * a * (-2 * S2 + (2 * m * a + K) * L - n * m * a * K) - m * (2 * L + n) * a * F
         + m * (m + 1) * n * a * a * G)
    if wrong == 'noG': J = J - m * (m + 1) * n * a * a * G
    if wrong == 'A': A = A * 1.01
    if wrong == 'signF': J = J + 2 * m * (2 * L + n) * a * F
    return A, J, T, m, S2, L

cases = [(3, 0, 0, (2,), 0), (4, 1, 0, (1,), 1), (3, 2, 0.5, (1, 1), 0), (5, 1, 1, (2, 1), 1), (6, 1, 1, (1,), 2),
         (4, 1, 0.5, (3,), 0), (2, 1, 0.5, (1, 1), 1), (7, 3, 0, (2,), 0), (5, 0, 1.5, (1, 1, 1), 0), (4, 1, 0, (2, 2), 0), (3, 1, 0, (1,), 3)]
print("== numeric: ratio r(sigma) = (M/T^-m - 1 - A s^2/2) / (J* s^4/8)  -> 1 ; controls: J* without G term, A*1.01")
print("(evaluator certified: asserts bound/value<1e-9 inside mom())")
for c in cases:
    n, C, B, l, e = c
    A, J, T, m, S2, L = AJ(*c)
    row = []
    for sig in [0.4, 0.2, 0.1, 0.05, 0.02, 0.01]:
        M = mom(n, C, B, sig, l, e) * T ** m
        row.append((M - 1 - A * sig ** 2 / 2) / (J * sig ** 4 / 8) if abs(J) > 1e-12 else float('nan'))
    A2, Jw, *_ = AJ(*c, wrong='noG')
    Aw, _, *_ = AJ(*c, wrong='A')
    rw = []
    for sig in [0.1]:
        M = mom(n, C, B, sig, l, e) * T ** m
        rw.append(((M - 1 - A * sig ** 2 / 2) / (Jw * sig ** 4 / 8) if abs(Jw) > 1e-12 else float('nan'),
                   (M - 1 - Aw * sig ** 2 / 2) / (J * sig ** 4 / 8)))
    print(f" n={n} C={C} B={B} l={l} e={e}: A={A:.5f} J*={J:.5f}; ratios s=.4,.2,.1,.05,.02,.01: " + " ".join(f"{r:.5f}" for r in row)
          + f" | control noG (s=.1): {rw[0][0]:.4f}; control A*1.01 (s=.1): {rw[0][1]:.2f}")

print("== remainder bound (61): |M/T^-m - 1 - A s^2/2 - J* s^4/8| <= s^6/48 prod_{j=0}^5 (L+m+2j) exp((S2+m^2)s^2/2)")
for c in cases:
    n, C, B, l, e = c
    A, J, T, m, S2, L = AJ(*c)
    out = []
    ok = True
    for sig in [0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0]:
        M = mom(n, C, B, sig, l, e) * T ** m
        R = abs(M - 1 - A * sig ** 2 / 2 - J * sig ** 4 / 8)
        bd = sig ** 6 / 48 * prod(L + m + 2 * j for j in range(6)) * exp((S2 + m * m) * sig ** 2 / 2)
        ok &= R <= bd
        out.append(f"{R:.1e}/{bd:.1e}")
    print(f" n={n} C={C} B={B} l={l} e={e}: holds={ok}; |R|/bound at s=.05,.1,.2,.4,.8,1.5,3: " + " ".join(out))
# also (63): Q_n
print("== (63) Q_n = (1/n)[1+(1-1/n)s^2+(1/2-7/(2n)+3/n^2)s^4]+R")
for n in [2, 3, 10]:
    for sig in [0.2, 0.1]:
        Q = sum_p2(n, sig).value
        pred = (1 + (1 - 1 / n) * sig ** 2 + (0.5 - 3.5 / n + 3 / n ** 2) * sig ** 4) / n
        pw = (1 + (1 - 1 / n) * sig ** 2 + (0.5 - 3.5 / n + 2 / n ** 2) * sig ** 4) / n
        print(f" n={n} s={sig}: Q={Q:.12f} pred={pred:.12f} diff/s^6={(Q-pred)/sig**6:.4f}; control(3/n^2->2/n^2) diff/s^6={(Q-pw)/sig**6:.3f}")

print("== sympy: independent Taylor expansion of E f(sigma z) to order sigma^4 via Gaussian moments (no heat-kernel formula)")
import sympy as sp
def sym_J(n, l, e, Dval):
    eps = sp.symbols('eps'); zs = sp.symbols('z0:%d' % n)
    L = sum(l); m = L + e
    f = sp.exp(sum(l[i] * eps * zs[i] for i in range(len(l)))) / (Dval + sum(sp.exp(eps * z) for z in zs)) ** m
    ser = sp.series(f, eps, 0, 5).removeO()
    ser = sp.expand(ser)
    def gm(k): return 0 if k % 2 else sp.factorial2(k - 1) if k > 0 else 1
    res = {}
    for k in range(0, 5):
        ck = ser.coeff(eps, k)
        poly = sp.Poly(ck, *zs)
        tot = 0
        for mon, co in poly.terms():
            w = 1
            for p in mon: w *= gm(p)
            tot += co * w
        res[k] = sp.nsimplify(sp.simplify(tot))
    return res, m
for (n, l, e, Dval) in [(2, (1,), 1, sp.Rational(1)), (2, (2,), 0, sp.Rational(0)), (3, (1, 1), 1, sp.Rational(3, 2)), (3, (2,), 1, sp.Rational(2)), (3, (1,), 0, sp.Rational(1, 2)), (2, (1, 1), 2, sp.Rational(5, 3))]:
    res, m = sym_J(n, l, e, Dval)
    T = n + Dval
    # eval engine formula (use floats via AJ with C=Dval,B=0)
    A, J, Tt, mm, S2, Ls = AJ(n, float(Dval), 0, l, e)
    cA = float(res[2] * T ** m * 2); cJ = float(res[4] * T ** m * 8)
    print(f" n={n} l={l} e={e} D={Dval}: symbolic A={cA:.12f} (formula {A:.12f}); symbolic J*={cJ:.12f} (formula {J:.12f}); sigma^1,3 coeffs zero: {res[1]==0 and res[3]==0}")
