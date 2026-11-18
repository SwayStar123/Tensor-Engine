"""Checks both indeterminacy counterexamples in exact / high-precision arithmetic."""
from fractions import Fraction as Fr
from math import comb
import mpmath
from mpmath import mp, mpf, exp, nsum, inf

mp.dps = 60

# ---- sol section 4: lattice laws for U with masses ~ exp(-4 (k+alpha)^2) at 8 (k+alpha) ----
def lattice_E(alpha, g):
    w = lambda k: exp(-4 * (k + alpha) ** 2)
    return nsum(lambda k: w(k) * g(8 * (k + alpha)), [-inf, inf]) / nsum(w, [-inf, inf])

print("sol sec.4: E_alpha[e^{nU}] vs N(0,8) value e^{4n^2}")
for n in range(-3, 4):
    a0, a5 = lattice_E(0, lambda u: exp(n * u)), lattice_E(mpf(1) / 2, lambda u: exp(n * u))
    print(f"  n={n:+d}  alpha=0: {mpmath.nstr(a0 / exp(4 * n * n) - 1, 5)}  alpha=1/2: {mpmath.nstr(a5 / exp(4 * n * n) - 1, 5)}  (rel. dev.)")
tgt = lambda u: 49 / (6 + exp(7 * u)) ** 2
g0, g5 = lattice_E(0, tgt), lattice_E(mpf(1) / 2, tgt)
gauss = mpmath.quad(lambda u: tgt(u) * mpmath.npdf(u, 0, mpmath.sqrt(8)), [-inf, -10, 0, 10, inf])
print(f"  (42)^2 I: alpha=0 {mpmath.nstr(g0, 12)}  alpha=1/2 {mpmath.nstr(g5, 12)}  Gaussian N(0,8) {mpmath.nstr(gauss, 12)}")
print(f"  ratio {mpmath.nstr(g0 / g5, 8)}  > 20/17 = {mpmath.nstr(mpf(20) / 17, 8)}: {g0 / g5 > mpf(20) / 17}")
print(f"  claims: sum_k>=1 e^-4k^2 = {mpmath.nstr(nsum(lambda k: exp(-4 * k * k), [1, inf]), 6)} < 1/15; alpha=0 target > 15/17: {g0 > mpf(15) / 17}; alpha=1/2 < 3/4: {g5 < mpf(3) / 4}")
# Z_t >= 1 on every atom (AM-GM): Z_t = (6 e^{-U} + e^{6U}) / 7
print("  min_U Z_t over the atoms |U|<=40:", mpmath.nstr(min((6 * exp(-u) + exp(6 * u)) / 7 for u in [8 * (k + a) for k in range(-5, 6) for a in (0, mpf(1) / 2)]), 6))
# realised score variance of X_t7 = 6U in that Gaussian instance, vs the regime
print("  Gaussian instance: Var X_t7 = 36*8 = 288, K_77 = 8*64*49/|q|^2 =", [Fr(8 * 64 * 49, q) for q in (8, 26)])

# ---- astra section 2: binomial even/odd laws on 1 + 16 j ----
print("astra sec.2:")
pts = [1 + 16 * j for j in range(6)]
E = {pts[j]: Fr(comb(5, j), 16) for j in range(0, 6, 2)}
O = {pts[j]: Fr(comb(5, j), 16) for j in range(1, 6, 2)}
mom = lambda P, k: sum(w * Fr(z) ** k for z, w in P.items())
print("  total masses", sum(E.values()), sum(O.values()))
print("  E-O moments k=0..6:", [mom(E, k) - mom(O, k) for k in range(7)])
mup = {}
mum = {}
for (P, Q, tgtd) in [(E, E, mup), (O, O, mup), (E, O, mum), (O, E, mum)]:
    for z, a in P.items():
        for w, b in Q.items():
            tgtd[(z, w)] = tgtd.get((z, w), 0) + a * b / 2
bm = lambda mu, a, b: sum(wt * Fr(z) ** a * Fr(w) ** b for (z, w), wt in mu.items())
bad = [(a, b) for a in range(12) for b in range(12) if bm(mup, a, b) != bm(mum, a, b)]
print("  first mismatching bivariate moment degrees:", min(a + b for a, b in bad), "e.g.", sorted(bad, key=sum)[:3])
Ip, Im = bm(mup, -2, -2), bm(mum, -2, -2)
print(f"  I+ = {float(Ip):.6e}, I- = {float(Im):.6e}, ratio = {float(Ip / Im):.4f} > 289/32 = {289 / 32:.4f}: {Ip / Im > Fr(289, 32)}")
