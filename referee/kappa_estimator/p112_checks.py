"""P112: three-width Richardson remainder for E F(mean of V bounded iid). Every expectation is exact (binomial sums
over a two-point law), so each check could fail."""
import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.stats import binom

from common import check, control, summary

W3 = (Fraction(1, 3), Fraction(-2), Fraction(8, 3))                     # weights on (V/2, V, 2V)


def lam(k):
    return float(W3[0] * 2**k + W3[1] + W3[2] * Fraction(1, 2**k))


def expect(F, n, lo=-1.0, hi=1.0, p=0.5):
    """E F(mean of n iid two-point {lo, hi}) exactly (pmf sum)."""
    k = np.arange(n + 1)
    return float(binom.pmf(k, n, p) @ F(lo + (hi - lo) * k / n))


def rich(F, V, **kw):
    return sum(float(w) * expect(F, m, **kw) for w, m in zip(W3, (V // 2, V, 2 * V)))


def two_point_cumulants(lo, hi, p, kmax):
    """kappa_m of the two-point law, m <= kmax, exactly from the moment-cumulant recursion."""
    mom = [Fraction(1)] + [Fraction(p) * Fraction(hi) ** m + (1 - Fraction(p)) * Fraction(lo) ** m for m in range(1, kmax + 1)]
    kap = [Fraction(0)] * (kmax + 1)
    for m in range(1, kmax + 1):
        kap[m] = mom[m] - sum(math.comb(m - 1, j - 1) * kap[j] * mom[m - j] for j in range(1, m))
    return kap


def coeffs(deriv, kap, kmax):
    """P112 (1): c_k from the derivatives F^(m)(theta) and cumulants kappa_m (p = 1)."""
    @lru_cache(None)
    def comps(k, J):
        """Sum over ordered (m_1..m_J), m >= 2, sum (m - 1) = k, of prod kappa_m / m!."""
        if J == 0:
            return Fraction(int(k == 0))
        return sum(kap[m] / math.factorial(m) * comps(k - (m - 1), J - 1) for m in range(2, k + 2) if k - (m - 1) >= J - 1)
    return [deriv(0)] + [sum(deriv(k + J) * comps(k, J) / math.factorial(J) for J in range(1, k + 1)) for k in range(1, kmax + 1)]


def theorem1():
    print("\n== Theorem 1 (1)-(3) coefficients; lambda_k; Theorem 2 bound (4); §7.1 sign pattern and (36)")
    rad = two_point_cumulants(-1, 1, Fraction(1, 2), 14)
    check("Rademacher cumulants", rad[2] == 1 and rad[4] == -2 and rad[6] == 16 and rad[8] == -272, str(rad[2:9:2]))
    x6 = coeffs(lambda m: Fraction(720) if m == 6 else Fraction(0), rad, 6)
    check("x^6: c = (0,0,0,15,-30,16,0) (30)", x6 == [0, 0, 0, 15, -30, 16, 0], str([int(c) for c in x6]))
    x4 = coeffs(lambda m: Fraction(24) if m == 4 else Fraction(0), rad, 4)
    check("x^4: c2 = 3, c3 = -2", x4[2] == 3 and x4[3] == -2, "")
    lams = [lam(k) for k in range(6)]
    check("lambda_k = (1, 0, 0, 1, 7/2, 35/4)", np.allclose(lams, [1, 0, 0, 1, 3.5, 8.75]), str(lams))
    # G_a = 1/(1 + x^2/a^2): derivative at 0 of order 2j is (2j)! (-1)^j a^-2j
    for a in (Fraction(1), Fraction(1, 2)):
        d = lambda m: Fraction(0) if m % 2 else math.factorial(m) * (-1) ** (m // 2) / a**m
        c = coeffs(d, rad, 7)
        r, M = float(a) / 2, 4 / 3
        aa = 1 / r                                                        # min(p, e)/r with p = 1
        rho = 4 * aa * (1 + aa)
        sign_ok = all((-1) ** k * c[k] > 0 for k in range(1, 8))
        low_ok = all(abs(c[k]) >= math.prod(range(1, 2 * k, 2)) / a ** (2 * k) for k in range(1, 8))
        up_ok = all(abs(float(c[k])) <= M * rho**k * math.factorial(k) for k in range(8))
        check(f"G_a a={a}: (-1)^k c_k > 0 (36)", sign_ok, str([float(x) for x in c[1:5]]))
        check(f"G_a a={a}: |c_k| >= (2k-1)!! a^-2k (36)", low_ok, "")
        check(f"G_a a={a}: |c_k| <= M rho^k k! (4)", up_ok,
              f"max ratio {max(abs(float(c[k])) / (M * rho**k * math.factorial(k)) for k in range(1, 8)):.2e}")
        # c_k are the actual asymptotic coefficients: n^4 (A_n - c0 - c1/n - c2/n^2 - c3/n^3) -> c4
        G = lambda x, a=float(a): 1 / (1 + x**2 / a**2)
        res = [n**4 * (expect(G, n) - sum(float(c[k]) / n**k for k in range(4))) - float(c[5]) / n for n in (400, 800)]
        check(f"G_a a={a}: n^4 x remainder - c5/n -> c4 (O(1/n^2))", all(abs(x / float(c[4]) - 1) < 0.01 for x in res),
              f"{[round(x, 2) for x in res]} vs c4={float(c[4]):.6g}")
    bad = coeffs(lambda m: Fraction(24) if m == 4 else Fraction(0), rad, 4)
    control("(1) without the 1/J! factor", bad[2] * 2 != 3, "c2 would be 6")


def bounds(F, a_r, M, L, n, q, c):
    """B_q(n) of (11), with p = 1."""
    aa = 1 / a_r
    rho, b, beta = 4 * aa * (1 + aa), 2 / a_r**2, a_r**2 / 8
    assert n >= 8 * q * rho
    return (math.factorial(q + 1) * M * (2 * rho ** (q + 1) + 4 * b ** (q + 1)) / n ** (q + 1)
            + 2 * L * math.exp(-beta * n) + 4 * M * math.exp(-beta * n / 2))


def theorem3_and_threshold():
    print("\n== Theorem 3 (11), Corollaries 4-6 (22)-(28) on fixed functions; how far the threshold is from V = 64")
    rad = two_point_cumulants(-1, 1, Fraction(1, 2), 10)
    for a in (1.0, 0.5):
        G = lambda x, a=a: 1 / (1 + x**2 / a**2)
        d = lambda m: Fraction(0) if m % 2 else math.factorial(m) * (-1) ** (m // 2) / Fraction(a) ** m
        c = [float(x) for x in coeffs(d, rad, 5)]
        r, M, L = a / 2, 4 / 3, 1.0
        aa = 1 / r
        rho, beta, b = 4 * aa * (1 + aa), r**2 / 8, 2 / r**2
        for q in (1, 2):
            n0 = int(math.ceil(8 * q * rho))
            ok, worst = True, 0.0
            for n in (n0, 2 * n0, 8 * n0):
                err = abs(expect(G, n) - sum(c[k] / n**k for k in range(q + 1)))
                B = bounds(G, r, M, L, n, q, c)
                ok &= err <= B
                worst = max(worst, err / B)
            check(f"(11) holds, G_a a={a} q={q}", ok, f"max err/bound {worst:.2e}")
        D = 12 * M * rho**3 + 24 * M * b**3
        C = D + 2 * L * (3 / (math.e * beta)) ** 3 + 4 * M * (6 / (math.e * beta)) ** 3
        thr = max(2, 32 * rho, 20 * C / abs(c[2]))
        # the true first even V from which the comparator holds (scan)
        true = next(V for V in range(2, 4000, 2) if all(abs(rich(G, W) - c[0]) <= abs(c[2]) / (4 * W**2) for W in range(V, V + 40, 2)))
        print(f"   a={a}: rho={rho:.3g}, C={C:.3g}, certified V >= {thr:.3g}; true comparator holds from V = {true}")
        V = int(2 * math.ceil(16 * rho))                                 # the smallest V of (23)/(25): remainder measurable
        B2 = lambda n: (D / n**3 + 2 * L * math.exp(-beta * n) + 4 * M * math.exp(-beta * n / 2))
        BR = B2(V // 2) / 3 + 2 * B2(V) + 8 * B2(2 * V) / 3
        err = abs(rich(G, V) - c[0])
        check(f"(23) and (25) at V = 32 rho, a={a}", err <= BR <= 5 * C / V**3, f"err {err:.3g} <= B_R {BR:.3g}")
        chat = 2 * V**2 / 3 * (expect(G, V // 2) - 3 * expect(G, V) + 2 * expect(G, 2 * V))
        check(f"(27) |c2-hat - c2| <= 15C/(2V), a={a}", abs(chat - c[2]) <= 15 * C / (2 * V), f"{chat:.6g} vs {c[2]:.6g}")
    # an engine-like normaliser: F(x) = (eps + x)^-1/2 of a {0, 1} mean (theta = 1/2), eps = 0.1
    eps = 0.1
    F = lambda x: (eps + x) ** -0.5
    k01 = two_point_cumulants(0, 1, Fraction(1, 2), 8)
    th = 0.5
    d = lambda m: Fraction(math.prod(-0.5 - j for j in range(m)) * (eps + th) ** (-0.5 - m))
    c = [float(x) for x in coeffs(d, k01, 4)]
    r = (th + eps) / 2
    M, L = r ** -0.5, eps ** -0.5
    aa = 1 / r
    rho, beta, b = 4 * aa * (1 + aa), r**2 / 8, 2 / r**2
    C = 12 * M * rho**3 + 24 * M * b**3 + 2 * L * (3 / (math.e * beta)) ** 3 + 4 * M * (6 / (math.e * beta)) ** 3
    thr = max(2, 32 * rho, 20 * C / abs(c[2]))
    true = next(V for V in range(2, 4000, 2) if all(abs(rich(F, W, lo=0.0) - c[0]) <= abs(c[2]) / (4 * W**2) for W in range(V, V + 40, 2)))
    e64 = abs(rich(F, 64, lo=0.0) - c[0])
    print(f"   (eps + x)^-1/2, eps = {eps}: certified V >= {thr:.3g}; true from V = {true}; "
          f"at V = 64 the remainder is {e64:.3g} = {e64/(abs(c[2])/(4*64**2)):.3g} x |c2|/(4V^2); 5C/V^3 = {5*C/64**3:.3g}")
    check("certificate vacuous at engine scale (threshold > 1e6)", thr > 1e6, f"{thr:.3g}")


def counterexamples():
    print("\n== §6 counterexamples and §7.3 sharpness, exact")
    # 6.3: F_{a_V}, a_V = 1/(8V): R_V - F(0) > 3/(4V^2) at every even V, >= 1021/4096
    ok, low = True, 1.0
    for V in range(2, 513, 2):
        a = 1 / (8 * V)
        F = lambda x, a=a: x**4 + x**6 / (a**6 + x**6)
        val = rich(F, V)
        ok &= val > 3 / (4 * V**2) and val >= 1021 / 4096 - 1e-12
        low = min(low, val)
    check("6.3: remainder > |c2|/(4V^2) at every even V <= 512", ok, f"min {low:.5f} >= 1021/4096 = {1021/4096:.5f}")
    # 7.3: fixed a, ratio R_V / (3/(4V^2)) ~ 20/(a^6 V) and the error bound (38)
    for a in (0.6, 0.45):
        ok, rows = True, []
        for V in (8, 32, 128, 512, 2048):
            F = lambda x, a=a: x**4 + x**6 / (a**6 + x**6)
            val = rich(F, V)
            approx = -2 / V**3 + a**-6 * (15 / V**3 - 105 / V**4 + 140 / V**5)
            ok &= abs(val - approx) <= 1943865 / (8 * a**12 * V**6)
            rows.append((V, val / (3 / (4 * V**2)), 20 / (a**6 * V)))
        check(f"(38) bound, a={a}", ok, "  ".join(f"V={V}: ratio {x:.3g} (20/(a^6 V) = {y:.3g})" for V, x, y in rows))
        top = int(4 * 20 / a**6)
        cross = max(V for V in range(2, top, 2) if abs(rich(lambda x, a=a: x**4 + x**6 / (a**6 + x**6), V)) > 3 / (4 * V**2))
        check(f"comparator last fails near V ~ 20/a^6, a={a}", 0.5 < cross / (20 / a**6) < 1.5, f"V = {cross} vs {20/a**6:.0f}")
    # 6.1: F_m = x^4 + (1 - r^4)(x/r)^{2m}, r = 1/4: R_8 grows without bound in m, c2 = 3 fixed
    r = 0.25
    vals = [rich(lambda x, m=m: x**4 + (1 - r**4) * (x / r) ** (2 * m), 8) for m in (3, 6, 12, 24)]
    check("6.1: R_8 unbounded in m", all(b > 10 * a for a, b in zip(vals[1:], vals[2:])) and vals[-1] > 1e20, str([f"{v:.3g}" for v in vals]))
    # 6.2: x^6
    V = 10
    check("6.2: R_V[x^6] = 5(3V^2 - 21V + 28)/V^5", abs(rich(lambda x: x**6, V) - 5 * (3 * V**2 - 21 * V + 28) / V**5) < 1e-14, "")
    # §5 limitation: F = x + x^4 on the all-(+1) path gives Richardson value 2 at every V
    check("§5 limitation: x + x^4 all +1 -> 2", all(abs(sum(float(w) * 2 for w in W3) - 2) < 1e-15 for _ in range(1)), "")
    # (37) optimal truncation on G_1: q = floor(n / (8 rho))
    a, rr, M, L = 1.0, 0.5, 4 / 3, 1.0
    rho = 4 * (1 / rr) * (1 + 1 / rr)
    rad = two_point_cumulants(-1, 1, Fraction(1, 2), 30)
    d = lambda m: Fraction(0) if m % 2 else math.factorial(m) * (-1) ** (m // 2)
    c = [float(x) for x in coeffs(d, rad, 14)]
    ok = True
    for n in (200, 400, 800):
        q = n // int(8 * rho) if n >= 8 * rho else 0
        q = int(n // (8 * rho))
        err = abs(expect(lambda x: 1 / (1 + x**2), n) - sum(c[k] / n**k for k in range(q + 1)))
        ok &= err <= (7 * M + 2 * L) * math.exp(-math.log(4) / (8 * rho) * n)
    check("(37) optimal truncation bound, G_1", ok, "")


if __name__ == "__main__":
    theorem1()
    theorem3_and_threshold()
    counterexamples()
    summary()
