# Item 3: large n fixed sigma (65)-(72): A1, A2 of (69),(70); Q_n expansion (71); bounds (66),(72).
from asym_common import *
import mpmath as mp
from math import comb, exp, log
import time
mp.mp.dps = 40

def A12(sig, l, e, D, n=None):
    v = sig ** 2; a = exp(v); mu = exp(v / 2); m = sum(l) + e; s = len(l)
    h1 = D / mu + sum(a ** x - 1 for x in l)
    h2 = h1 ** 2 + (a - 1) * sum(a ** (2 * x) for x in l)
    A1 = -m * h1 + comb(m + 1, 2) * (a - 1)
    A2 = (comb(m + 1, 2) * (h2 - s * (a - 1)) - comb(m + 2, 3) * (a ** 3 - 3 * a + 2 + 3 * h1 * (a - 1))
          + 3 * comb(m + 3, 4) * (a - 1) ** 2)
    return A1, A2, a, mu

def P0(n, sig, l, e):
    m = sum(l) + e
    return n ** (-m) * exp(sig ** 2 / 2 * (sum(x * x for x in l) - m))

print("== (69),(70): n(M/P0-1) -> A1 ;  n^2(M/P0-1-A1/n) -> A2   [every value certified bound/val<1e-9 via mom()]")
cases = [(0.3, 0, 0, (2,), 0), (0.7, 0, 0, (2,), 0), (1.0, 0, 0, (2,), 0),
         (0.5, 2, 0.5, (2, 1), 1), (0.8, 1, 0, (1,), 2), (1.0, 3, 1.0, (1, 1), 1), (0.6, 1, 2, (3,), 0)]
for (sig, C, B, l, e) in cases:
    D = C + B
    A1, A2, a, mu = A12(sig, l, e, D)
    A1w = A12(sig, l, e, 0)[0]            # control: missing D/mu in h1
    out = []
    for n in [100, 300, 1000, 3000, 10000]:
        M = mom(n, C, B, sig, l, e)
        r = M / P0(n, sig, l, e)
        x1 = n * (r - 1)
        x2 = n * n * (r - 1 - A1 / n)
        out.append(f"n={n}: {x1:.5f}/{x2:.4f}")
    print(f" s={sig} C={C} B={B} l={l} e={e}: A1={A1:.5f} A2={A2:.4f}"+(f" (control A1 without D/mu: {A1w:.5f})" if D else ""))
    print("    n(M/P0-1) / n^2(..-A1/n): " + " | ".join(out))

print("== (71) n Q_n/a = 1 + (3a-2a^2-1)/n + (3a^5-16a^3+21a^2-9a+1)/n^2 + R_n ; n^3 R_n -> const")
for sig in [0.3, 0.7, 1.0]:
    a = exp(sig ** 2); c1 = 3 * a - 2 * a * a - 1; c2 = 3 * a ** 5 - 16 * a ** 3 + 21 * a * a - 9 * a + 1
    print(f" sigma={sig} a={a:.6f} c1={c1:.6f} c2={c2:.6f}")
    for n in [100, 1000, 10000, 100000]:
        t = time.time()
        r = sum_p2(n, sig); assert r.bound <= 1e-9 * r.value
        Q = r.value
        y = n * Q / a
        R = y - 1 - c1 / n - c2 / n ** 2
        R_wrong = y - 1 - c1 / n - (c2 - 1) / n ** 2
        b72 = 155000000 * a ** 27 / n ** 3 + n / a * exp(-n / (8 * a)) + 21 * a * a * exp(-n / (16 * a))
        print(f"   n={n}: (nQ/a-1)*n={n*(y-1):.6f}  n^2(nQ/a-1-c1/n)={n*n*(y-1-c1/n):.5f}  R_n={R:.3e}  n^3 R_n={n**3*R:.4f}  bound(72)={b72:.2e} holds={abs(R)<=b72}  control(c2-1): n^3R={n**3*R_wrong:.2f} [{time.time()-t:.1f}s]")

print("== (66): |M/P0 - P5| <= C(m+5,6) 2^(m+6) E U^6 + [1/P0 + C(m+5,5)] exp(-n/(8a)) ; explicit moments")
def raw_moments_shift(raw, c, K=6):
    # raw moments of (X - c) from raw moments of X
    return [sum(comb(j, i) * raw[i] * (-c) ** (j - i) for i in range(j + 1)) for j in range(K + 1)]
def conv(r1, r2, K=6):
    return [sum(comb(j, i) * r1[i] * r2[j - i] for i in range(j + 1)) for j in range(K + 1)]
def power_conv(r, N, K=6):
    res = [mp.mpf(1)] + [mp.mpf(0)] * K; base = r
    while N:
        if N & 1: res = conv(res, base)
        base = conv(base, base); N >>= 1
    return res
def bound66(n, sig, l, e, D):
    v = mp.mpf(sig) ** 2; a = mp.e ** v; mu = mp.e ** (v / 2); m = sum(l) + e; s = len(l); N = n - s
    rawY = [a ** (mp.mpf(j * (j - 1)) / 2) for j in range(7)]
    TN = power_conv(raw_moments_shift(rawY, 1), N)
    H = [mp.mpf(1)] + [mp.mpf(0)] * 6
    # constant D/mu: raw moments of constant
    const = [(D / mu) ** j for j in range(7)] if D else [mp.mpf(1)] + [mp.mpf(0)] * 6
    H = conv(H, const)
    for x in l:
        rawYs = [a ** (j * x + mp.mpf(j * (j - 1)) / 2) for j in range(7)]
        H = conv(H, raw_moments_shift(rawYs, 1))
    EU = [sum(comb(r, j) * H[j] * TN[r - j] for j in range(r + 1)) / mp.mpf(n) ** r for r in range(7)]
    P5 = sum((-1) ** r * comb(m + r - 1, r) * EU[r] for r in range(6))
    P0v = mp.mpf(n) ** (-m) * mp.e ** (v / 2 * (sum(x * x for x in l) - m))
    bd = comb(m + 5, 6) * 2 ** (m + 6) * EU[6] + (1 / P0v + comb(m + 5, 5)) * mp.e ** (-mp.mpf(n) / (8 * a))
    return float(P5), float(bd), float(P0v), float(EU[6])
for (n, sig, C, B, l, e) in [(1000, 0.3, 2, 0.5, (2, 1), 1), (3000, 0.3, 0, 0, (2,), 0), (10000, 0.5, 1, 0, (1,), 2), (3000, 0.7, 1, 1, (1, 1), 0), (10000, 1.0, 0, 0, (2,), 0), (10000, 0.3, 0, 0, (4,), 0)]:
    D = C + B
    P5, bd, P0v, EU6 = bound66(n, sig, l, e, D)
    M = mom(n, C, B, sig, l, e)
    err = abs(M / P0v - P5)
    A1, A2, a, mu = A12(sig, l, e, D)
    print(f" n={n} s={sig} C={C} B={B} l={l} e={e}: |M/P0-P5|={err:.3e}  bound(66)={bd:.3e}  holds={err<=bd}  [first-two-terms residual |M/P0-1-A1/n-A2/n^2|={abs(M/P0v-1-A1/n-A2/n**2):.2e}]")
