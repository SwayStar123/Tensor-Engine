"""Gap 3a/3d: verified enclosures of a_k^2 (silu Hermite), E silu^2, E silu'^2, E silu''^2, tails, c*.
Trapezoid rule on R with the Trefethen-Weideman (2014, Thm 5.1) strip bound 2M/(exp(2 pi a/h) - 1), a = pi/2,
plus a rigorous truncation tail; every arithmetic step in mpmath.iv (outward-rounded intervals, 60 digits)."""
import sys
from math import comb
from mpmath import iv, mp
iv.dps = 60
mp.dps = 60
M_TERMS = 24
H = iv.mpf(1) / 16          # step (dyadic: nodes exact)
J = 16 * 40                 # nodes |x| <= L = 40
L = iv.mpf(40)
A = iv.pi / 2               # strip half-width; |sigma(z)| <= 1 for |Im z| <= pi/2
SQ2PI = iv.sqrt(2 * iv.pi)

def he_coeffs(k):           # probabilists' Hermite He_k as integer coefficient lists (He_{k+1} = x He_k - k He_{k-1})
    p0, p1 = [1], [0, 1]
    if k == 0:
        return p0
    for n in range(1, k):
        p0, p1 = p1, [0] + p1
        for i, c in enumerate(p0):
            p1[i] -= n * c
    return p1

def abs_moment(i):          # E|X|^i = 2^{i/2} Gamma((i+1)/2) / sqrt(pi)
    return iv.mpf(2) ** (iv.mpf(i) / 2) * iv.gamma(iv.mpf(i + 1) / 2) / iv.sqrt(iv.pi)

def shifted_moment(poly_abs):   # E[ P(|X| + a) ] for P with nonneg coefficients poly_abs
    tot = iv.mpf(0)
    for m, c in enumerate(poly_abs):
        if c:
            tot += c * sum(comb(m, i) * A ** (m - i) * abs_moment(i) for i in range(m + 1))
    return tot

def polymul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i + j] += a * b
    return r

def strip_error(poly_abs):  # 2M/(e^{2 pi a/h} - 1), M <= e^{a^2/2} E[P(|X|+a)]  (|w(x+ib)| <= P(|x|+a) phi(x) e^{b^2/2})
    Mb = iv.exp(A ** 2 / 2) * shifted_moment(poly_abs)
    return 2 * Mb / (iv.exp(2 * iv.pi * A / H) - 1)

def tail_error(poly_abs):   # both tails of h*sum_{|jh|>L} |w(jh)| <= 2 * int_L^inf P(x) phi(x) dx, P decreasing-phi regime
    deg = len(poly_abs) - 1
    assert L.a ** 2 > 2 * deg + 2
    tot = iv.mpf(0)
    for m, c in enumerate(poly_abs):        # int_L^inf x^m phi <= 2 L^{m-1} e^{-L^2/2}/sqrt(2 pi) for L^2 >= 2m
        if c:
            tot += c * 2 * L ** (m - 1) * iv.exp(-L ** 2 / 2) / SQ2PI
    return 2 * tot

nodes = [H * j for j in range(-J, J + 1)]
sig = [1 / (1 + iv.exp(-x)) for x in nodes]
phi = [iv.exp(-x ** 2 / 2) / SQ2PI for x in nodes]
silu = [x * s for x, s in zip(nodes, sig)]
d1 = [s + x * s * (1 - s) for x, s in zip(nodes, sig)]
d2 = [s * (1 - s) * (2 + x * (1 - 2 * s)) for x, s in zip(nodes, sig)]

def enclose(values, poly_abs):
    T = H * sum((v * p for v, p in zip(values, phi)), iv.mpf(0))
    e = strip_error(poly_abs) + tail_error(poly_abs)
    return iv.mpf([(T - e).a, (T + e).b]), e

def width(x):
    return x.b - x.a

out = []
he = [iv.mpf(1)] * len(nodes), [x for x in nodes]
Hk_prev, Hk = [iv.mpf(1)] * len(nodes), list(nodes)
a2 = []
for k in range(M_TERMS):
    if k == 0:
        vals = [iv.mpf(1)] * len(nodes)
    elif k == 1:
        vals = list(nodes)
    else:
        Hk_prev, Hk = Hk, [x * h1 - (k - 1) * h0 for x, h0, h1 in zip(nodes, Hk_prev, Hk)]
        vals = Hk
    absc = [abs(c) for c in he_coeffs(k)]
    I, e = enclose([s * v for s, v in zip(silu, vals)], polymul([0, 1], absc))   # |silu(z)| <= |z|
    fact = iv.mpf(1)
    for i in range(2, k + 1):
        fact *= i
    if k % 2 == 1 and k >= 3:
        sq = iv.mpf(0)   # exact: silu - x/2 is even
        note = "exact 0 (odd k>=3)"
    elif k == 1:
        sq = iv.mpf(1) / 4
        note = "exact 1/4"
    else:
        sq = iv.mpf([0, 0]) + (I * I) / fact
        sq = iv.mpf([max(0, sq.a), sq.b]) if I.a <= 0 <= I.b else sq
        note = ""
    a2.append(sq)
    print(f"k={k:2d} I_k in {iv.nstr(I, 30)}  err_bound={iv.nstr(e, 3)}  a_k^2 in {iv.nstr(sq, 25)} width={mp.nstr(width(sq), 3)} {note}")
    if k == 1:
        print("     (check: quadrature I_1 contains 1/2:", I.a <= 0.5 <= I.b, ")")

Es2, e0 = enclose([s * s for s in silu], [0, 0, 1])
Ed1, e1 = enclose([d * d for d in d1], polymul([1, 1], [1, 1]))          # |silu'| <= 1 + |z|
Ed2, e2 = enclose([d * d for d in d2], polymul([2, 2], [2, 2]))          # |silu''| <= 2 + 2|z|
print("E silu^2   in", iv.nstr(Es2, 30), " err", iv.nstr(e0, 3))
print("E silu'^2  in", iv.nstr(Ed1, 30), " err", iv.nstr(e1, 3))
print("E silu''^2 in", iv.nstr(Ed2, 30), " err", iv.nstr(e2, 3))

for M in (12, 16, 20, 24):
    S = sum(a2[:M], iv.mpf(0))
    tM = Es2 - S
    S1 = sum(((k + 1) * a2[k] for k in range(M)), iv.mpf(0))
    TpM = (Es2 + Ed1) - S1
    print(f"M={M}: t_M <= {mp.nstr(tM.b, 6)} (interval {iv.nstr(tM, 6)});  T'_M = sum_(k>=M)(k+1)a_k^2 <= {mp.nstr(TpM.b, 6)};"
          f"  sum (u_k - l_k) = {mp.nstr(sum(width(x) for x in a2[:M]), 3)}")

cond = Ed2 + 2 * Ed1
print("E silu''^2 + 2 E silu'^2 in", iv.nstr(cond, 20), " (< 1 needed for g''>0 on [-1,0]):", cond.b < 1)

# c* : root of g'(c) = sum_{k<M}(k+1) a_k^2 c^k + R(c), |R(c)| <= |c|^M T'_M, on [-1, 0]
M = M_TERMS
TpM = (Es2 + Ed1) - sum(((k + 1) * a2[k] for k in range(M)), iv.mpf(0))
TpM = iv.mpf([0, TpM.b])
def gprime(c):
    c = iv.mpf(c)
    v = sum(((k + 1) * a2[k] * c ** k for k in range(M)), iv.mpf(0))
    r = abs(c) ** M * TpM
    return iv.mpf([(v - r).a, (v + r).b])
print("g'(-1) in", iv.nstr(gprime(-1), 10), " g'(0) in", iv.nstr(gprime(0), 10))
lo, hi = mp.mpf(-1), mp.mpf(0)
for _ in range(120):
    mid = (lo + hi) / 2
    gm = gprime(mid)
    if gm.b < 0:
        lo = mid
    elif gm.a > 0:
        hi = mid
    else:
        break
print("c* in [", mp.nstr(lo, 30), ",", mp.nstr(hi, 30), "]  certified: g'(lo) <", gprime(lo).b, "<0 ; g'(hi) >", gprime(hi).a, ">0")
# g(c*) enclosure (for interval evaluation of g on boxes straddling c*)
def g_enc(c):
    c = iv.mpf(c)
    v = sum((a2[k] * c ** (k + 1) for k in range(M)), iv.mpf(0))
    tM = iv.mpf([0, (Es2 - sum(a2[:M], iv.mpf(0))).b])
    r = abs(c) ** (M + 1) * tM
    return iv.mpf([(v - r).a, (v + r).b])
cs = iv.mpf([lo, hi])
print("g on c*-interval in", iv.nstr(g_enc(cs), 15), " g(1) = E silu^2 in", iv.nstr(Es2, 15))
