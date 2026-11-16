"""Scalar claims of P91-P93: exact-rational where the answer claims exact rationals, else dense float64 grids.
Every line asserts; a failure is a finding."""
from fractions import Fraction as Fr
import numpy as np
from ns import p, q, dq

a, b, c = Fr(6889, 2000), Fr(-191, 40), Fr(4063, 2000)
A5 = a ** 5


def qr(t):            # exact q and q' at a rational t
    d = Fr(1)
    for _ in range(5):
        d *= a + 3 * b * t * t + 5 * c * t ** 4
        t = a * t + b * t ** 3 + c * t ** 5
    return t, d


def qsr(r):           # (6.10): q(sqrt r) = sqrt r * u5, q'(sqrt r) = v5 for rational r
    u = v = Fr(1)
    for _ in range(5):
        u, v = u * (a + b * r * u * u + c * r * r * u ** 4), v * (a + 3 * b * r * u * u + 5 * c * r * r * u ** 4)
    return u, v


t = np.linspace(-1, 1, 4_000_001)
dqt = dq(t)
print("sup|q'| on [-1,1] =", np.abs(dqt).max(), " A=a^5 =", float(A5))
assert abs(np.abs(dqt).max() - float(A5)) < 1e-9
# q'' and q''' by finite differences of the exact chain-rule q'
h = t[1] - t[0]
d2 = np.gradient(dqt, h)
d3 = np.gradient(d2, h)
print(f"sup|q''| ~ {np.abs(d2).max():.4g}, sup|q'''| ~ {np.abs(d3).max():.4g}")
for name, bound in (("P91 A1", 7776), ("P93 L", 1024)):
    assert np.abs(dqt).max() <= bound, name
for name, bound in (("P91 A2", 88672320), ("P93 q''", 3229952)):
    assert np.abs(d2).max() <= bound, name
for name, bound in (("P91 A3", 795789735840), ("P93 q'''", 8743480064)):
    assert np.abs(d3).max() <= bound, name

# ---- P91 ----
x = np.linspace(0, 1.25, 2_000_001)
assert p(x).min() >= 0 and p(x).max() <= 1.25                       # (1)
assert np.abs(A5 - 480) > 0 and 480 < A5 < 485                       # (4)
assert a + 3 * abs(b) * Fr(25, 16) + 5 * c * Fr(625, 256) == Fr(25920459, 512000) < 51       # (5)
# (18): q(t)+t q'(t) < -1/20 on [0.00688, 0.00726]; dense grid, then exact at the grid's max
I = np.linspace(0.00688, 0.00726, 400_001)
g18 = q(I) + I * dq(I)
print("P91 (18): max of q+tq' on I =", g18.max(), "at", I[g18.argmax()])
assert g18.max() < -1 / 20
# interval table of (18): exact endpoint images
lo, hi = Fr(688, 100000), Fr(726, 100000)
for k in range(5):
    lo, hi = a * lo + b * lo ** 3 + c * lo ** 5, a * hi + b * hi ** 3 + c * hi ** 5
    print(f"  x_{k+1} in [{float(lo):.6f}, {float(hi):.6f}]")
# (19): s+-/r range in I for |x| <= 1/20
kap = Fr(1, 20000)
for xv in (Fr(-1, 20), Fr(0), Fr(1, 20)):
    r = (float(xv) ** 2 + 2 + 20000) ** 0.5
    D = (float(xv) ** 2 + 4) ** 0.5
    for s in ((D + float(xv)) / 2, (D - float(xv)) / 2):
        assert 0.00688 <= s / r <= 0.00726
# (23): 5003*48 < 2^25
assert 5003 * 48 < 2 ** 25
# (47) h'(1/2) = (q(t)/t + q'(t))/2 at t = 1/sqrt2, exactly via (6.10) with r = 1/2
u2, v2 = qsr(Fr(1, 2))
hp = (u2 + v2) / 2
print("P91 (47) h'(1/2) =", float(hp))
assert Fr(-156672, 10 ** 6) < hp < Fr(-156670, 10 ** 6)
# where is h'(u) < 0 ? (sign changes of q(t)+t q'(t) on (0,1])
tt = np.linspace(1e-6, 1, 2_000_001)
s = np.sign(q(tt) + tt * dq(tt))
ch = tt[1:][s[1:] != s[:-1]]
print("sign changes of q+tq' on (0,1]:", len(ch), "first few:", np.round(ch[:8], 6))

# ---- P92 ----
for hh, (bl, bh), (al, ah) in ((2, (1.567105768415, 1.567105768416), (-1.880448006776, -1.880448006775)),
                               (4, (1.530877060908, 1.530877060909), (-5.437566558548, -5.437566558547)),
                               (8, (3.017841086694, 3.017841086695), (-2.067830973450, -2.067830973449))):
    u, v = qsr(Fr(1, hh))
    assert Fr(str(bl)) < u < Fr(str(bh)) and Fr(str(al)) < v < Fr(str(ah)), hh
    print(f"P92 table h={hh}: beta={float(u):.12f} alpha={float(v):.12f}")
u4, v4 = qsr(Fr(1, 4))
c4 = (6 * v4 + 2 * u4) / 8
c8 = (10 * qsr(Fr(1, 8))[1] + 6 * qsr(Fr(1, 8))[0]) / 16
assert Fr("-3.695455653684") < c4 < Fr("-3.695455653683")
assert Fr("-0.160703950896") < c8 < Fr("-0.160703950895")
print("P92 c4 =", float(c4), " c8 =", float(c8), " lambda_perp(4) =", float(c4) * np.sqrt(np.pi) / (2 * np.sqrt(2)))
_, q3 = qsr(Fr(3, 4))
assert Fr("-9.958512588480") < q3 < Fr("-9.958512588479")
# (9.1)-(9.2): |(p^j)'| <= a^j on [-1,1], j = 1..5
xx = np.linspace(-1, 1, 2_000_001)
d = np.ones_like(xx)
y = xx.copy()
for j in range(1, 6):
    d = d * (3.4445 - 3 * 4.775 * y ** 2 + 5 * 2.0315 * y ** 4)
    y = p(y)
    assert np.abs(d).max() <= 3.4445 ** j * (1 + 1e-12), j
# (9.3)-(9.4): K0 and |q'(t)-A| <= A K0 t^2
K0 = 3 * Fr(191, 40) / a * sum(a ** (2 * j) for j in range(5))
assert K0 == Fr(3174254023769537955206187229017213, 35271680000000000000000000000) and K0 < 90000
ratio = (float(A5) - dq(tt)) / (float(A5) * tt ** 2)
print(f"P92 (9.4): max (A-q')/(A t^2) = {ratio.max():.1f} vs K0 = {float(K0):.1f}")
assert ratio.max() <= float(K0)
assert 301 ** 4 - 90000 * 302 ** 2 == 181201
eb = (float(K0) ** .5 + (float(K0) + 4 * float(K0) ** .5) ** .5) / 2
print("P92 (9.7) eps_bar =", eb)
assert abs(eb - 300.9873714356545) < 1e-6
# (9.9) first zero of q'
z = tt[np.argmax(dq(tt) < 0)]
print("P92 (9.9) t* ~", z, " 1/t* =", 1 / z)
assert 0.00411135155 < Fr(41113515535454, 10 ** 16) < 0.00411135156
lo_, hi_ = Fr(411135155, 10 ** 11), Fr(411135156, 10 ** 11)
assert qr(lo_)[1] > 0 > qr(hi_)[1]
# 13.2: g_110(1) at t^2 = 1/24642
u, v = qsr(Fr(1, 24642))
g = (v + u) / (2 * 111)
print("P92 13.2 g_110(1) =", float(g))
assert Fr(-39, 1000) < g < Fr(-38, 1000)

# ---- P93 ----
assert 4 * a * c - b * b == Fr(2594691, 500000)
for v_, bound in ((qr(Fr(1, 2)), (-5.438, -5.437)),):
    assert bound[0] < v_[1] < bound[1] and 2 * v_[0] * 2 > 1.53    # (53): 2q(1/2) is beta_4 = 2 q(1/2)
print("P93 (53) q'(1/2) =", float(qr(Fr(1, 2))[1]), " 2q(1/2) =", float(2 * qr(Fr(1, 2))[0]))
assert 2 * qr(Fr(1, 2))[0] > Fr(153, 100)
xb = np.linspace(-1.203, 1.203, 2_000_001)
assert np.abs(3.4445 - 3 * 4.775 * xb ** 2 + 5 * 2.0315 * xb ** 4).max() <= 4
assert np.abs(-6 * 4.775 * xb + 20 * 2.0315 * xb ** 3).max() <= 37
assert np.abs(-6 * 4.775 + 60 * 2.0315 * xb ** 2).max() <= 148
print("all scalar asserts passed")
