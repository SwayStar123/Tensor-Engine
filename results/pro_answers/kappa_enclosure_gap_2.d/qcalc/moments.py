# Constants of qcalc.md sections 4-5 in outward-rounded interval arithmetic (mpmath.iv, 50 digits); the printed
# values are upper ends.  y = 64/chi^2_64, E y^p = prod_{i=1..p} 32/(32-i) for integer p < 32 (exact rationals).
from fractions import Fraction
from mpmath import iv, mp
iv.dps = 50
mp.dps = 50


def Ey(p):
    out = Fraction(1)
    for i in range(1, p + 1):
        out *= Fraction(32, 32 - i)
    return out


def up(x):
    return float(mp.mpf(x.b) * (1 + mp.mpf(10)**-40))


def ivf(fr):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


D = 64
cb = iv.mpf(1) / iv.sqrt(D)
cf2 = iv.mpf(D - 1) / D
cQQ = (2 + iv.sqrt(cf2))**2
a2 = 20 + 16 * cb + 2 * cf2
a3 = 38 + 40 * cb + 8 * cf2
print("c_QQ = (2 + sqrt(63/64))^2 <= %.6f" % up(cQQ))
print("a2 = 20 + 16/8 + 2*63/64 = %.6f,  a3 = 38 + 40/8 + 8*63/64 = %.6f" % (up(a2), up(a3)))
print("on G (p, R* <= 2): Z2^Q <= rho^2 (c2 + c3 rho), c2 = 16 c_QQ + 16 a2 + 8 <= %.4f, c3 = 16 c_QQ + 16 a3 <= %.4f"
      % (up(16 * cQQ + 16 * a2 + 8), up(16 * cQQ + 16 * a3)))
print("E y^2 =", Ey(2), " E y^4 =", Ey(4))
c1 = iv.sqrt(ivf(Ey(2)))                       # || p_u p_v ||_2 <= (E y^2)^(1/2)
c4 = iv.sqrt(ivf(Ey(4)))                       # || p_u^2 p_v^2 ||_2 <= (E y^4)^(1/2)
best = None
for p in range(2, 32):                         # || max_{t<=64} y_t ||_2 <= (64 E y^p)^(1/p)
    val = (64 * ivf(Ey(p)))**(iv.mpf(1) / p)
    if best is None or val.b < best[1].b:
        best = (p, val)
cmax = best[1]
print("c1 = sqrt(E y^2) <= %.7f, c4 = sqrt(E y^4) <= %.7f, cmax = (64 E y^p)^(1/p) at p = %d <= %.7f"
      % (up(c1), up(c4), best[0], up(cmax)))
m2 = cQQ * c4 + a2 * cmax * c1 + 2 * c1
m3 = cQQ * c4 + a3 * cmax * c1
print("sqrt(E (Z2^Q_uv)^2) <= rho^2 (%.4f + %.4f rho)   [T = 64 key positions]" % (up(m2), up(m3)))
print("moment of order m of the norm-only majorant: finite iff E y^(2m) < oo iff m < 16; e.g.")
for m in (2, 4, 8, 12, 15):
    print("   m = %2d: (E y^(2m))^(1/m) = %.4f   (bound of || p_u^2 p_v^2 ||_m)" % (m, up(ivf(Ey(2 * m))**(iv.mpf(1) / m))))
