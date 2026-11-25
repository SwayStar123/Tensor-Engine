# Closed-form moments of the norm-only bound Z2_K <= rho^2 R*^4 (a0 + a1 rho) + 16 rho^2 R*^2 (kcalc.md, Theorem 3).
# y = 64 / chi^2_64, E y^p = prod_{i=1..p} 32 / (32 - i) for integer p < 32 (rational); R*^2 = max of n <= 64 such y_t
# (any dependence), so ||R*^2||_m <= (n E y^p)^(1/p) for every integer m <= p < 32. Outward-rounded intervals.
import math
from fractions import Fraction

from mpmath import iv, mp

mp.dps = 40
iv.dps = 40


def Ey(p):
    out = Fraction(1)
    for i in range(1, p + 1):
        out *= Fraction(32, 32 - i)
    return out


def up(x, digits=10):
    """Upper end of an interval, as a decimal string rounded up."""
    return mp.nstr(mp.mpf(x.b) * (1 + mp.mpf(10) ** (-digits)), digits)


def root_bound(n, p):
    """Upper end of (n E y^p)^(1/p)."""
    f = n * Ey(p)
    return (iv.mpf(f.numerator) / iv.mpf(f.denominator)) ** (iv.mpf(1) / p)


if __name__ == "__main__":
    k3 = iv.mpf(2) / 8
    t4 = iv.mpf(63) / 64
    c4 = 13 + 8 * k3 + t4
    box = 31 + 14 * k3 + t4
    a0, a1 = 2 * c4 + box, 4 * c4 + 4 * box
    print("a0 in", a0, " a1 in", a1)
    print("on G (R <= 2): 16 a0 + 64 in", 16 * a0 + 64, " 16 a1 in", 16 * a1)
    best = min(range(4, 32), key=lambda p: root_bound(64, p).b)
    c2 = root_bound(64, best)
    print("argmin_p (64 E y^p)^(1/p), 4 <= p <= 31:", best, " value in", c2)
    for p in (2, 4, 8, 14, 16, 20, 31):
        print(f"  p={p}: (64 E y^p)^(1/p) <= {up(root_bound(64, p))}")
    # ||R*^2||_m <= c2 for m <= best; ||R*^4||_m = ||R*^2||_{2m}^2 <= c2^2 for 2m <= best
    print("||R*^2||_2 <= c2 =", up(c2), "  E R*^4, ||R*^4||_2 <= c2^2 =", up(c2 * c2))
    lin, cub = a0 * c2 * c2 + 16 * c2, a1 * c2 * c2
    print("E Z2_K <= ||Z2_K||_2 <= rho^2 *", up(lin, 8), "+ rho^3 *", up(cub, 8))
    print("moment order: E y^(2m) finite iff 2m < 32; E y^15 * E y^15 vs E y^30:", float(Ey(15))**2, float(Ey(30)))
    print("E (R*^4)^m <= 64 E y^(2m): m=15 ->", mp.nstr(mp.mpf(64) * mp.mpf(Ey(30).numerator) / mp.mpf(Ey(30).denominator), 8))
