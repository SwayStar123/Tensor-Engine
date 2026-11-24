"""Gap 1 constants: moments of y = 64/chi2_64, P(chi2_64 < 16), N_J. Interval arithmetic (mpmath.iv, 60 digits)."""
from fractions import Fraction
from mpmath import iv, mp
iv.dps = 60
mp.dps = 60

def Ey(p):  # E[(64/chi2_64)^p] = 32^p Gamma(32-p)/Gamma(32) = prod_{i=1}^p 32/(32-i), exact rational for integer p < 32
    r = Fraction(1)
    for i in range(1, p + 1):
        r *= Fraction(32, 32 - i)
    return r

def ivq(fr):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)

print("E y   =", Ey(1), "=", ivq(Ey(1)))
print("E y^2 =", Ey(2), "=", ivq(Ey(2)))
c1 = iv.sqrt(ivq(Ey(2)))
print("c1 = sqrt(E y^2) in", c1)
best = None
for n in (32, 64):
    for p in range(2, 32):
        c = (n * ivq(Ey(p))) ** (iv.mpf(1) / p)
        if best is None or c.b < best[2].b:
            best = (n, p, c) if n == 64 else best
        if n == 32 and p in (6, 7, 8, 9, 10):
            print(f"n=32 p={p}: (32 E y^p)^(1/p) in", c)
        if n == 64 and p in (6, 7, 8, 9, 10):
            print(f"n=64 p={p}: (64 E y^p)^(1/p) in", c)
print("best n=64:", best[1], best[2])
best32 = min(((p, (32 * ivq(Ey(p))) ** (iv.mpf(1) / p)) for p in range(2, 32)), key=lambda t: t[1].b)
print("best n=32:", best32)

# P(chi2_64 < 16) = P(32, 8) = e^-8 8^32 sum_{n>=0} 8^n / Gamma(33+n); tail after N terms <= term_N * 1/(1-8/(33+N))
x, a = 8, 32
s = Fraction(0)
term = Fraction(1, 1)
for i in range(1, 33):
    term /= i                          # 1/32!
term = term / 1                        # 1/Gamma(33) = 1/32!
N = 60
terms = []
t = term
for n in range(N):
    s += t
    t = t * x / (a + n + 1)
tail_bound = t / (1 - Fraction(x, a + N + 1))   # t = term_N; terms decrease geometrically with ratio <= 8/(33+N)
lo = iv.exp(iv.mpf(-8)) * iv.mpf(8) ** 32 * ivq(s)
hi = iv.exp(iv.mpf(-8)) * iv.mpf(8) ** 32 * ivq(s + tail_bound)
P = iv.mpf([lo.a, hi.b])
print("P(chi2_64<16) in", P)
print("320 * P in", 320 * P)
# cross-check with mpmath non-rigorous
print("mpmath gammainc check:", mp.gammainc(32, 0, 8, regularized=True))

# P(chi2_4096 > 8192) Chernoff: exp(-n/2 (t - ln(1+t))), t = 1
n = 4096
print("Chernoff P(chi2_4096 > 8192) <=", iv.exp(-iv.mpf(n) / 2 * (1 - iv.log(2))))

# N_J: 7 B L / (3 (N-1)) <= 0.05 rho, B = rho (26 + 56 rho)
for name, L in (("ln(2/delta)", iv.log(iv.mpf(2) / (iv.mpf(1e-3) / 2e4))), ("ln(1/delta)", iv.log(iv.mpf(2e4) / iv.mpf(1e-3)))):
    k = 7 * L / (3 * iv.mpf('0.05'))
    print(name, "L in", L, " N_J - 1 >= k (26 + 56 rho), k in", k, " 26k =", 26 * k, " 56k =", 56 * k)
