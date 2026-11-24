"""Gap 3b/3c constants in mpmath.iv (60 digits)."""
from fractions import Fraction
from mpmath import iv, mp
iv.dps = 60
mp.dps = 60

def Ey(p):
    r = Fraction(1)
    for i in range(1, p + 1):
        r *= Fraction(32, 32 - i)
    return iv.mpf(r.numerator) / iv.mpf(r.denominator)

eps = iv.mpf(2) ** -23
print("eps (float32 machine eps, torch RMSNorm/rms_norm default) =", eps)
cmax = min(((32 * Ey(p)) ** (iv.mpf(1) / p) for p in range(1, 32)), key=lambda c: c.b)
print("E max_{32 positions} y <= ", cmax)
w = 8 * (Ey(1) + cmax)
print("w(eps') <= K eps', K =", w, "; w(2^-23) <=", w * eps)
print("attention widening per sublayer eps + (1+eps) w(eps) <=", eps + (1 + eps) * w * eps)
gamma1 = iv.mpf('0.355775519817352156230794292334') + iv.mpf('0.379482351632829308996280484737')
print("gamma(1) = E silu^2 + E silu'^2 ~", gamma1, " SwiGLU widening gamma(1)*eps <=", (gamma1 + iv.mpf('1e-20')) * eps)

u = iv.mpf(2) ** -53
gam = lambda n: n * u / (1 - n * u)
dC = 64 * gam(65) / (1 - gam(65))
print("||Delta C||_2 <=", dC)
for lam in ('1', '0.5', '0.1', '0.01', '0.001'):
    lam = iv.mpf(lam)
    dL = dC / (iv.sqrt(lam) + iv.sqrt(lam - dC))
    Xi, Xi1 = iv.sqrt(8192), iv.sqrt(512)
    rowL = 1 / iv.sqrt(1 - gam(65))
    dX = Xi1 * dL + Xi * rowL * (26 * u + gam(64) * (1 + 26 * u))
    om = 128 * dX + 14740 * u
    print(f"lambda_min={mp.nstr(lam.a,3)}: ||L-L^||<= {mp.nstr(dL.b,4)}  delta_X <= {mp.nstr(dX.b,4)}  omega <= {mp.nstr(om.b,4)}")
print("14740 u =", 14740 * u)

def lower_tail(a, x, N=80):   # P(a, x) regularized lower incomplete gamma, rigorous series enclosure
    x = Fraction(x)
    t = Fraction(1)
    for i in range(1, a + 1):
        t /= i
    s = Fraction(0)
    for n in range(N):
        s += t
        t = t * x / (a + n + 1)
    tail = t / (1 - x / (a + N + 1))
    f = lambda r: iv.mpf(r.numerator) / iv.mpf(r.denominator)
    pre = iv.exp(-f(x)) * f(x) ** a
    return iv.mpf([(pre * f(s)).a, (pre * f(s + tail)).b])
print("P(chi2_64 < 1/4) <=", lower_tail(32, Fraction(1, 8)).b, " x320:", 320 * lower_tail(32, Fraction(1, 8)).b)
print("Chernoff P(chi2_64 > 512) <=", iv.exp(-32 * (7 - iv.log(8))), " x320:", 320 * iv.exp(-32 * (7 - iv.log(8))))
print("Chernoff P(chi2_4096 > 8192) x5 <=", 5 * iv.exp(-2048 * (1 - iv.log(2))))
