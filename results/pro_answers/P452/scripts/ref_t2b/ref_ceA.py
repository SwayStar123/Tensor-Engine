"""Referee check of CE-A (T2b §2.7): x' = zeta x^2 + n^-3, x(0) = 1/n.
(1) symbolic asymptotics of the zeta = 1 closed form for general eps0; (2) quadrature check of the closed form;
(3) unit Euler lag T_E - T_ODE against ln n; (4) zeta = -1 Euler fixed point; (5) zeta = 0 exact."""
import sympy as sp
import mpmath as mp
from fractions import Fraction

n, e = sp.symbols('n epsilon0', positive=True)
h = sp.symbols('h', positive=True)  # h = n^{-1/2}
# T = n^{3/2}[atan(e n^{3/2}) - atan(n^{1/2})], expand with atan(z) = pi/2 - atan(1/z)
T = h**-3 * (sp.atan(h) - sp.atan(h**3 / e))  # = n^{3/2}[atan(n^-1/2) - atan(1/(e n^{3/2}))]
ser = sp.series(T, h, 0, 4).removeO()
print("T(n) series in h = n^-1/2:", sp.simplify(sp.expand(ser)))
print("  => T = n - (1/eps0 + 1/3) + n^-1/5 + ...")

mp.mp.dps = 40
for eps0 in [mp.mpf('0.5'), mp.mpf('0.3')]:
    for N in [10**2, 10**4]:
        N = mp.mpf(N)
        a = N**-1.5
        closed = N**1.5 * (mp.atan(eps0 / a) - mp.atan((1 / N) / a))
        quad = mp.quad(lambda x: 1 / (x * x + a * a), [1 / N, 2 / N, 10 / N, eps0])
        print(f"eps0={eps0} n={int(N)}: closed={mp.nstr(closed, 15)} quad={mp.nstr(quad, 15)} "
              f"T-n={mp.nstr(closed - N, 8)} pred={mp.nstr(-(1 / eps0 + mp.mpf(1) / 3) + 1 / (5 * N), 8)}")


def euler(N, zeta, kmax=10**8):
    x, k, f = 1.0 / N, 0, float(N) ** -3
    while x < 0.5 and k < kmax:
        x = x + zeta * x * x + f
        k += 1
    return k, x


import math
for N in [10**2, 10**3, 10**4, 10**5, 10**6]:
    k, _ = euler(N, 1)
    TO = float(mp.mpf(N)**1.5 * (mp.atan(0.5 * mp.mpf(N)**1.5) - mp.atan(mp.mpf(N)**0.5)))
    print(f"Euler zeta=1 n={N}: T_E={k} T_E-T_ODE={k - TO:.4f}  minus ln n: {k - TO - math.log(N):.4f}")
for N in [10**2, 10**3]:
    k, x = euler(N, -1, kmax=2 * 10**6)
    print(f"Euler zeta=-1 n={N}: x*n^1.5 after {k} steps = {x * N**1.5:.8f}")
for N in [10, 20, 30]:
    x, k = Fraction(1, N), 0
    while x < Fraction(1, 2):
        x += Fraction(1, N**3)
        k += 1
    import math as m
    print(f"Euler zeta=0 n={N}: T={k} ceil formula={m.ceil((Fraction(1,2)-Fraction(1,N))*N**3)}")
