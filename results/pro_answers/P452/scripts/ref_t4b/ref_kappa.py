"""Referee check of CE1 constants (independent of t4b/kappa.py): mpmath root and quadrature for SiLU,
log-lemma slope, and the population drift (sqrt n/log n) M_n / zeta at large n by 2-D quadrature."""
import mpmath as mp
mp.mp.dps = 30
sig = lambda x: 1 / (1 + mp.e ** (-x))
d1 = lambda x: sig(x) * (1 + x * (1 - sig(x)))
d2 = lambda x: mp.diff(d1, x)
phi = lambda x: mp.e ** (-x * x / 2) / mp.sqrt(2 * mp.pi)
g = mp.findroot(d1, -1.3)
E2 = mp.quad(lambda x: d1(x) ** 2 * phi(x), [-mp.inf, g, 0, mp.inf])
c = phi(g) / abs(d2(g))
kappa = 2 / mp.pi * E2 * c
print("g*", mp.nstr(g, 8), "psi''(g*)", mp.nstr(d2(g), 8), "E psi'^2", mp.nstr(E2, 8), "kappa", mp.nstr(kappa, 8))
# log lemma: I(tau) = E[1/sqrt(psi'(Z)^2+tau^2)]; slope vs log(1/tau) should approach 2 phi(g)/|psi''(g)|
I = lambda t: mp.quad(lambda x: phi(x) / mp.sqrt(d1(x) ** 2 + t * t), [-mp.inf, -8, g - 1e-2, g, g + 1e-2, 0, mp.inf])
prev = None
for k in range(2, 9):
    t = mp.mpf(10) ** (-k)
    v = I(t)
    if prev is not None:
        print(f"tau=1e-{k}: I={mp.nstr(v, 8)} slope per ln(1/tau)={mp.nstr((v - prev) / mp.log(10), 8)} target {mp.nstr(2 * c, 8)}")
    prev = v
# population drift (scipy for speed): M(n, zeta) = -(2/pi) chi2 E[psi'(h2)^2 / sqrt(psi'(h1)^2 + chi2^2 psi'(h2)^2)],
# chi1 = -1, eta = 1, h1, h2 iid N(0,1); sqrt(n) M / zeta should decrease by kappa per unit ln n
import numpy as np
from scipy import integrate, stats
fs = lambda x: 1 / (1 + np.exp(-x))
fd1 = lambda x: fs(x) * (1 + x * (1 - fs(x)))
gg = float(g)
def Inum(t):
    f = lambda x: stats.norm.pdf(x) / np.sqrt(fd1(x) ** 2 + t * t)
    return sum(integrate.quad(f, lo, hi, limit=400, epsabs=1e-12, points=[gg] if lo < gg < hi else None)[0]
               for lo, hi in [(-40, -8), (-8, 0), (0, 40)])
def M(n, z):
    c2 = z / np.sqrt(n)
    inner = lambda y: fd1(y) ** 2 * stats.norm.pdf(y) * Inum(abs(c2 * fd1(y)))
    return -(2 / np.pi) * c2 * integrate.quad(inner, -12, 12, points=[gg, 0.0], limit=200)[0]
prev = None
for k in range(3, 13):
    n = 10.0 ** k
    v = M(n, 1.0) * np.sqrt(n)
    extra = "" if prev is None else f"; decrease per ln n = {(prev - v) / np.log(10):.5f} (kappa {float(kappa):.5f})"
    print(f"n=1e{k}: sqrt(n) M/zeta = {v:.5f}; (sqrt n/log n) M/zeta = {v / np.log(n):.5f}{extra}")
    prev = v
