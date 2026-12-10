"""Referee: CE2 via the one-dimensional representation d(x)/x = int_0^inf r(s) phi(x/s) s^-2 ds, r(s) = q(s) - q(-s),
q(s) = Q0(s, 1) (independent of t4b/adam_mixed.py's nested quadrature). Also Lion's constant at two beta2 values and
the relu atom constant L(+1)."""
import numpy as np
from scipy import integrate, stats
phi = stats.norm.pdf
def weights(b1, b2):
    a1, a2 = b1 * (1 - b1) / (1 - b1 ** 2), (1 - b1) / (1 - b1 ** 2)   # bias-corrected step-2 weights
    w1, w2 = b2 * (1 - b2) / (1 - b2 ** 2), (1 - b2) / (1 - b2 ** 2)
    return a1, a2, w1, w2
b1, b2 = 0.9, 0.999
a1, a2, w1, w2 = weights(b1, b2)
assert np.isclose(a1, b1 / (1 + b1)) and np.isclose(w2, 1 / (1 + b2))
q = lambda s: (a1 * s + a2) / np.sqrt(w1 * s * s + w2)
r = lambda s: q(s) - q(-s)
qp0 = a1 / np.sqrt(w2)
print(f"q'(0) = {qp0:.6f} = beta1 sqrt(1+beta2)/(1+beta1) = {b1*np.sqrt(1+b2)/(1+b1):.6f}; 2 q'(0) phi(0) = {2*qp0*phi(0):.6f}")
def doverx(x):
    f = lambda s: r(s) * phi(x / s) / s ** 2
    return sum(integrate.quad(f, lo, hi, limit=400, epsabs=1e-13)[0] for lo, hi in [(1e-300, x), (x, 1), (1, 1e3), (1e3, np.inf)])
prev = None
for k in range(1, 9):
    x = 10.0 ** -k
    v = doverx(x)
    if prev is not None:
        print(f"x=1e-{k}: d(x)/x = {v:.6f}, increase per ln(1/x) = {(v - prev) / np.log(10):.6f}")
    prev = v
# E[w d(eps a)]/eps with w = a, a ~ N(0,1): compare with t4b's D(eps) values 2.6677 (1e-2), 3.8979 (1e-3)
for eps in [1e-2, 1e-3]:
    D = integrate.quad(lambda a: a * a * doverx(eps * abs(a)) * phi(a), -9, 9, points=[0], limit=200)[0]
    print(f"eps={eps:.0e}: D = {D:.4f}")
for bb2 in (0.999, 0.99):
    print(f"Lion beta=(0.9,{bb2}): 2 phi(0) beta1 (1-beta2)/(1-beta1) = {2*phi(0)*0.9*(1-bb2)/0.1:.5f}")
a = np.sqrt(2 / np.pi)
Emin = (phi(0) - phi(a)) + a * stats.norm.sf(a)
print(f"relu atom: L(+1) = {-(Emin + a/2)/(2*np.sqrt(2*np.pi)):.5f}")
# brute-force check of L(+1) by Monte Carlo over (h1, h2, R) with exact a = sqrt(2/pi)
rng = np.random.default_rng(9)
h1, h2, R = rng.standard_normal((3, 20_000_000))
y = -np.sign(R) * a
L = np.mean(np.where((h1 < 0) & (h2 > 0), R * (np.maximum(h2 + y, 0) - h2), 0.0))
print(f"relu atom MC: L(+1) = {L:.5f}")
