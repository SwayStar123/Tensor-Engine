"""Exact constants for CE1 (SiLU): kappa = (2 eta/pi) E[psi'(Z)^2] phi(g*)/|psi''(g*)| (chi1 -> -1, eta = 1)."""
import numpy as np
from scipy import integrate, optimize, stats

sig = lambda x: 1 / (1 + np.exp(-x))
d1 = lambda x: sig(x) * (1 + x * (1 - sig(x)))
d2 = lambda x: sig(x) * (1 - sig(x)) * (2 + x * (1 - 2 * sig(x)))
g = optimize.brentq(d1, -2, -1)
E = integrate.quad(lambda x: d1(x) ** 2 * stats.norm.pdf(x), -np.inf, np.inf)[0]
kappa = 2 / np.pi * E * stats.norm.pdf(g) / abs(d2(g))
print(f"g* = {g:.6f}, psi''(g*) = {d2(g):.6f}, E psi'(Z)^2 = {E:.6f}, kappa = {kappa:.6f}, kappa ln10 = {kappa*np.log(10):.6f}")
