"""Predicted n^{1/4} coefficient a for ce1_power.py: M_n = a n^{1/4} + O(1),
a = (2/pi) sqrt2 I phi(0) E|psi'(Z)|^{3/2} E|zeta|^{1/2},  I = int dv/sqrt(1+v^4), zeta ~ N(0, E psi(Z)^2)."""
import numpy as np
from scipy import integrate, stats, special
pdf = stats.norm.pdf
I = integrate.quad(lambda v: 1 / np.sqrt(1 + v ** 4), -np.inf, np.inf)[0]
E32 = integrate.quad(lambda x: abs(1 - np.cos(x)) ** 1.5 * pdf(x), -np.inf, np.inf)[0]
s2 = integrate.quad(lambda x: (x - np.sin(x)) ** 2 * pdf(x), -np.inf, np.inf)[0]
Ez = np.sqrt(s2) ** 0.5 * 2 ** 0.25 * special.gamma(0.75) / np.sqrt(np.pi)  # E|N(0,s2)|^{1/2}
a = 2 / np.pi * np.sqrt(2) * I * pdf(0) * E32 * Ez
print(f"I = {I:.6f}, E|psi'|^1.5 = {E32:.6f}, E psi^2 = {s2:.6f}, E|zeta|^.5 = {Ez:.6f}, a = {a:.4f}")
