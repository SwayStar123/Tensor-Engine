"""Independent quadrature (scipy.integrate.quad) of the kappa constants; a ~ N(0, 1/3) (std 1/sqrt(3 fan_in) rows, unit-rms input)."""
import math
from scipy.integrate import quad
c, R = 2 / math.pi, 11 / 4
s = math.sqrt(1 / 3)
phi = lambda x: math.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
silu = lambda a: a / (1 + math.exp(-a))
dsilu = lambda a: (1 / (1 + math.exp(-a))) * (1 + a * (1 - 1 / (1 + math.exp(-a))))
E = lambda f: quad(lambda a: f(a) * phi(a), -12, 12, epsabs=1e-14, epsrel=1e-13)[0]
Es2, Ed2 = E(lambda a: silu(a) ** 2), E(lambda a: dsilu(a) ** 2)
Es1 = E(silu)
s2 = Es2 / 3
k2 = R * math.sqrt(c * s2)
k1 = math.sqrt(c * R * Ed2 / 9)
k3 = math.sqrt(c * R * Es2 / 3)
print(f"E silu {Es1:.6f}  E silu^2 {Es2:.6f}  E silu'^2 {Ed2:.6f}  s2 {s2:.6f}")
print(f"kappa_w2 {k2:.5f} (claimed 0.4001)  kappa_w1 {k1:.5f} (0.2468)  kappa_w3 {k3:.5f} (0.2413)  per block {k1+k2+k3:.5f}  x4 {4*(k1+k2+k3):.4f} (3.553)")
# w2's input g = silu(a) b: per-unit mean over units given a position is E silu(a) E b = 0; Bussgang row gain for w2 rows
# E|G|/sd for G = sum_j d_j g_j with heavy-tailed g: Gaussian only as m -> inf; kurtosis of g:
Es4 = E(lambda a: silu(a) ** 4)
print(f"kurtosis of g = silu(a) b: E g^4/(E g^2)^2 = {Es4*3/Es2**2:.3f} (Gaussian 3)")
