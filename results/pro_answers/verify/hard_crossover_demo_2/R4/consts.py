"""Closed constants of the leading-order joint row (Gauss-Hermite quadrature over the pre-activations' law):
SwiGLU g = silu(a) b with a, b ~ N(0, 1/3) (torch-default U(-1/sqrt(fan), 1/sqrt(fan)) rows on a unit-rms input)."""
import math
import numpy as np
C = 2 / math.pi
x, w = np.polynomial.hermite_e.hermegauss(200)
w = w / w.sum()
a = x * math.sqrt(1 / 3)
sig = 1 / (1 + np.exp(-a))
silu, dsilu = a * sig, sig + a * sig * (1 - sig)
E_silu2, E_dsilu2 = float(w @ silu**2), float(w @ dsilu**2)
E_silu4, E_dsilu4 = float(w @ silu**4), float(w @ dsilu**4)
s2 = E_silu2 / 3                       # mean square of w2's input
R = 11 / 4                             # hidden / width
kap_w2 = R * math.sqrt(C * s2)                     # coherent stream amplitude per unit (base lr x nu), x D/|D|
kap_w1 = math.sqrt(C * R * (E_dsilu2 / 3) / 3)     # gamma = silu'(a) b
kap_w3 = math.sqrt(C * R * E_silu2 / 3)            # gamma = silu(a)
K_mlp = kap_w1 + kap_w3 + kap_w2
if __name__ == "__main__":
    print(f"E silu^2 {E_silu2:.5f}  E silu'^2 {E_dsilu2:.5f}  s2 {s2:.5f}")
    print(f"kappa w2 {kap_w2:.4f}  w1 {kap_w1:.4f}  w3 {kap_w3:.4f}  per block {K_mlp:.4f}  four blocks {4*K_mlp:.4f}")
    print(f"kurtosis-type ratios: E g1^4/(E g1^2)^2 = {3*E_dsilu4/E_dsilu2**2:.3f} (w1), E silu^4/(E silu^2)^2 = {E_silu4/E_silu2**2:.3f} (w3)")
