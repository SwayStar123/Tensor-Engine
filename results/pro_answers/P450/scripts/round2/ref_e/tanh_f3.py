"""Independent tanh E[H^3] for D2 by 3-D Gauss-Hermite quadrature (h, and whitened (g, g'))."""
import numpy as np
from scipy import integrate
x, w = np.polynomial.hermite_e.hermegauss(120)
w = w / w.sum()
t1 = lambda v: 1 - np.tanh(v)**2
for s in (0.5, 1.0, 2.0):
    E = lambda f: np.sum(w * f(s * x))
    K = np.array([[E(lambda v: np.tanh(v)**2), E(lambda v: v * np.tanh(v))], [E(lambda v: v * np.tanh(v)), s * s]])
    L = np.linalg.cholesky(K)
    Y, Z = np.meshgrid(x, x, indexing='ij')
    WY = np.outer(w, w)
    g, gp = L[0, 0] * Y, L[1, 0] * Y + L[1, 1] * Z
    tot = sum(wh * np.sum(WY * (g * gp - gp**2 * t1(s * xh))**3) for xh, wh in zip(x, w))
    print(f's={s}: E[H^3] = {tot:+.5f}')
