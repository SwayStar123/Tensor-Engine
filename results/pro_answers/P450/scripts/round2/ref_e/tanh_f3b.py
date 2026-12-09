"""E[H^3 | h] in closed form by Isserlis (numeric), then adaptive quadrature over h; s = 2 cross-check."""
import numpy as np
from scipy import integrate
t1 = lambda v: 1 - np.tanh(v)**2
def Eh(f, s):
    return integrate.quad(lambda z: f(s * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -12, 12, limit=400, epsabs=1e-13)[0]
x, w = np.polynomial.hermite_e.hermegauss(40)   # exact for the degree-6 polynomial in (Y, Z)
w = w / w.sum()
for s in (1.0, 2.0):
    K = np.array([[Eh(lambda v: np.tanh(v)**2, s), Eh(lambda v: v * np.tanh(v), s)], [0, s * s]])
    K[1, 0] = K[0, 1]
    L = np.linalg.cholesky(K)
    Y, Z = np.meshgrid(x, x, indexing='ij')
    WY = np.outer(w, w)
    g, gp = L[0, 0] * Y, L[1, 0] * Y + L[1, 1] * Z
    m = lambda t: np.sum(WY * (g * gp - gp**2 * t)**3)
    c = np.polyfit([0, 1, 2, 3], [m(t) for t in (0, 1, 2, 3)], 3)   # cubic in t
    val = integrate.quad(lambda z: np.polyval(c, t1(s * z)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -12, 12,
                         limit=400, epsabs=1e-12)[0]
    print(f's={s}: E[H^3] = {val:+.5f}')
