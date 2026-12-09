"""Model A limit f1 by Gauss-Hermite quadrature (3-D: v, e1, e3)."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
phi, dphi = np.tanh, lambda x: 1 / np.cosh(x) ** 2
eta, y = 0.7, 1.0
xg, wg = hermegauss(80); wg = wg / wg.sum()
k2 = (wg * dphi(xg) ** 2).sum()
V, E1, E3 = np.meshgrid(xg, xg, xg, indexing='ij')
W = wg[:, None, None] * wg[None, :, None] * wg[None, None, :]
g = E1 + eta * y * (2 * V * dphi(E1) + np.sqrt(k2) * E3)
print('kappa2=%.10f  f1lim=%.10f' % (k2, (W * (V + eta * y * phi(E1)) * phi(g)).sum()))
