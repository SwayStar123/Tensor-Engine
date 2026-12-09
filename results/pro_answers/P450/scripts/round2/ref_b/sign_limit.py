"""Closed-form TP limit of the sign-trained Model A (Lemma R population rows): chi = -1, a = sqrt(k2) e2,
sa = -sign(e2), Wsa = -(sqrt(2/pi)/sqrt(k2)) dh + e3, g = e1 + eta K v phi'(e1) - eta e3, K = 1 + sqrt(2/pi)/sqrt(k2)."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
phi, dphi = np.tanh, lambda x: 1 / np.cosh(x) ** 2
eta = 0.7
for N in (80, 120):
    xg, wg = hermegauss(N); wg = wg / wg.sum()
    k2 = (wg * dphi(xg) ** 2).sum()
    K = 1 + np.sqrt(2 / np.pi) / np.sqrt(k2)
    V, E1, E3 = np.meshgrid(xg, xg, xg, indexing='ij')
    W = wg[:, None, None] * wg[None, :, None] * wg[None, None, :]
    print('N=%d K=%.6f f1lim(sign) = %.7f' % (N, K, (W * (V + eta * phi(E1)) * phi(E1 + eta * K * V * dphi(E1) - eta * E3)).sum()))
