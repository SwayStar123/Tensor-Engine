"""Limits f1 of Models A and B by Gauss-Hermite quadrature (no Monte Carlo error in the centring)."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
phi, dphi = np.tanh, lambda x: 1 / np.cosh(x) ** 2
xg, wg = hermegauss(80)
wg = wg / wg.sum()
E1d = lambda f: (wg * f(xg)).sum()


def E2d(f):
    a, b = np.meshgrid(xg, xg, indexing='ij')
    return (wg[:, None] * wg[None, :] * f(a, b)).sum()


def E3d(f):
    a, b, c = np.meshgrid(xg, xg, xg, indexing='ij')
    return (wg[:, None, None] * wg[None, :, None] * wg[None, None, :] * f(a, b, c)).sum()


def limit_A(eta, y):
    k2 = E1d(lambda z: dphi(z) ** 2)
    return E3d(lambda v, e1, e3: (v + eta * y * phi(e1)) * phi(e1 + eta * y * (2 * v * dphi(e1) + np.sqrt(k2) * e3)))


def limit_B(eta, y):
    q1 = E1d(lambda u: phi(u) ** 2)
    s = np.sqrt(q1)
    D = E1d(lambda e: dphi(s * e) ** 2)
    x1p = lambda u, e2: phi(u + eta * y * dphi(u) * np.sqrt(D) * e2)
    C = E2d(lambda u, e2: phi(u) * x1p(u, e2))
    X2 = E2d(lambda u, e2: x1p(u, e2) ** 2)
    Dr = E2d(lambda u, e2: np.sqrt(D) * e2 * x1p(u, e2))
    c, s3 = C / q1, np.sqrt(X2 - C ** 2 / q1)
    def f(v, e1, e3):
        h2 = s * e1
        dh2 = v * dphi(h2)
        h2p = c * h2 + (Dr / D) * dh2 + s3 * e3 + eta * y * C * dh2
        return (v + eta * y * phi(h2)) * phi(h2p)
    return E3d(f)


if __name__ == '__main__':
    print('A: %.10f  B: %.10f' % (limit_A(0.7, 1.0), limit_B(0.7, 1.0)))
