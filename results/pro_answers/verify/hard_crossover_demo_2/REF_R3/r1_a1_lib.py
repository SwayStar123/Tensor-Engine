"""Referee: A1 Laplace identity E[d'S^2d/d'Sd], d~N(0,G), on fresh random PSD pairs incl. rank-1/2 S and singular G."""
import numpy as np, math
from scipy.integrate import quad
rng = np.random.default_rng(12345)
def exact(S, G):
    # own route: t-integral of det(I+2tSG)^(-1/2) tr(S^2 G (I+2tSG)^-1), computed via eig of SG (generalised)
    K = len(S)
    def f(t):
        A = np.eye(K) + 2*t*S@G
        sgn, ld = np.linalg.slogdet(A)
        return math.exp(-0.5*ld) * np.trace(S@S@G@np.linalg.inv(A))
    # substitution t = u/(1-u) on [0,1)
    g = lambda u: f(u/(1-u))/(1-u)**2
    v, err = quad(g, 0, 1, limit=400, epsabs=1e-12, epsrel=1e-10)
    return v, err
def mc(S, G, n=400000):
    L = np.linalg.cholesky(G + 1e-14*np.eye(len(G))) if np.linalg.eigvalsh(G).min() > 1e-10 else None
