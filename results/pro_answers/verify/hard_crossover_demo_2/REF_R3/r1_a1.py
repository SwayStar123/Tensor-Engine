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
    if L is None:
        w, U = np.linalg.eigh(G); L = U*np.sqrt(np.maximum(w, 0))
    r = []
    for _ in range(n//50000):
        d = rng.standard_normal((50000, len(G))) @ L.T
        Sd = d @ S
        r.append(((Sd*Sd).sum(1)/(Sd*d).sum(1)))
    r = np.concatenate(r)
    return r.mean(), r.std()/math.sqrt(len(r))
def rpsd(K, r):
    X = rng.standard_normal((K, r)) * rng.exponential(1, r)
    return X@X.T
for (K, rs, rg) in [(10,1,10),(10,2,10),(10,2,3),(8,5,8),(12,12,4),(15,3,15),(6,1,2)]:
    S, G = rpsd(K, rs), rpsd(K, rg)
    v, e = exact(S, G); m, se = mc(S, G)
    print(f"K={K} rank S={rs} rank G={rg}: integral {v:.6f} (quad err {e:.1e})  MC {m:.6f} +- {se:.6f}  z {(v-m)/se:+.2f}")
# rank-1 closed form: ratio is constant = lambda(S)
v = rng.standard_normal(7); S = 2.5*np.outer(v, v)/ (v@v); G = rpsd(7, 7)
print("rank-1 S=2.5 vv': integral", exact(S, G)[0], "(must be 2.5)")
# P300 2x2 check: S=[[1,rho],[rho,1]], G=I
S = np.array([[1, .5], [.5, 1]]); print("2x2 rho=1/2 G=I:", exact(S, np.eye(2))[0])
