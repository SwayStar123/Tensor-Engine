# minimal model: x frozen (q = |x|^2/n), h = W x, f = v.psi(h)/n, SGD on W (lr eta_W) and v (lr eta_v), MSE target y, B=1
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
sig = lambda z: 1/(1+np.exp(-z))
psi  = lambda z: z*sig(z)
dpsi = lambda z: sig(z)*(1+z*(1-sig(z)))
q, s2, y = 1.0, 1.0, 1.0
xg, wg = hermegauss(120); wg = wg/wg.sum()
G = np.sqrt(s2)*xg[:,None]; V = xg[None,:]; Wt = wg[:,None]*wg[None,:]
E = lambda A: float((A*Wt).sum())
def limit(eW, ev):
    chi0 = -y
    h1 = G - eW*q*chi0*dpsi(G)*V; v1 = V - ev*chi0*psi(G)
    f1 = E(v1*psi(h1)); chi1 = f1 - y
    h2 = h1 - eW*q*chi1*dpsi(h1)*v1
    return E(h1), E(h2), np.sqrt(E(h2**2))
A1 = E(G*dpsi(G)**2)/(2*s2); A0 = E(G*psi(G)**2)/(2*s2)
print('A1=E[G psi\'^2]/2s2', A1, ' A0=E[G psi^2]/2s2', A0)
for t in [0.4, 0.2, 0.1, 0.05]:
    m1, m2, r2 = limit(t, t)
    print(f't={t}: m1={m1:.2e} m2={m2:.6e}  m2/t^2={m2/t**2:.5f}  predicted coeff q y^2 (q A1 + A0) = {q*y**2*(q*A1+A0):.5f}')
# finite-n check with an actual matrix network
def finite(n, eW, ev, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal(n); x = np.tanh(U*1.0); x = x/np.sqrt((x@x)/n)*np.sqrt(q)   # frozen features with |x|^2/n = q
    W = rng.standard_normal((n,n))*np.sqrt(s2/n)/np.sqrt(q)  # so h0 ~ N(0, s2)
    v = rng.standard_normal(n)
    ms=[]
    for k in range(3):
        h = W@x; ms.append(h.mean())
        f = v@psi(h)/n; chi = f - y
        dh = v*dpsi(h)
        W = W - eW*chi*np.outer(dh, x)/n * (1/1.0)   # Delta W x = -eW chi dh (x.x/n)
        v = v - ev*chi*psi(h)
    return ms
t=0.4
print('limit', limit(t,t)[:2])
for n in [1000, 4000]:
    r = np.array([finite(n, t, t, s) for s in range(4)])
    print(n, 'm1 mean/sd', r[:,1].mean(), r[:,1].std(), ' m2 mean/sd', r[:,2].mean(), r[:,2].std())
print('--- more seeds, and centred version (subtract m0 fluctuation not needed: report m0 too)')
for n in [2000, 8000]:
    r = np.array([finite(n, t, t, 100+s) for s in range(12)])
    print(n, 'm0', r[:,0].mean().round(4), r[:,0].std().round(4), '| m1', r[:,1].mean().round(4), r[:,1].std().round(4), '| m2', r[:,2].mean().round(4), r[:,2].std().round(4))
