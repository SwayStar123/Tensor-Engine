import numpy as np
from numpy.polynomial.hermite_e import hermegauss
sig = lambda z: 1/(1+np.exp(-z)); psi = lambda z: z*sig(z); dpsi = lambda z: sig(z)*(1+z*(1-sig(z)))
q, s2, y = 1.0, 1.0, 1.0
xg, wg = hermegauss(160); wg = wg/wg.sum()
G = np.sqrt(s2)*xg[:,None]; V = xg[None,:]; Wt = wg[:,None]*wg[None,:]
E = lambda A: float((A*Wt).sum())
def run(t, K):
    h, v = G+0*V, V+0*G; ms=[]
    for k in range(K):
        ms.append(E(h)); chi = E(v*psi(h)) - y
        h, v = h - t*q*chi*dpsi(h)*v, v - t*chi*psi(h)
    ms.append(E(h)); return ms
for t in [0.1, 0.05, 0.025]:
    ms = run(t, 4)
    print(t, ['%.4f' % (m/t**2) for m in ms])
print('binom(k,2)*0.45416:', [0, 0, 0.45416, 3*0.45416, 6*0.45416])
