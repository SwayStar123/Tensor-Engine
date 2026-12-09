"""Deterministic leading term c(t)^q mu_q(t) of the q-th moment of g (Prop R), t = sqrt(log n).

mu_k(t) = E relu(U - t)^k (quadrature). s^2 = mu_2.
CE1: c = m_{1+gam} s^(gam-1).  CE2: c = 2 E[|V| h(s|V|)] / s, h(r) = Phi(r^(1/3)) - 1/2, V ~ N(0,1).
"""
import mpmath as mp

mp.mp.dps = 40
phi = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
Phi = lambda x: (1 + mp.erf(x / mp.sqrt(2))) / 2

def mu(k, t):
    return mp.quad(lambda y: y ** k * phi(t + y), [0, 1, 10, mp.inf])

def m_abs(r):
    return 2 ** (mp.mpf(r) / 2) * mp.gamma((mp.mpf(r) + 1) / 2) / mp.sqrt(mp.pi)

gam = mp.mpf(1) / 4
for e in (3, 5, 7, 10, 15, 20, 30):
    t = mp.sqrt(mp.log(mp.mpf(10) ** e))
    s = mp.sqrt(mu(2, t))
    c1 = m_abs(1 + gam) * s ** (gam - 1)
    c2 = 2 * mp.quad(lambda w: w * (Phi((s * w) ** (mp.mpf(1) / 3)) - mp.mpf(1) / 2) * 2 * phi(w), [0, 1, 5, mp.inf]) / s
    row = [f"n=1e{e:<3d} t={float(t):.3f} s={float(s):.3e}",
           f"CE2 c={float(c2):8.3f} c^4mu4={float(c2**4*mu(4,t)):10.4g} c^6mu6={float(c2**6*mu(6,t)):10.4g}",
           f"CE1 c={float(c1):8.3f} c^4mu4={float(c1**4*mu(4,t)):10.4g} c^6mu6={float(c1**6*mu(6,t)):10.4g}"]
    print(" | ".join(row))
