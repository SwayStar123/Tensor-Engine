# Lemma E (exact factor), its bound, and the norm.weight eps bounds; plus the engine's bias-corrected first step
import numpy as np, mpmath as mp, torch, sys
from scipy import integrate, special
sys.path.insert(0, "/home/user/Tensor-Engine")
mp.mp.dps = 30
EG = mp.sqrt(2/mp.pi)
r = lambda t: mp.quad(lambda x: 2*mp.npdf(x)*t*x/(x+t), [0, t, mp.inf])/EG
for t in (1e-8, 1e-3, 0.1, 1, 10, 1e3):
    print("r(%g) = %.6e  bound min(1, t sqrt(pi/2)) = %.6e" % (t, r(t), min(1, t*mp.sqrt(mp.pi/2))))
# Monte Carlo of the identity at nontrivial (s, eps, corr), common random numbers
rng = np.random.default_rng(7)
n = 4_000_000
for s, eps, rho, sz in ((0.7, 0.3, 0.6, 1.3), (2.0, 0.05, -0.4, 0.5), (1.0, 1.0, 0.9, 1.0)):
    G, W = rng.standard_normal(n), rng.standard_normal(n)
    g = s*G
    z = sz*(rho*G + np.sqrt(1-rho**2)*W)
    lhs = g/(np.abs(g)+eps)*z
    rhs = (1-float(r(eps/s)))*np.sign(g)*z
    d = lhs - rhs
    print("s=%g eps=%g corr=%g: E[psi z]=%.5f, (1-r)E[sign z]=%.5f, diff %.2e +- %.1e" % (s, eps, rho, lhs.mean(), rhs.mean(), d.mean(), d.std()/np.sqrt(n)))
# engine: the bias-corrected first step of the damped Adam transform is g/(|g|+eps)
from tensor_engine import calculus
cands = [v for v in vars(calculus).values() if getattr(v, "damped", False) is True and hasattr(v, "moments")]
print("damped transforms found:", [getattr(c, "name", c) for c in cands][:5])
# norm.weight a: E min(1, u/|m|), m~N(0,v), v>=1, u<=1, vs sqrt(2/pi) u (1 + E1(1/2)/2 + ln(1/u))
def emin(u, v):
    a = u/np.sqrt(v)
    return special.erf(a/np.sqrt(2)) + a*special.exp1(a*a/2)/np.sqrt(2*np.pi)
worst = 0
for u in np.logspace(-10, 0, 101):
    for v in np.logspace(0, 6, 61):
        rat = emin(u, v)/(np.sqrt(2/np.pi)*u*(1 + special.exp1(0.5)/2 + np.log(1/u)))
        worst = max(worst, rat)
print("max ratio E min(1,u/|m|) / bound over u in [1e-10,1], v in [1,1e6]: %.4f (claim 0.990); E1(1/2)/2+1 = %.5f" % (worst, 1+special.exp1(0.5)/2))
print("decreasing in v at u=1e-5:", all(np.diff([emin(1e-5, v) for v in np.logspace(0, 6, 61)]) < 0))
# a_norm eps bound value
K = 50304
for eps in (1e-8, 1e-12):
    u = np.sqrt(np.pi/2)*32*16*eps/np.sqrt(1-32/K)
    B = 16*np.sqrt(2/np.pi)/np.sqrt(1-32/K)*u*(1 + 2/np.pi*(1 + special.exp1(0.5)/2 + np.log(1/u)))*0.19236644
    print("eps=%g: u=%.4e  |Delta a_norm| <= %.4e eta * mean kappa (claim 1.49e-4 / 2.4e-8)" % (eps, u, B))
# norm.weight b: relative drop <= 4 E[(1+M^2) min(1, u'/|M G|)]
for eps in (1e-8, 1e-12):
    up = 512*eps/np.sqrt(1-32/K)
    inner = lambda m: emin(up/abs(m), 1.0) if m != 0 else 1.0
    f = lambda m: 2*(1+m*m)*np.exp(-m*m/2)/np.sqrt(2*np.pi)*inner(m)
    pts = [0, up, 1e-6, 1e-4, 1e-2, 1, 10]
    val = sum(integrate.quad(f, a, b, limit=200, epsabs=0, epsrel=1e-10)[0] for a, b in zip(pts[:-1], pts[1:]))
    print("eps=%g: u'=%.4e  4 E[(1+M^2) min(1,u'/|MG|)] = %.4e (claim 1.34e-3 / 3.6e-7)" % (eps, up, 4*val))
    M, G = rng.standard_normal(4_000_000), rng.standard_normal(4_000_000)
    mc = 4*((1+M**2)*np.minimum(1, up/np.abs(M*G)))
    print("   MC check %.4e +- %.1e" % (mc.mean(), mc.std()/2000))
