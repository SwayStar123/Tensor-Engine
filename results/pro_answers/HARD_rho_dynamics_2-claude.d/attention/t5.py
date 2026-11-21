import time, numpy as np
from ode import limit
t0 = time.time()
mp = dict(s1=1.2, s2=1.3, eta1=0.5, eta2=0.7)
ap = dict(sV=1.1, sO=0.9, etaV=0.4, etaO=0.5)
ex = lambda S, r: r + (1 - r) * np.eye(S)
print("== ODE limit, MLP-only, S=2, rho_c=.3: rho_1(c0), c0*rho_1, E sgn X, final omega")
for chi in ((1.0, 1.0), (1.0, -1.0)):
    for c0 in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0):
        rho, C, om, es = limit('m', c0, ex(2, .3), chi, mp, full=True)
        print(f"chi={chi} c0={c0}: rho {rho:.5f}  c0*rho {c0 * rho:.4f}  E sgn X {es:+.3f}  omega(1) {np.round(om, 4).tolist()}  int be {np.round(C[:, 1], 4).tolist()}", flush=True)
print("== ODE limit, S=4, rho_c=.3: unit = attention+MLP ('am'), MLP-only, attention-only")
par = dict(mp, **ap)
for chi in ((1.0, 1.0, 1.0, 1.0), (1.0, -0.5, 2.0, 1.0), (1.0, -1.0, 1.0, -1.0)):
    for kind in ('am', 'm', 'a'):
        print(f"chi={chi} {kind}: " + "  ".join(f"c0={c0}: {limit(kind, c0, ex(4, .3), chi, par):.5f}" for c0 in (1.5, 6.0, 24.0, 96.0, 768.0)), flush=True)
print("time", time.time() - t0)
