"""B: the alpha = 1 ODE (round 2's ode.py, unchanged) on the referee's counterexamples, and the e1 = 0 trap."""
import sys, numpy as np
from math import sqrt, pi
from ode import limit, G1
par = dict(s1=1.2, s2=1.3, eta1=.5, eta2=.7, sV=1.1, sO=.9, etaV=.4, etaO=.5)
exch = lambda S, r: r + (1 - r) * np.eye(S)
part = sys.argv[1]
def steps(c0): return 400 if c0 <= 64 else 1500
if part == 'a':
    b = float(sys.argv[2])
    for chi, lab in (((1, -b, -b), "sbar = 0, mean chi != 0"), ((2, -1, -1), "mean chi = 0, sbar != 0"), ((1, -1, 0), "sbar = 0, mean chi = 0")):
        for kind in ('m', 'am', 'a'):
            row = []
            for c0 in (1, 4, 16, 64, 256, 1024):
                rho, C, om, sb = limit(kind, c0, exch(3, .3), chi, par, m=steps(c0), M=20_000, full=True)
                row.append(f"{rho:.5f} ({c0 * rho:.3f})")
            print(f"chi={chi} [{lab}; MC sbar {sb:+.3f}] unit '{kind}': rho_1 (c0 rho_1) at c0=1,4,..,1024: " + ", ".join(row), flush=True)
if part == 'b':
    rho0 = exch(2, .3); chi = np.array([1, -.3]); s1 = par['s1']
    rng = np.random.default_rng(1)
    g = rng.standard_normal((1_000_000, 2)); g = np.concatenate([g, -g]); zeta = s1 * g @ np.linalg.cholesky(rho0).T
    sgn = np.sign(np.maximum(zeta, 0) @ chi)
    print(f"chi=(1,-.3), S=2, exch .3: sbar = {sgn.mean():+.4f}")
    print("f_j(omega) := E[sign(X) relu(omega zeta_j + s1 sqrt(1-omega^2) xi)] (the W2 own amplitude / eta2 at eta1 = 0):")
    for om in (0, .2, .4, .5, .6, .7, .8, .9, 1.0):
        sd = s1 * sqrt(max(1 - om * om, 1e-14))
        f = (sgn[:, None] * sd * G1(om * zeta / sd)).mean(0)
        print(f"   omega={om:.1f}: f_1 = {f[0]:+.4f}, f_2 = {f[1]:+.4f}")
    N = par['eta2'] ** 2 * sgn.mean() ** 2 * s1 ** 2 / (2 * pi); I = s1 ** 2 * par['s2'] ** 2 / 2
    print(f"round 2's large-makeup value N/(I+N) = {N/(I+N):.5f}; with only one of two positions escaping (N/2)/(I+N/2) = {N/2/(I+N/2):.5f}")
    for e1 in (0.0, .5):
        p = dict(par, eta1=e1)
        for c0 in (4, 16, 64, 256, 1024):
            rho, C, om, sb = limit('m', c0, rho0, chi, p, m=steps(c0) * (5 if c0 > 256 else 2), M=20_000, full=True)
            print(f"eta1={e1} c0={c0}: rho_1 = {rho:.5f}; int be_j = {np.round(C[:,1],4).tolist()}; c0 * int be_2 = {c0*C[1,1]:+.3f}; omega_j(1) = {np.round(om,4).tolist()}", flush=True)
if part == 'c':                                   # a clearer trap: chi = (1, -.6), eta1 = 0
    rho0 = exch(2, .3); chi = np.array([1, -.6]); s1 = par['s1']
    rng = np.random.default_rng(2)
    g = rng.standard_normal((1_000_000, 2)); g = np.concatenate([g, -g]); zeta = s1 * g @ np.linalg.cholesky(rho0).T
    sgn = np.sign(np.maximum(zeta, 0) @ chi)
    print(f"chi=(1,-.6), S=2, exch .3: sbar = {sgn.mean():+.4f} (se .0007)")
    for om in (0, .2, .4, .5, .6, .7, .8, .9, 1.0):
        sd = s1 * sqrt(max(1 - om * om, 1e-14))
        f = (sgn[:, None] * sd * G1(om * zeta / sd)).mean(0)
        print(f"   omega={om:.1f}: f_1 = {f[0]:+.4f}, f_2 = {f[1]:+.4f}")
    N = par['eta2'] ** 2 * sgn.mean() ** 2 * s1 ** 2 / (2 * pi); I = s1 ** 2 * par['s2'] ** 2 / 2
    print(f"N/(I+N) = {N/(I+N):.5f}; one of two positions escaping: (N/2)/(I+N/2) = {N/2/(I+N/2):.5f}")
    for e1 in (0.0, .5):
        for c0 in (16, 64, 256):
            rho, C, om, sb = limit('m', c0, rho0, chi, dict(par, eta1=e1), m=1500, M=80_000, full=True)
            print(f"eta1={e1} c0={c0}: rho_1 = {rho:.5f}; int al_j = {np.round(C[:,0],4).tolist()}; int be_j = {np.round(C[:,1],4).tolist()}; c0 * int be_2 = {c0*C[1,1]:+.3f}; omega_j(1) = {np.round(om,4).tolist()}", flush=True)
if part == 'a2':                                  # reduced part a (compute budget): the rows not reached by part a
    b = float(sys.argv[2])
    for chi, lab, kinds in (((1, -b, -b), "sbar = 0, mean chi != 0", ('am', 'a')), ((2, -1, -1), "mean chi = 0, sbar != 0", ('m', 'am'))):
        for kind in kinds:
            row = []
            for c0 in (1, 16, 256):
                rho, C, om, sb = limit(kind, c0, exch(3, .3), chi, par, m=400 if c0 < 256 else 1000, M=10_000, full=True)
                row.append(f"{rho:.5f} ({c0 * rho:.3f}; min omega {om.min():.3f}, max {om.max():.3f})")
            print(f"chi={chi} [{lab}; MC sbar {sb:+.3f}] unit '{kind}': rho_1 (c0 rho_1) at c0=1,16,256: " + ", ".join(row), flush=True)
