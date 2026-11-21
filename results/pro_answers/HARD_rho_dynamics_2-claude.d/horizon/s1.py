"""S1: deterministic T = 1 limit recursion (round 1's attention/mlp.py, unmodified). Uniqueness criterion for law E:
M(c) = c^2 L J_L(c) strictly increasing  <=>  d ln J / d ln c > -2.  Also the plain iteration rho -> F(rho):
F'(rho*) = -(L-1) rho/(2J) * d ln rho/d ln c;  |F'| < 1 excludes period-2 cycles.  S5: L* of the rho = 0 rule."""
import sys, numpy as np
from math import sqrt, log, pi
sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/HARD_rho_dynamics-claude.d/attention")
from mlp import recursion, ode
s1, s2, q0 = 1.2, 1.3, 1.0
cs = np.exp(np.linspace(log(1e-3), log(1e2), 47))
print("scan: min/max over c in [1e-3, 1e2] (47 pts) of d ln J/d ln c and d ln rho/d ln c; monotone M?")
for (e1, e2) in ((.05, .05), (.1, .1), (.3, .3), (.4167, .5385), (1.0, 1.0), (3.0, 3.0), (0.5, 0.05), (0.05, 0.5), (3.0, 0.1), (0.1, 3.0)):
    for L in (2, 4, 16, 64):
        rho = np.array([recursion(L, c, s1, s2, e1 * s1, e2 * s2, q0)["rho"] for c in cs])
        J = 1 + (L - 1) * rho
        dJ = np.diff(np.log(J)) / np.diff(np.log(cs)); dr = np.diff(np.log(rho)) / np.diff(np.log(cs))
        M = cs ** 2 * L * J
        Fp = -(L - 1) * rho[:-1] / (2 * J[:-1]) * dr
        print(f"e=({e1},{e2}) L={L}: rho {rho.min():.5f}..{rho.max():.5f}  dlnJ/dlnc in [{dJ.min():+.3f},{dJ.max():+.3f}]  dlnrho/dlnc in [{dr.min():+.3f},{dr.max():+.3f}]"
              f"  F' in [{Fp.min():+.3f},{Fp.max():+.3f}]  M increasing: {bool((np.diff(M) > 0).all())}", flush=True)
print("\ncontinuum (c = c0/L, L = inf): d ln rho/d ln A over A in [1e-3, 1e4]; uniqueness needs > -1")
As = np.exp(np.linspace(log(1e-3), log(1e4), 29))
for (e1, e2) in ((.05, .05), (.3, .3), (.4167, .5385), (1.0, 1.0), (3.0, 3.0), (3.0, 0.1), (0.1, 3.0)):
    r = np.array([ode(sqrt(A * q0) / (s1 * s2), s1, s2, e1 * s1, e2 * s2, q0, m=300)[0] for A in As])
    d = np.diff(np.log(r)) / np.diff(np.log(As))
    print(f"e=({e1},{e2}): rho {r[0]:.5f} -> {r[-1]:.5f}; d ln rho/d ln A in [{d.min():+.4f},{d.max():+.4f}]", flush=True)
print("\nS5: L* of the rho = 0 rule: smallest L with (L-1) rho_1(L; c0 L^-1/2) >= 1 (step-1 makeup^2 doubled); 1 + 1/rho_2 for comparison")
for (e1, e2) in ((.05, .05), (.1, .1), (.2, .2), (.3, .3), (.4167, .5385), (1.0, 1.0)):
    rho2 = (2 / pi ** 2) * (e1 ** 2 + 2 * e1 * e2) + e2 ** 2 / pi
    out = []
    for c0 in (0.3, 1.0, 3.0):
        lo, hi = 2, 2
        f = lambda L: (L - 1) * recursion(L, c0 / sqrt(L), s1, s2, e1 * s1, e2 * s2, q0)["rho"]
        while f(hi) < 1 and hi < 4096: lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if f(mid) >= 1: hi = mid
            else: lo = mid
        out.append(f"c0={c0}: L*={hi} (rho={f(hi)/(hi-1):.5f})")
    print(f"e=({e1},{e2}): 1+1/rho_2 = {1 + 1 / rho2:.1f} | " + " | ".join(out), flush=True)
