import time, numpy as np
from math import sqrt, pi
from rec import rec, closed, bounds, loop
t0 = time.time()
sV, sO, q0 = 1.1, 0.9, 1.0
print("== convergence of the exact recursion to the closed form (c = c0/L)")
for (c0, rb0, eV, eO) in ((1.5, .475, .3636, .5556), (6.0, .475, .3636, .5556), (20.0, .1, 1.0, 1.0)):
    A = c0 ** 2 * (sV * sO) ** 2 / q0
    cl = closed(A, rb0, eV, eO)
    print(f"c0={c0} rb={rb0} e=({eV},{eO}) closed {cl:.6f}: " + "  ".join(
        f"L={L}: {rec(L, c0 / L, rb0, sV, sO, eV, eO, q0):.6f}" for L in (64, 256, 1024, 4096, 16384)), flush=True)
print("== Theorem A2.1 bounds: lower <= rho_1 <= upper on a grid; shape x*rho at large x (y small)")
bad = 0; cnt = 0; worst_lo = 1e9; worst_hi = 1e9
for L in (2, 3, 8, 32, 128, 512):
    for x in (0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 100, 300, 1000):
        for rb0 in (1.0, 0.475, 0.05):
            for (eV, eO) in ((.05, .05), (.3636, .5556), (0, .5), (.5, 0), (2, 2), (8, 1)):
                c = x * sqrt(q0) / (L * sV * sO)
                rho = rec(L, c, rb0, sV, sO, eV, eO, q0)
                lo, hi, _, y = bounds(L, c, rb0, sV, sO, eV, eO, q0)
                cnt += 1
                if not (lo <= rho * (1 + 1e-12) and rho <= hi * (1 + 1e-12)): bad += 1; print("VIOLATION", L, x, rb0, eV, eO, lo, rho, hi)
                worst_lo = min(worst_lo, rho / lo if lo > 0 else 1e9); worst_hi = min(worst_hi, hi / rho)
print(f"grid points {cnt}, violations {bad}; min rho/lower {worst_lo:.3g}; min upper/rho {worst_hi:.3g}")
print("x * rho_1 at L=1024 (y = x^2/L), e=(.3636,.5556), rb=.475: " + "  ".join(
    f"x={x}: {x * rec(1024, x / (1024 * sV * sO), .475, sV, sO, .3636, .5556, q0):.4f}" for x in (1, 3, 10, 30)))
xi = (4 / pi ** 2) * .3636 ** 2 + (8 / pi ** 2) * .3636 * .5556 + (2 / pi) * .5556 ** 2
print("   ODE prediction of lim x*rho (x->inf): 2 sqrt(rb*Xit) =", 2 * sqrt(.475 * xi), " closed-form x*rho at x=10,30,100,1000:",
      [round(x * closed(x * x, .475, .3636, .5556), 4) for x in (10, 30, 100, 1000)])
print("fixed L=64, c large (y not small): rho_1 at c=.1,.3,1,3,10,30: ",
      [round(rec(64, c, .475, sV, sO, .3636, .5556, q0), 5) for c in (.1, .3, 1, 3, 10, 30)])
print("c = L^-1/2 (alpha=1/2): L, rho_1, rho*sqrt(L), makeup2, makeup2/sqrt(L):")
for L in (16, 64, 256, 1024, 4096):
    R = rec(L, L ** -.5, .475, sV, sO, .3636, .5556, q0, full=True)
    print(f"   L={L}: rho {R['rho']:.5f}  rho sqrtL {R['rho'] * sqrt(L):.4f}  makeup2 {R['makeup2']:.3f}  /sqrtL {R['makeup2'] / sqrt(L):.4f}")
print("== law E loop c^2 L J = chat^2: roots, cL, rho, makeup2, monotone g")
for (eV, eO, rb0) in ((.3636, .5556, .475), (.1, .1, .475), (1.0, 1.0, .1)):
    for chat in (0.3, 1.0, 3.0, 10.0):
        out = []
        for L in (4, 16, 64, 256, 1024):
            roots, mono = loop(L, chat, rb0, sV, sO, eV, eO, q0)
            R = rec(L, roots[0], rb0, sV, sO, eV, eO, q0, full=True)
            out.append(f"L={L}: n_roots {len(roots)} mono {mono} cL {roots[0] * L:.3f} rho {R['rho']:.4f} mk2 {R['makeup2']:.3f}")
        print(f"e=({eV},{eO}) rb={rb0} chat={chat}: " + " | ".join(out), flush=True)
print("time", time.time() - t0)
