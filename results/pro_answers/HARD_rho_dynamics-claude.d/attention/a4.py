import numpy as np
from math import sqrt, pi, log
from mlp import recursion, ode
s1, s2, q0 = 1.2, 1.3, 1.0
def lawE(L, chat, e1, e2):
    """c = chat/sqrt(L J), J = 1+(L-1) rho(L,c): fixed point by iteration."""
    rho = 0.1
    for _ in range(60):
        c = chat / sqrt(L * (1 + (L - 1) * rho))
        new = recursion(L, c, s1, s2, e1, e2, q0)["rho"]
        if abs(new - rho) < 1e-10: break
        rho = 0.5 * rho + 0.5 * new
    return rho, c
for (e1, e2, c0) in ((.5, .7, 2.0), (.5, .7, 0.5), (.1, .1, 2.0), (.2, .2, 1.0)):
    inf = ode(c0, s1, s2, e1, e2, q0)[0]
    print(f"\neta=({e1},{e2}) c0={c0}: ODE rho_inf={inf:.5f}   [c=c0/L]")
    prev = None
    for L in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        R = recursion(L, c0 / L, s1, s2, e1, e2, q0)
        g = "" if prev is None else f" g_loc={-log(R['rho']/prev)/log(2):+.4f}"
        print(f"  L={L:5d} rho={R['rho']:.5f} diff*sqrt(L)={(R['rho']-inf)*sqrt(L):+.4f} f={R['f']:.4f} r_drift={R['r_drift']:.4f}{g}")
        prev = R["rho"]
print("\nLaw E self-consistent, chat fixed (c = chat/sqrt(L J)):")
for (e1, e2, chat) in ((.5, .7, 0.75), (.5, .7, 0.3), (.2, .2, 0.5), (.1, .1, 0.3)):
    prev = None
    print(f" eta=({e1},{e2}) chat={chat}")
    for L in (4, 8, 16, 32, 64, 128, 256):
        rho, c = lawE(L, chat, e1, e2)
        g = "" if prev is None else f" g_loc={-log(rho/prev)/log(2):+.4f}"
        print(f"  L={L:4d} rho={rho:.5f} cL={c*L:.4f} J={1+(L-1)*rho:.3f}{g}")
        prev = rho
