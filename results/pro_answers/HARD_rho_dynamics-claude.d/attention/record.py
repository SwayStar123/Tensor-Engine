import numpy as np
from math import sqrt, pi, log
from mlp import recursion, ode, block
s1, s2, q0 = 1.2, 1.3, 1.0
print("A1/A2 scan: rho_1(L, c) over c (eta=(.5,.7)); explicit bound c1 =", end=" ")
e1, e2 = .5 / s1, .7 / s2
c1 = sqrt(2) * e2 ** 2 / (12 * pi ** 2 * (1 + (1 + e1 / sqrt(pi)) ** 2) * (1 + (1 + e2 / sqrt(2)) ** 2))
print(f"{c1:.2e}")
for L in (2, 8, 32):
    print(f"  L={L}: " + "  ".join(f"c={c:g}: {recursion(L, c, s1, s2, .5, .7, q0)['rho']:.4f}" for c in (1e-3, .03, .1, .3, 1, 3, 10, 100)))
print("  eta=(.05,.05): c1 = %.2e" % (sqrt(2) * (.05 / s2) ** 2 / (12 * pi ** 2 * (1 + (1 + .05 / s1 / sqrt(pi)) ** 2) * (1 + (1 + .05 / s2 / sqrt(2)) ** 2))),
      " L=32: " + "  ".join(f"c={c:g}: {recursion(32, c, s1, s2, .05, .05, q0)['rho']:.5f}" for c in (1e-3, .1, 1, 10, 100)))
print("  makeup^2 = c^2 Q/q0 at c = c0 L^-1/2 (c0=1, eta=(.5,.7)):", [(L, round((lambda R: (1 / L) * L * R['d2'] * (1 + (L - 1) * R['rho']))(recursion(L, 1 / sqrt(L), s1, s2, .5, .7, q0)), 3)) for L in (4, 16, 64, 256)])

def cusp(c0, e1, e2, m=400):
    N = K = den = 0.0
    kaps = []
    for i in range(m):
        X = N * N + 2 * e2 * N * K * sqrt(2 / pi) + e2 * e2 * K * K
        om = 1 / sqrt(1 + c0 * c0 * X / q0)
        nb, kp, hat, _ = block(om, 0.0, e1 * sqrt(2 / pi) * om, s1, s2)
        kaps.append(kp)
        den += (hat + nb * nb + 2 * e2 * nb * kp * sqrt(2 / pi) + e2 * e2 * kp * kp) / m
        N, K = N + nb / m, K + kp / m
    k = np.array(kaps)
    t = (np.arange(m) + .5) / m
    I = (k[:, None] * k[None, :] * np.sqrt(np.abs(t[:, None] - t[None, :]))).mean()
    return (2 / pi) * c0 * s1 * s2 / sqrt(2 * q0) * e2 * e2 * I / den
print("\nA4 cusp coefficient C in rho(L) = rho(inf) - C L^-1/2 + O(1/L):")
for (c0, a, b, obs) in ((2.0, .5, .7, "(-0.0385, -0.0410, -0.0427) at L = 1024, 2048, 4096"), (0.5, .5, .7, "(-0.0128, -0.0130, -0.0132)"), (2.0, .1, .1, "(-0.0008, -0.0009, -0.0011)")):
    print(f"  c0={c0} eta=({a},{b}): predicted C = {cusp(c0, a, b):.4f}; recursion (rho(L)-rho(inf)) sqrt(L) = {obs}")

def lawE(L, chat, e1, e2):
    rho = 0.1
    for _ in range(80):
        c = chat / sqrt(L * (1 + (L - 1) * rho))
        new = recursion(L, c, s1, s2, e1, e2, q0)["rho"]
        if abs(new - rho) < 1e-9: break
        rho = 0.5 * rho + 0.5 * new
    return rho, c
print("\nA4 law E, c = chat/sqrt(L J), J = 1 + (L-1) rho_1(L, c) self-consistent: rho_1(L) and local drift g_loc = -dln rho/dln L")
Ls = (4, 8, 16, 32, 64)
for (a, b) in ((.5, .7), (.3, .3), (.2, .2), (.1, .1), (.05, .05)):
    for chat in (0.3, 1.0, 3.0):
        r = [lawE(L, chat, a, b) for L in Ls]
        rr = [x[0] for x in r]
        g = [-log(rr[i + 1] / rr[i]) / log(2) for i in range(len(Ls) - 1)]
        print(f"  eta=({a},{b}) chat={chat}: rho " + " ".join(f"{x:.5f}" for x in rr) + "  cL " + " ".join(f"{x[1]*L:.2f}" for x, L in zip(r, Ls))
              + "  g_loc " + " ".join(f"{x:+.3f}" for x in g) + f"  g(4->32) {-log(rr[3]/rr[0])/log(8):+.3f}", flush=True)
