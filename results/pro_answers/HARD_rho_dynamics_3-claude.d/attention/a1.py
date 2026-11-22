"""A: Theorem A2.2(b) with the referee's fix (y = x^2/L). Every law-E root has x := c L gamma/sqrt(q0) <= X_+(c_hat),
uniformly in L >= 2, where X_+ solves x^2 Phi(x) = 2 yhat and Phi is the L-free lower envelope of phi_- on
{y <= yhat, L >= x^2/yhat}. Checks: Phi <= phi_- <= rho_1 at every root; x <= X_+; the unfixed infimum fails at L = 2."""
import numpy as np
from math import sqrt, pi, exp
from rec import rec, bounds, loop
K2 = sqrt(2 / pi)
def consts(eV, eO):
    abar = (2 / pi) * eV + K2 * eO; xim = (2 / pi) ** 2 * (eV + eO) ** 2
    Cn = 1 + (1 + (2 / pi) * eV) ** 2 + (2 / pi) * (1 - 2 / pi) * eV ** 2
    return abar, xim, Cn, Cn + (1 + abar) ** 2
def Phi(x, yh, rb, eV, eO):
    abar, xim, Cn, Cd = consts(eV, eO); G = 1 + yh * exp(yh)
    return xim * exp(-yh / 2) * rb / (Cd * min(exp(yh), 1 + yh / rb) * (1 + yh * Cn + G * G * abar * abar * (2 * x * sqrt(rb) * exp(.75 * yh) / sqrt(xim) + yh)))
def Xplus(yh, rb, eV, eO):
    lo, hi = 1e-9, 1e12
    for _ in range(200):
        mid = sqrt(lo * hi)
        lo, hi = (mid, hi) if mid * mid * Phi(mid, yh, rb, eV, eO) < 2 * yh else (lo, mid)
    return hi
sV, sO, q0 = 1.1, .9, 1.0; g = sV * sO
worst = np.inf; nroot = 0
for rb, eV, eO in ((.475, .3636, .5556), (.05, .1, .1), (.475, 0.0, .5)):
    for chat in (1, 3, 10):
        yh = chat * chat * g * g / q0; X = Xplus(yh, rb, eV, eO)
        xs, fl = [], []
        for L in (2, 3, 4, 16, 64, 256, 1024):
            roots, mono = loop(L, chat, rb, sV, sO, eV, eO, q0)
            for c in roots:
                nroot += 1
                lower, upper, x, y = bounds(L, c, rb, sV, sO, eV, eO, q0)
                r = rec(L, c, rb, sV, sO, eV, eO, q0)
                assert y <= yh * (1 + 1e-9) and chat * g / sqrt(q0) <= x * (1 + 1e-9) <= X, (L, chat, x, X)
                assert Phi(x, yh, rb, eV, eO) <= lower * (1 + 1e-12) <= r, (L, chat)
                worst = min(worst, r / Phi(X, yh, rb, eV, eO)); xs.append(x / g); fl.append(r)
        print(f"rb={rb} e=({eV},{eO}) c_hat={chat}: X_+/gamma = {X/g:.4g}; roots c L over L=2..1024: {np.round(xs,2).tolist()}; "
              f"trajectory floor Phi(X_+) = {Phi(X, yh, rb, eV, eO):.2e}; rho_1 at the roots: min {min(fl):.4f}")
print(f"{nroot} roots, all inside [c_hat, X_+]; min rho_1 / Phi(X_+) = {worst:.1f}")
# Phi is a lower envelope of phi_- on the constraint set (random check)
rng = np.random.default_rng(0); bad = 0
for _ in range(20000):
    rb, eV, eO = rng.uniform(.02, 1), rng.uniform(0, 3), rng.uniform(.01, 3)
    yh = 10 ** rng.uniform(-2, 1); L = int(2 + 10 ** rng.uniform(0, 3)); y = yh * rng.uniform(0, 1); x = sqrt(y * L)
    c = x * sqrt(q0) / (L * g)
    bad += Phi(x, yh, rb, eV, eO) > bounds(L, c, rb, sV, sO, eV, eO, q0)[0] * (1 + 1e-12)
print("Phi <= phi_- on 20000 random points of the constraint set: violations", bad)
print("the unfixed infimum (L = 2, x free, y -> 0): x^2 phi_-(x) stays bounded, so it bounds nothing:")
rb, eV, eO = .475, .3636, .5556
for x in (1e1, 1e2, 1e3, 1e4):
    L = 2; c = x * sqrt(q0) / (L * g)
    abar, xim, Cn, Cd = consts(eV, eO)
    kp = sqrt(rb); Wp2 = min(kp * kp, 2 * kp / (x * sqrt(xim)) + kp * kp / L)       # y = 0 constants at L = 2
    print(f"   x={x:g}: x^2 phi_- = {x * x * xim * rb / (Cd * (1 + x * x * abar * abar * Wp2)):.4f}")
