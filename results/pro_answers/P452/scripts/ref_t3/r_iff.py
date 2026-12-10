"""Referee check: T3 §3 verdict 'lim p_k(t) = 1 iff nu(c_k = 0) = 0'.  The 'only if' direction fails.
Model A (one-hot token, x = E[:,tok], y = x/rms x, f = <R,y>/n, R trained), Adam beta1 = 0, beta2 = 0.999 (eps = 0,
bias-corrected), three equal tokens, labels (+1, -1, +1).  First-order coefficient c_3 = 0 exactly (lambda* = 1 at
beta1 = 0, Prop 2.5), yet at fixed small t the step-2 update does not cancel (|chi_2| = 1 + O(t) > |chi_1|), so
rho_3 = Theta(t^2) != 0: (LA) holds at every small fixed t on this data event.  Sign descent control: R_2 = R_0, rho_3 -> 0.
"""
import numpy as np


def run(n, t, opt, seed, labs=(1.0, -1.0, 1.0), b2=0.999):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = x / np.sqrt(np.mean(x ** 2))
    R = rng.standard_normal(n)
    hist = []
    for m, lab in enumerate(labs[:2], start=1):
        chi = R @ y / n - lab
        g = chi * y
        hist.append(g)
        if opt == "sign":
            U = np.sign(g)
        else:  # Adam beta1 = 0: a = (0,..,1); b_l = (1-b2) b2^(m-l) / (1-b2^m)
            b = np.array([(1 - b2) * b2 ** (m - l) / (1 - b2 ** m) for l in range(1, m + 1)])
            U = g / np.sqrt(sum(bl * h * h for bl, h in zip(b, hist)))
        R = R - t * U
    chi3 = R @ y / n - labs[2]
    dy = chi3 * R
    return (y @ dy / n) / (np.sqrt(np.mean(y ** 2)) * np.sqrt(np.mean(dy ** 2)))


for t in [0.1, 0.2]:
    for opt in ["sign", "adam"]:
        vals = [run(4_000_000, t, opt, s) for s in range(3)]
        print(f"t={t} {opt:4s}: rho_3 = {np.round(vals, 5)} (n = 4e6; CLT noise ~ 5e-4); t^2/pi = {t * t / np.pi:.5f}")
