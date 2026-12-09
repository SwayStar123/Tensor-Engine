# Finite-n check of the minimal model with the shipped update formulas (n x n matrix W, frozen x, readout v).
# Statistic: mean_i (h_i(theta_2) - h_i(theta_0)) at the training input.  Compared with limit.m2_exact.
import sys
import numpy as np
from math import sqrt, pi
from limit import m2_exact

ACT = {"relu": (lambda h: np.maximum(h, 0), lambda h: (h > 0) * 1.0),
       "silu": (lambda h: h / (1 + np.exp(-h)),
                lambda h: (1 / (1 + np.exp(-h))) * (1 + h * (1 - 1 / (1 + np.exp(-h))))),
       "gelu": None}


def gelu_pair():
    from scipy.special import ndtr
    return (lambda h: h * ndtr(h), lambda h: ndtr(h) + h * np.exp(-h * h / 2) / sqrt(2 * pi))


ACT["gelu"] = gelu_pair()


def run(n, name, kind, t, seed, beta, steps=2, y=1.0):
    rng = np.random.default_rng(seed)
    psi, dpsi = ACT[name]
    x = rng.standard_normal(n)
    W0 = rng.standard_normal((n, n)) / sqrt(n)  # h0 ~ N(0, |x|^2/n) ~ N(0, 1)
    W, v = W0.copy(), rng.standard_normal(n)
    st = {}
    for step in range(1, steps + 1):
        h = W @ x
        chi = v @ psi(h) / n - y
        gW = np.outer(chi * v * dpsi(h) / n, x)
        gv = chi * psi(h) / n
        for key, g, lr in (("W", gW, t / n), ("v", gv, t)):
            if kind == "sign":
                u = np.sign(g)
            elif kind == "adam":
                b1, b2 = beta
                m, s = st.get(key, (0 * g, 0 * g))
                m, s = b1 * m + (1 - b1) * g, b2 * s + (1 - b2) * g * g
                st[key] = (m, s)
                u = (m / (1 - b1 ** step)) / (np.sqrt(s / (1 - b2 ** step)) + 1e-30)
            else:  # lion
                b1, b2 = beta
                m = st.get(key, 0 * g)
                u = np.sign(b1 * m + (1 - b1) * g)
                st[key] = b2 * m + (1 - b2) * g
            if key == "W":
                W = W - lr * u
            else:
                v = v - lr * u
    return np.mean((W - W0) @ x)


if __name__ == "__main__":
    n, t, seeds = 4000, 0.3, 6
    c = sqrt(2 / pi)
    for name, kind, beta in (("relu", "sign", None), ("silu", "sign", None), ("gelu", "sign", None),
                             ("relu", "lion", (0.9, 0.99)), ("relu", "adam", (0.9, 0.999)),
                             ("gelu", "adam", (0.0, 0.9)), ("silu", "adam", (0.9, 0.999))):
        vals = [run(n, name, kind, t, s, beta) for s in range(seeds)]
        lim, chi1 = m2_exact(t, name, kind, c=c, beta=beta or (0.9, 0.999))
        print(f"{name} {kind} {beta}: n={n} t={t} mean={np.mean(vals):.5f} +- {np.std(vals) / sqrt(seeds):.5f}"
              f"  limit={lim:.5f}", flush=True)
