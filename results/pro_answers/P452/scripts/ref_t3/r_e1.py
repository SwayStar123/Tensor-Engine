"""Referee check of T3 E1 (LRM, xi1=e1, xi2=e2, read (e1-e2)/sqrt2, k=3, t->0).

Independent route: closed forms / 1-D quadrature over the angle (not Monte Carlo), plus a FULL n x n simulation
(explicit W, explicit Adam/Lion state; no rank-one shortcut) at finite n, small t.
"""
import numpy as np
from scipy import integrate

c = np.sqrt(2 / np.pi)


def adam_ab(m, b1, b2):
    a = np.array([(1 - b1) * b1 ** (m - l) / (1 - b1 ** m) for l in range(1, m + 1)])
    b = np.array([(1 - b2) * b2 ** (m - l) / (1 - b2 ** m) for l in range(1, m + 1)])
    return a, b


def th(f):
    return integrate.quad(f, 0, 2 * np.pi, limit=400, epsabs=1e-13, epsrel=1e-12)[0] / (2 * np.pi)


def rho_adam(b1, b2):
    a, b = adam_ab(2, b1, b2)
    D = lambda t: np.sqrt(b[0] * np.cos(t) ** 2 + b[1] * np.sin(t) ** 2)
    Er = np.sqrt(np.pi / 2)
    E1 = Er * th(lambda t: np.cos(t) ** 2 / D(t))
    E2 = Er * th(lambda t: np.sin(t) ** 2 / D(t))
    num = c + a[0] * E1 - a[1] * E2                      # -sqrt2 * E[q s']
    q2 = 1 + 2 * th(lambda t: a[0] * abs(np.cos(t)) / D(t)) + th(lambda t: (a[0] * np.cos(t) + a[1] * np.sin(t)) ** 2 / D(t) ** 2)
    return num, abs(num) / np.sqrt(2) / np.sqrt(q2)


def rho_lion(b1, b2):
    k = b1 * (1 - b2) / (1 - b1)                           # step-2 arg ∝ k g1 + g2
    s = np.sqrt(1 + k * k)
    num = c * (1 + (k - 1) / s)
    q2 = 2 + 2 * (2 / np.pi) * np.arcsin(k / s)
    return abs(num) / np.sqrt(2) / np.sqrt(q2)


def full_sim(n, opt, b1, b2, t, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, 3))
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    v = rng.standard_normal(n)
    e = np.eye(3)
    xs = [U @ e[0], U @ e[1]]
    xr = U @ ((e[0] - e[1]) / np.sqrt(2))
    W0 = W.copy()
    m1 = np.zeros((n, n))
    m2 = np.zeros((n, n))
    for step, x in enumerate(xs, start=1):
        f = v @ (W @ x) / n
        G = (f - 1.0) * np.outer(v, x)                     # normalised gradient chi v_i x_j
        if opt == "adam":
            m1 = b1 * m1 + (1 - b1) * G
            m2 = b2 * m2 + (1 - b2) * G * G
            U_ = (m1 / (1 - b1 ** step)) / np.sqrt(m2 / (1 - b2 ** step))
        elif opt == "lion":
            U_ = np.sign(b1 * m1 + (1 - b1) * G)
            m1 = b2 * m1 + (1 - b2) * G
        else:
            U_ = np.sign(G)
        W = W - (t / n) * U_
    D = W - W0
    y = D @ xr
    return np.sqrt(np.mean(y ** 2)) / (n * np.sqrt(np.mean(D ** 2)) * np.sqrt(np.mean(xr ** 2)))


if __name__ == "__main__":
    print("k=2 value 1/sqrt(pi) =", 1 / np.sqrt(np.pi))
    for b1, b2 in [(0.9, 0.999), (0.0, 0.999), (0.5, 0.5)]:
        num, r = rho_adam(b1, b2)
        print(f"Adam ({b1},{b2}): numerator N = {num:+.5f}, rho_* = {r:.5f}")
    print(f"Adam (0, b2->1) closed form N = {c - np.sqrt(np.pi) / 2:+.5f}")
    print(f"Lion (0.9,0.99): rho_* = {rho_lion(0.9, 0.99):.5f} (closed form)")
    print("sign: rho_* = 0 exactly (E|s1| - E|s2| = 0)")
    for opt, b1, b2 in [("sign", 0, 0), ("adam", 0.9, 0.999), ("adam", 0.0, 0.999), ("adam", 0.5, 0.5), ("lion", 0.9, 0.99)]:
        vals = [full_sim(3000, opt, b1, b2, 1e-3, 50 + s) for s in range(3)]
        print(f"full n x n (n=3000, t=1e-3) {opt} ({b1},{b2}): {np.round(vals, 4)}")
