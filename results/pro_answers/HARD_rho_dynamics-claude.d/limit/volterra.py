"""alpha = 1/2, T = 1, B = 1, probe = train: the depth-continuum system for r_1 = lim rho_1 (L-1), exact in the lr."""
import numpy as np


def r1(c0, s1, s2, e1, e2, q0, m=800):
    gam2 = s1 ** 2 * s2 ** 2 / 2
    h = 1.0 / m
    t = np.arange(m) * h                      # left endpoints, matching C, X, acc
    q = q0 + c0 ** 2 * gam2 * t
    khat = lambda w: (np.sqrt(max(1 - w * w, 0)) + (np.pi - np.arccos(w)) * w) / np.pi
    nb, kap = np.zeros(m), np.zeros(m)            # nbar = n sqrt(p): amplitude on the unit-variance delta; kappa
    k = np.zeros((m, m))
    C, X, acc = q0, 0.0, 0.0                       # E[H0 H], E[(int drift)^2], int (nbar - e2 kappa sqrt(2/pi)) sqrt(q)
    for i in range(m):
        qi = q[i]
        S = np.sqrt(qi + c0 ** 2 * X)
        w = min(C / (S * np.sqrt(qi)), 1.0)
        mbar = c0 ** 2 * s1 ** 2 / (S * np.sqrt(qi)) * acc            # m / sqrt(R)
        k0 = 0.25 + np.arcsin(w) / (2 * np.pi)
        nb[i] = k0 * (s2 ** 2 * mbar / np.sqrt(qi) - e1 * (2 / np.pi) * w * s2)
        kap[i] = s1 * (1 + w) / (2 * np.sqrt(2 * np.pi))
        r = np.sqrt(np.minimum(q[:i + 1], qi) / np.maximum(q[:i + 1], qi))
        row = nb[i] * nb[:i + 1] * r - e2 * np.sqrt(2 / np.pi) * r * (nb[i] * kap[:i + 1] + nb[:i + 1] * kap[i]) \
            + e2 ** 2 * kap[i] * kap[:i + 1] * (2 / np.pi) * np.arcsin(r)
        k[i, :i + 1] = row
        k[:i + 1, i] = row
        X += (2 * row[:i].sum() + row[i]) * h * h
        C += c0 ** 2 * gam2 * khat(w) * h
        acc += (nb[i] - e2 * kap[i] * np.sqrt(2 / np.pi)) * np.sqrt(qi) * h
    return k.sum() * h * h / gam2


if __name__ == "__main__":
    from asym import r1_quadrature
    par = dict(c0=1.0, s1=1.2, s2=1.3, q0=1.0)
    for sc in (1.0, 0.2, 0.01):
        e1, e2 = 0.5 * sc, 0.7 * sc
        print("scale %.2f: continuum r1/sc^2 = %.5f   small-lr quadrature %.5f" % (
            sc, r1(e1=e1, e2=e2, **par) / sc ** 2, r1_quadrature(e1=e1, e2=e2, **par)[0] / sc ** 2))
