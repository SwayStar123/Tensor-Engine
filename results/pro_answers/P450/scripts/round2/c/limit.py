# Exact width limit of the minimal model (T3.2 setting, B = 1, frozen x, test = train) under sign / Lion / Adam.
# Rows are iid (G, V), G = h0 ~ N(0, s^2), V = v0 ~ N(0, 1); chi0 = -y.  Step 1 of every kernel is sign.
# Step 2 kernel on a row: Q2(A, B), A = chi0 V psi'(G), B = chi1 V1 psi'(h1).  m2 = -t c0 E[Q2].
import numpy as np
from scipy import integrate, optimize, special
from math import erf, exp, sqrt, pi, log

SQ2PI = sqrt(2 * pi)
phi = lambda x: exp(-x * x / 2) / SQ2PI
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
sig = lambda x: 0.5 * (1 + np.tanh(x / 2))

PSI = {
    "relu": (lambda x: max(x, 0.0), lambda x: 1.0 if x > 0 else 0.0, lambda x: 0.0),
    "silu": (lambda x: x * sig(x), lambda x: sig(x) * (1 + x * (1 - sig(x))),
             lambda x: sig(x) * (1 - sig(x)) * (2 + x * (1 - 2 * sig(x)))),
    "gelu": (lambda x: x * Phi(x), lambda x: Phi(x) + x * phi(x), lambda x: phi(x) * (2 - x * x)),
}


def gstar(name):
    if name == "relu":
        return 0.0
    return optimize.brentq(PSI[name][1], -3, -0.1, xtol=1e-15)


def kernel(kind, b1=0.9, b2=0.999):
    """Q2(A, B) for the step-2 update of a row with gradient history (A x_j, B x_j), eps = 0."""
    if kind == "sign":
        return lambda A, B: float(np.sign(B))
    if kind == "lion":  # sign(beta1 m1 + (1 - beta1) g2), m1 = (1 - beta2) g1
        return lambda A, B: float(np.sign(b1 * (1 - b2) * A + (1 - b1) * B))
    a1, a2 = b1 / (1 + b1), 1 / (1 + b1)
    w1, w2 = b2 / (1 + b2), 1 / (1 + b2)

    def q(A, B):
        den = sqrt(w1 * A * A + w2 * B * B)
        return 0.0 if den == 0 else (a1 * A + a2 * B) / den
    return q


def m2_exact(t, name, kind, s=1.0, b=1.0, c=1.0, c0=None, y=1.0, beta=(0.9, 0.999), eps=1e-11):
    c0 = c if c0 is None else c0
    psi, dpsi, _ = PSI[name]
    gs = gstar(name)
    chi0 = -y
    Q = kernel(kind, *beta)

    def state(G, V):
        A = chi0 * V * dpsi(G)
        h1 = G - t * c * np.sign(A)
        V1 = V - t * b * np.sign(chi0 * psi(G))
        return A, h1, V1

    gpts = sorted({0.0, gs, t * c, -t * c, gs + t * c, gs - t * c})
    vpts = [-t * b, 0.0, t * b]

    def Eint(fun):
        def inner(G):
            pts = list(vpts)
            if kind == "lion":  # approximate threshold of the Lion ratio (exact one depends on chi1, psi')
                kl = beta[0] * (1 - beta[1]) / (1 - beta[0])
                pts += [-t * b / (1 + kl), t * b / (1 + kl)]
            val = 0.0
            edges = [-9.0] + sorted(pts) + [9.0]
            for lo, hi in zip(edges[:-1], edges[1:]):
                if hi > lo:
                    val += integrate.quad(lambda V: fun(G, V) * phi(V), lo, hi, epsabs=eps, limit=400)[0]
            return val * phi(G / s) / s
        edges = [-9.0 * s] + gpts + [9.0 * s]
        tot = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                tot += integrate.quad(inner, lo, hi, epsabs=eps, limit=400)[0]
        return tot

    f1 = Eint(lambda G, V: (lambda A, h1, V1: V1 * psi(h1))(*state(G, V)))
    chi1 = f1 - y

    def q2(G, V):
        A, h1, V1 = state(G, V)
        return Q(A, chi1 * V1 * dpsi(h1))
    EQ = Eint(q2)
    return -t * c0 * EQ, chi1


if __name__ == "__main__":
    for name in ("relu", "silu", "gelu"):
        print(name, "g* =", gstar(name))
