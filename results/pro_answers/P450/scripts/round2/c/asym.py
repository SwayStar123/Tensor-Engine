# Theorem M's predicted expansion m2 = L t^2 log(1/t) + M t^2 + o(t^2) against the exact limit (limit.py).
import sys
import numpy as np
from scipy import integrate
from math import sqrt, pi, log, exp
from limit import PSI, gstar, kernel, m2_exact, phi, Phi

EULER = 0.5772156649015329


def q_of(kind, beta):
    Q = kernel(kind, *beta)
    return lambda lam: Q(1.0, lam)


def d_and_C(kind, beta):
    """d = q'(1); C+ = lim_M [int_{-M}^{M} sign(u)(q(1+1/u)-1) du - 2 d log M]."""
    if kind == "sign":
        return 0.0, 2.0
    if kind == "lion":
        kl = beta[0] * (1 - beta[1]) / (1 - beta[0])
        return 0.0, 2.0 / (1 + kl)
    b1, b2 = beta
    a1, a2, w1, w2 = b1 / (1 + b1), 1 / (1 + b1), b2 / (1 + b2), 1 / (1 + b2)
    d = a2 - (a1 + a2) * w2
    q = q_of(kind, beta)
    M = 1e5
    f = lambda u: q(1 + 1 / u) - 1
    pos = sum(integrate.quad(f, lo, hi, limit=500, epsabs=1e-13)[0]
              for lo, hi in ((0, 1e-3), (1e-3, 1), (1, 1e3), (1e3, M)))
    neg = sum(integrate.quad(f, -hi, -lo, limit=500, epsabs=1e-13)[0]
              for lo, hi in ((0, 1e-3), (1e-3, 1), (1, 1e3), (1e3, M)))
    # the 1/u^2 parts cancel between the sides, so the tail beyond M is 2 d log + O(M^-2)
    return d, pos - neg - 2 * d * log(M)


def predict(name, kind, s=1.0, b=1.0, c=1.0, c0=None, beta=(0.9, 0.999)):
    c0 = c if c0 is None else c0
    psi, dpsi, ddpsi = PSI[name]
    pdf = lambda g: phi(g / s) / s
    gs = gstar(name)
    Pi = 0.5 if name == "relu" else 2 * Phi(gs / s)  # E[sign psi'(G) sign psi(G)]
    d, C = d_and_C(kind, beta)
    q0 = q_of(kind, beta)(0.0)
    blog = b * log(b) if b > 0 else 0.0
    L = 2 * d * b * c0 * phi(0) * Pi
    Mv = c0 * Pi * phi(0) * (b * d * (log(2) - EULER) - 2 * d * blog + b * C)
    if name == "relu":
        D = (1 - q0) * c0 * c * pdf(0) / 2
    else:  # d c0 c PV E[psi''/psi'] = d c0 c E[G log|psi'(G)|]/s^2
        Eglog = integrate.quad(lambda g: g * log(abs(dpsi(g))) * pdf(g), -12 * s, gs, limit=400)[0] + \
            integrate.quad(lambda g: g * log(abs(dpsi(g))) * pdf(g), gs, 12 * s, limit=400)[0]
        D = d * c0 * c * Eglog / s ** 2
    return L, Mv + D, dict(Pi=Pi, d=d, C=C, q0=q0, D=D)


if __name__ == "__main__":
    cases = [("relu", "sign", (0.9, 0.999)), ("silu", "sign", (0.9, 0.999)), ("gelu", "sign", (0.9, 0.999)),
             ("relu", "lion", (0.9, 0.99)), ("silu", "lion", (0.9, 0.99)),
             ("relu", "adam", (0.0, 0.9)), ("silu", "adam", (0.0, 0.9)), ("gelu", "adam", (0.0, 0.9)),
             ("relu", "adam", (0.9, 0.999)), ("silu", "adam", (0.9, 0.999)), ("relu", "adam", (0.5, 0.5))]
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    for name, kind, beta in cases:
        if only and name + kind not in only:
            continue
        for b in (1.0, 0.0):
            L, M, info = predict(name, kind, b=b, beta=beta)
            print(f"{name} {kind} beta={beta} b={b}: L={L:.6f} M={M:.6f}",
                  {k: round(v, 6) for k, v in info.items()}, flush=True)
            for t in (0.1, 0.03, 0.01, 0.003):
                m, chi1 = m2_exact(t, name, kind, b=b, beta=beta)
                print(f"   t={t}: m2/t^2={m / t**2:.6f}  (m2/t^2 - L log(1/t))={m / t**2 - L * log(1 / t):.6f}"
                      f"  pred M={M:.6f}", flush=True)
