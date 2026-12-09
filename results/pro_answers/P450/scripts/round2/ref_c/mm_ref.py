# Referee: independent exact limit of the minimal model m2(t) (rows (G, V) iid, B = 1) and Thm M2's (L, M),
# written from the definitions (not from the author's limit.py / asym.py).
# m2 = -t c0 E[Q2],  Q2 = sign(A) q(B/A),  A = chi0 V psi'(G),  B = chi1 v1 psi'(h1),
# h1 = G + t c sign(V) sign psi'(G),  v1 = V + t b sign(G),  chi0 = -y.
import sys
from math import sqrt, pi, log, exp, erf
import numpy as np
from scipy import integrate, optimize
import mpmath as mp

phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
sgm = lambda x: 1 / (1 + exp(-x)) if x > -700 else 0.0
ACT = {
    "relu": (lambda g: max(g, 0.0), lambda g: 1.0 if g > 0 else 0.0),
    "silu": (lambda g: g * sgm(g), lambda g: sgm(g) * (1 + g * (1 - sgm(g)))),
    "gelu": (lambda g: g * Phi(g), lambda g: Phi(g) + g * phi(g)),
}
GAMMA = float(mp.euler)


def gstar(name):
    return 0.0 if name == "relu" else optimize.brentq(ACT[name][1], -3, -0.1, xtol=1e-15)


def qfun(kind, b1, b2):
    if kind == "sign":
        return lambda lam: float(np.sign(lam)), 0.0
    if kind == "lion":
        kl = b1 * (1 - b2) / (1 - b1)
        return lambda lam: float(np.sign(lam + kl)), kl
    a1, a2, w1, w2 = b1 / (1 + b1), 1 / (1 + b1), b2 / (1 + b2), 1 / (1 + b2)
    return lambda lam: (a1 + a2 * lam) / sqrt(w1 + w2 * lam * lam), None


def m2(t, name, kind, beta=(0.9, 0.999), s=1.0, b=1.0, c=1.0, c0=None, y=1.0):
    c0 = c if c0 is None else c0
    psi, dpsi = ACT[name]
    q, kl = qfun(kind, *beta)
    q_inf = q(1e300) if kind == "adam" else None
    pdf = lambda g: phi(g / s) / s
    gs = gstar(name)
    sgn = lambda x: (x > 0) - (x < 0)
    # chi1 = E[v1 psi(h1)] - y, V integrated in closed form
    def f1i(G):
        sG, sg = sgn(G), sgn(dpsi(G))
        return ((phi(0) + t * b * sG / 2) * psi(G + t * c * sg) + (-phi(0) + t * b * sG / 2) * psi(G - t * c * sg)) * pdf(G)
    brk = sorted({0.0, gs, gs + t * c, gs - t * c, t * c, -t * c})
    edges = [-12 * s] + brk + [12 * s]
    quadG = lambda F: sum(integrate.quad(F, lo, hi, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
                          for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo)
    chi1 = quadG(f1i) - y
    r = chi1 / (-y)

    def EQgivenG(G):
        dG = dpsi(G)
        if dG == 0.0:
            return 0.0                      # dead relu row: A = B = 0, update 0
        sG, sg = sgn(G), sgn(dG)
        tot = 0.0
        for sV in (1, -1):
            rho = dpsi(G + t * c * sV * sg) / dG
            sA = -sV * sg                   # chi0 < 0
            kap = t * b * sG
            # lam(v) = r rho (1 + kap / v) on sV v > 0
            fun = lambda v: q(r * rho * (1 + kap / v)) * phi(v) if v != 0 else (0.0)
            pts = sorted({0.0, -kap, abs(kap), -abs(kap), 2 * kap, -2 * kap})
            if kind == "lion" and r * rho != 0:   # threshold r rho (1 + kap/v) = -kl
                den = (-kl / (r * rho) - 1)
                if den != 0:
                    pts = sorted(set(pts) | {kap / den})
            lo_all, hi_all = (0.0, 12.0) if sV > 0 else (-12.0, 0.0)
            e = [lo_all] + [p for p in pts if lo_all < p < hi_all] + [hi_all]
            val = sum(integrate.quad(fun, a_, b_, limit=400, epsabs=1e-15, epsrel=1e-12)[0]
                      for a_, b_ in zip(e[:-1], e[1:]) if b_ > a_)
            tot += sA * val
        return tot * pdf(G)
    EQ = quadG(EQgivenG)
    return -t * c0 * EQ * np.sign(1.0), chi1


def C_plus(kind, beta):
    """C+ = lim_M [int_{-M}^{M} sign(u)(q(1+1/u)-1) du - 2 d log M] via mpmath."""
    b1, b2 = beta
    if kind == "sign":
        return 0.0, 2.0
    if kind == "lion":
        kl = b1 * (1 - b2) / (1 - b1)
        return 0.0, 2.0 / (1 + kl)
    a1, a2, w1, w2 = [mp.mpf(v) for v in (b1 / (1 + b1), 1 / (1 + b1), b2 / (1 + b2), 1 / (1 + b2))]
    q = lambda lam: (a1 + a2 * lam) / mp.sqrt(w1 + w2 * lam * lam)
    d = a2 - w2
    # finite-M form (mp.quad on [100, inf] of the symmetrised integrand is inaccurate here, ~1e-3)
    M = mp.mpf(10) ** 6
    f = lambda u: q(1 + 1 / u) - q(1 - 1 / u)
    val = mp.quad(f, [0, mp.mpf("0.5"), 1, 2, 10, 100, 1000, 10 ** 4, 10 ** 5, M]) - 2 * d * mp.log(M)
    return float(d), float(val)


def predict(name, kind, beta=(0.9, 0.999), s=1.0, b=1.0, c=1.0, c0=None):
    c0 = c if c0 is None else c0
    gs = gstar(name)
    Pi = 0.5 if name == "relu" else 2 * Phi(gs / s)
    d, Cp = C_plus(kind, beta)
    q, _ = qfun(kind, *beta)
    q0 = q(0.0) if kind != "lion" else 1.0
    if kind == "sign":
        q0 = 0.0
    L = 2 * d * b * c0 * phi(0) * Pi
    M = c0 * Pi * phi(0) * (b * (Cp + d * (log(2) - GAMMA)) - (2 * d * b * log(b) if b > 0 else 0.0))
    if name == "relu":
        D = (1 - q0) * c0 * c * phi(0) / s / 2
    else:
        dpsi = ACT[name][1]
        f = lambda g: g * log(abs(dpsi(g))) * phi(g / s) / s
        Eg = integrate.quad(f, -12 * s, gs, limit=400)[0] + integrate.quad(f, gs, 12 * s, limit=400)[0]
        D = d * c0 * c * Eg / s ** 2
    return L, M + D, dict(d=d, Cp=Cp, q0=q0, D=D, Pi=Pi)


if __name__ == "__main__":
    for kind, beta in (("adam", (0.9, 0.999)), ("adam", (0.0, 0.9)), ("adam", (0.5, 0.5))):
        print(kind, beta, "d, C+ =", C_plus(kind, beta))
    # Hadamard finite part for N(0,1): lim 2 int_eps^inf phi/x + 2 phi(0) log eps
    eps = mp.mpf("1e-8")
    fp = 2 * mp.quad(lambda x: mp.npdf(x) / x, [eps, 1, mp.inf]) + 2 * mp.npdf(0) * mp.log(eps)
    print("FP numeric", fp, " phi(0)(log2-gamma)", mp.npdf(0) * (mp.log(2) - mp.euler))
    cases = sys.argv[1:] or ["relu:sign", "relu:adam:0.9:0.999", "relu:adam:0:0.9", "silu:adam:0.9:0.999",
                             "gelu:adam:0:0.9", "relu:lion:0.9:0.99", "silu:sign"]
    for cs in cases:
        p = cs.split(":")
        name, kind = p[0], p[1]
        beta = (float(p[2]), float(p[3])) if len(p) > 2 else (0.9, 0.999)
        for b in (1.0, 0.0):
            L, M, info = predict(name, kind, beta, b=b)
            line = f"{name} {kind} {beta} b={b}: L={L:.6f} M={M:.6f} " + str({k: round(v, 6) for k, v in info.items()})
            print(line, flush=True)
            for t in (0.1, 0.01, 0.003, 0.001):
                v, chi1 = m2(t, name, kind, beta, b=b)
                print(f"    t={t}: m2/t^2={v / t**2:.6f}  m2/t^2 - L log(1/t) = {v / t**2 - L * log(1 / t):.6f}", flush=True)
