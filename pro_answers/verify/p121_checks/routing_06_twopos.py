"""Check 7: eqs (102)-(103) two-position correlation, unnormalised routing: multinomial H_rho + 2-D quadrature vs Monte Carlo."""
import numpy as np
from math import factorial
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from routing_common import *
from routing_laplace import Lap

M = 3_000_000
CASES = [(8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (6, 3, 1.0, "sqrtsp"), (4, 1, 1.0, "identity"), (8, 2, 1.0, "identity"), (6, 6, 1.0, "softplus")]
RHOS = [-0.5, 0.0, 0.5, 0.9]
xg, wg = leggauss(120)


def p11(t, u, rho, sig):
    """P(Z>t, Z'>u) for corr rho: int_t^hi phi_sigma(x) Phibar((u - rho x)/(sigma s)) dx."""
    s = np.sqrt(1 - rho ** 2)
    hi = 10 * sig
    T = t[:, None, None]
    lo = np.minimum(T, hi)
    x = lo + (hi - lo) * (xg[None, None, :] + 1) / 2
    wx = (hi - lo) * wg[None, None, :] / 2
    ph = np.exp(-x ** 2 / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi))
    return (ph * (1 - ndtr(((u[None, :, None] - rho * x) / (sig * s)))) * wx).sum(-1)


def Hrho(t, u, rho, N, k, sig):
    """eq (102) by the explicit multinomial sum."""
    P11 = p11(t, u, rho, sig)
    P10 = (1 - ndtr(t / sig))[:, None] - P11
    P01 = (1 - ndtr(u / sig))[None, :] - P11
    P00 = 1 - P10 - P01 - P11
    P10, P01, P00 = np.clip(P10, 0, 1), np.clip(P01, 0, 1), np.clip(P00, 0, 1)
    tot = np.zeros_like(P11)
    for n11 in range(0, k):
        for n10 in range(0, k - n11):
            for n01 in range(0, k - n11):
                n00 = N - 1 - n10 - n01 - n11
                if n00 < 0:
                    continue
                co = factorial(N - 1) / (factorial(n00) * factorial(n10) * factorial(n01) * factorial(n11))
                tot += co * P00 ** n00 * P10 ** n10 * P01 ** n01 * P11 ** n11
    return tot


def Hmarg(t, N, k, sig):
    from math import comb
    P = ndtr(t / sig)
    return sum(comb(N - 1, j) * (1 - P) ** j * P ** (N - 1 - j) for j in range(k))


def integral103(g, N, k, sig, rho, n=241, dens_rho=None, prod=False):
    t = np.linspace(-7 * sig, 7 * sig, n)
    dt = t[1] - t[0]
    r = rho if dens_rho is None else dens_rho
    T, U = np.meshgrid(t, t, indexing="ij")
    dens = np.exp(-(T ** 2 - 2 * r * T * U + U ** 2) / (2 * sig ** 2 * (1 - r ** 2))) / (2 * np.pi * sig ** 2 * np.sqrt(1 - r ** 2))
    Hm = np.outer(Hmarg(t, N, k, sig), Hmarg(t, N, k, sig)) if prod else Hrho(t, t, rho, N, k, sig)
    return (dens * g(T) * g(U) * Hm).sum() * dt * dt


for ci, (N, k, sig, hn) in enumerate(CASES):
    h, d = H[hn]
    print(f"\n=== N={N} k={k} sigma={sig} h={hn} ===")
    for rho in RHOS:
        rng = np.random.default_rng(3000 + ci * 10 + int((rho + 1) * 5))
        accs = {key: [] for key in ("1", "h", "d")}
        for m in chunks(M, N, rng):
            z = sig * rng.standard_normal((m, N))
            z2 = rho * z + np.sqrt(1 - rho ** 2) * sig * rng.standard_normal((m, N))
            II = (topk_mask(z, k) & topk_mask(z2, k)).astype(float)
            accs["1"].append((II).mean(1))
            accs["h"].append((II * h(z) * h(z2)).mean(1))
            accs["d"].append((II * d(z) * d(z2)).mean(1))
        for key, g in (("1", lambda t: np.ones_like(t)), ("h", h), ("d", d)):
            mm, se = stat(np.concatenate(accs[key]))
            f = integral103(g, N, k, sig, rho)
            f2 = integral103(g, N, k, sig, rho, n=321)
            ctrl = []
            if abs(rho) > 0 and k < N:
                ctrl.append(("H_rho replaced by H(t)H(u) (independent selections)", integral103(g, N, k, sig, rho, prod=True)))
            if rho == 0.0 and k < N:
                ctrl.append(("density with rho=0.5 instead of 0", integral103(g, N, k, sig, 0.0, dens_rho=0.5)))
            name = {"1": "g=1 (E I I')", "h": "g=g'=h (Y-factor)", "d": "g=g'=d=h' (chain factor, times eta)"}[key]
            report(f"(103) rho={rho:+.1f} {name} [grid 241 vs 321 differ {abs(f-f2):.1e}]", f, mm, se, ctrl)
finish()
