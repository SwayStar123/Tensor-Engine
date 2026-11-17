"""Check 4: eqs (94), (95), (96) for unnormalised routing (identity and positive h), scipy.quad vs Monte Carlo."""
import numpy as np
from math import comb
from scipy.integrate import quad
from scipy.stats import norm
from routing_common import *
from routing_laplace import mc_chunks

c = 1.3
CASES = [(8, 2, 1.0, "identity"), (6, 6, 1.0, "identity"), (16, 4, 0.5, "identity"), (8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (4, 1, 2.0, "sqrtsp"), (6, 6, 1.0, "softplus"), (8, 2, 2.0, "sigmoid")]
M = 4_000_000


def Hnk(t, N, k, sig, up=None, nn=None):
    """H_{N,k}(t); up/nn are control hooks (upper index of the sum, N-1 replaced)."""
    up = k - 1 if up is None else up
    nn = N - 1 if nn is None else nn
    P = norm.cdf(t, scale=sig)
    return sum(comb(nn, j) * (1 - P) ** j * P ** (nn - j) for j in range(0, up + 1))


def Jnk(t, N, k, sig, up=None):
    up = k - 2 if up is None else up
    P = norm.cdf(t, scale=sig)
    return sum(comb(N - 2, j) * (1 - P) ** j * P ** (N - 2 - j) for j in range(0, up + 1))


def Q1(f, sig):
    return quad(lambda t: norm.pdf(t, scale=sig) * f(t), -12 * sig - 8, 12 * sig + 8, limit=300, epsabs=1e-13, epsrel=1e-12)[0]


for ci, (N, k, sig, hn) in enumerate(CASES):
    print(f"\n=== N={N} k={k} sigma={sig} h={hn} unnormalised (c={c}) ===")
    h, d = H[hn]
    acc = {}
    for ch in mc_chunks(hn, sig, N, k, M, 900 + ci):
        z, I, s, Y = ch["z"], ch["I"], ch["s"], ch["Y"]
        dz = ch["dz"]
        y = c * (s * Y).sum(1)
        for key, v in dict(y2=y ** 2, y1=np.abs(y), y4=y ** 4, A2=ch["A2"], sqA2=np.sqrt(ch["A2"]), A2sq=ch["A2"] ** 2).items():
            acc.setdefault(key, []).append(v)
        for r in (1, 2, 4):
            acc.setdefault(f"dY{r}", []).append(np.abs(c * s[:, 0]) ** r)
            acc.setdefault(f"dv{r}", []).append(np.abs(c * dz[:, 0] * Y[:, 0]) ** r)
    acc = {a: np.concatenate(b) for a, b in acc.items()}
    hv = lambda t: h(np.asarray(t, float))
    dv = lambda t: d(np.asarray(t, float))
    for r in (1, 2, 4):
        m, se = stat(acc[f"dY{r}"])
        f = abs(c) ** r * Q1(lambda t: abs(hv(t)) ** r * Hnk(t, N, k, sig), sig)
        ctrl = [("H with N instead of N-1", abs(c) ** r * Q1(lambda t: abs(hv(t)) ** r * Hnk(t, N, k, sig, nn=N), sig)), ("sum to k instead of k-1", abs(c) ** r * Q1(lambda t: abs(hv(t)) ** r * Hnk(t, N, k, sig, up=k), sig))]
        report(f"(94)/(95) E|dy/dY_0|^{r} = |c|^r int phi |h|^r H_(N,k)", f, m, se, ctrl if k < N else [])
        m, se = stat(acc[f"dv{r}"])
        f = GAMMA[r] * abs(c) ** r * Q1(lambda t: abs(dv(t)) ** r * Hnk(t, N, k, sig), sig)
        ctrl = [("H with N instead of N-1", GAMMA[r] * abs(c) ** r * Q1(lambda t: abs(dv(t)) ** r * Hnk(t, N, k, sig, nn=N), sig)), ("gamma_r dropped", abs(c) ** r * Q1(lambda t: abs(dv(t)) ** r * Hnk(t, N, k, sig), sig))]
        report(f"(95) E|dy/dv_0|^{r} = gamma_r |c|^r int phi |d|^r H_(N,k)", f, m, se, (ctrl[:1] if k < N else []) + ([ctrl[1]] if r != 2 else []))
    # E y^2 = c^2 E A2 = c^2 N int phi h^2 H
    m, se = stat(acc["y2"])
    EA2 = N * Q1(lambda t: hv(t) ** 2 * Hnk(t, N, k, sig), sig)
    report("E y^2 = c^2 E A2 = c^2 N int phi h^2 H", c ** 2 * EA2, m, se, [("without factor N", c ** 2 * EA2 / N)])
    m, se = stat(acc["y1"]); mq, sq = stat(acc["sqA2"])
    report("E|y| = |c| gamma1 E sqrt(A2) (Y-sampled vs RB of sqrt A2)", abs(c) * GAMMA[1] * mq, m, np.hypot(se, abs(c) * GAMMA[1] * sq), [("gamma1 dropped", abs(c) * mq)])
    # (96)
    m, se = stat(acc["A2sq"])
    t1 = N * Q1(lambda t: hv(t) ** 4 * Hnk(t, N, k, sig), sig)

    def inner(t):
        return quad(lambda u: norm.pdf(u, scale=sig) * hv(u) ** 2, t, 14 * sig + 8, epsabs=1e-14, epsrel=1e-12)[0]

    t2 = (2 * N * (N - 1) * Q1(lambda t: hv(t) ** 2 * Jnk(t, N, k, sig) * inner(t), sig)) if k >= 2 else 0.0
    f = t1 + t2
    ctrl = [("first term only (k>=2: pairs dropped)", t1)]
    if k >= 2:
        ctrl += [("factor 2 dropped in (96)", t1 + t2 / 2)]
        if k < N:
            ctrl += [("J summed to k-1 instead of k-2", t1 + 2 * N * (N - 1) * Q1(lambda t: hv(t) ** 2 * Jnk(t, N, k, sig, up=k - 1) * inner(t), sig))]
    report("(96) E A2^2 = N int phi h^4 H + 2N(N-1) int phi h^2 J [int_t^inf phi h^2]", f, m, se, ctrl if k >= 2 else None)
    m, se = stat(acc["y4"])
    report("E y^4 = 3 c^4 E A2^2 using (96)", 3 * c ** 4 * f, m, se, [("3 dropped", c ** 4 * f)])
finish()
