"""Exact fixed-L width-first limit recursion, T=1 sign step, uniform non-causal attention-only stack (ATTN2.md A.1).
Deterministic: every scalar is closed form (the block is linear). numpy only."""
import numpy as np
from math import sqrt, pi, asinh, exp

K2 = sqrt(2 / pi)

def rec(L, c, rb0, sV=1.0, sO=1.0, eV=0.4, eO=0.5, q0=1.0, full=False):
    """eV, eO: relative steps eta/sigma. Returns rho_1 (and diagnostics)."""
    etaV, etaO = eV * sV, eO * sO
    g2 = sV * sV * sO * sO
    aV, aO = etaV * sO * 2 / pi, etaO * sV * K2
    c2 = c * c
    q = np.empty(L + 2); T = np.empty(L + 2)
    q[1], T[1] = q0, q0 * rb0
    for l in range(1, L + 1):
        q[l + 1] = q[l] + c2 * g2 * T[l] / q[l]
        T[l + 1] = T[l] * (1 + c2 * g2 / q[l])
    Nperp = q0 * (1 - rb0)
    nb = np.zeros(L + 1); b = np.zeros(L + 1); a = np.zeros(L + 1); noise = np.zeros(L + 1); m = np.zeros(L + 1)
    diag = np.zeros(L + 1); minG = np.inf          # E[D_k D_l]: diagonal, running sums
    T1, T01 = T[1], T[1]
    Gsum = 0.0
    for l in range(1, L + 1):
        S = sqrt(Nperp + T1); s = sqrt(q[l])
        a[l] = T01 / (S * sqrt(T[l]))
        rb1 = T1 / (S * S)
        k = np.arange(1, l)
        r = np.sqrt(T[k + 1] / T[l + 1])
        m[l] = c2 * sV * sV * sO / (S * s) * np.sum(r * (nb[k] + K2 * b[k]))
        nb[l] = sO * m[l] + aV * a[l]
        b[l] = aO * a[l]
        th = K2 * a[l]
        noise[l] = sO * sO * (sV * sV * rb1 + m[l] ** 2 + 2 * m[l] * etaV * th * K2 + etaV ** 2 * th ** 2)
        diag[l] = nb[l] ** 2 + 2 * K2 * nb[l] * b[l] + b[l] ** 2
        row = nb[k] * nb[l] * r + K2 * r * (nb[k] * b[l] + nb[l] * b[k]) + b[k] * b[l] * (2 / pi) * np.arcsin(r)
        if l > 1: minG = min(minG, row.min())
        Gsum += diag[l] + 2 * row.sum()
        T1 = T[1] + c2 * noise[1:l + 1].sum() + c2 * Gsum
        T01 = T01 * (1 + c2 * g2 / (s * S))
    off = Gsum - diag.sum()
    D = noise[1:].sum() + diag.sum()
    rho = off / ((L - 1) * D)
    if not full:
        return rho
    return dict(rho=rho, J=1 + (L - 1) * rho, makeup2=(T1 - T[1]) / q0, a=a[1:], m=m[1:], dbar2=D / L / g2,
                minG=minG, W=a[1:].sum() / L)

def closed(A, rb, eV, eO):
    """ATTN.md 4.5 closed form (re-derived in ATTN2.md A.3): alpha=1 limit, A = c0^2 gamma^2/q0."""
    xi = (4 / pi ** 2) * eV ** 2 + (8 / pi ** 2) * eV * eO + (2 / pi) * eO ** 2
    k1 = (2 / pi) * eV ** 2 + xi
    bb = A * xi
    if bb == 0:
        return xi / (1 + k1)
    f = lambda W: W * sqrt(1 + bb * W * W) + asinh(sqrt(bb) * W) / sqrt(bb) - 2 * sqrt(rb)
    lo, hi = 0.0, sqrt(rb) + 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    W = (lo + hi) / 2
    return xi * W * W / (1 + ((1 + k1) * rb - 1) * asinh(sqrt(bb) * W) / sqrt(bb * rb))

def bounds(L, c, rb0, sV, sO, eV, eO, q0):
    """Theorem A2.1: explicit lower and upper bounds on rho_1(L;c)."""
    g = sV * sO
    x = c * L * g / sqrt(q0); y = c * c * L * g * g / q0
    abar = (2 / pi) * eV + K2 * eO
    xim = (2 / pi) ** 2 * (eV + eO) ** 2
    Cn = 1 + (1 + (2 / pi) * eV) ** 2 + (2 / pi) * (1 - 2 / pi) * eV ** 2
    Cd = Cn + (1 + abar) ** 2
    if y > 300:
        return 0.0, 1.0, x, y
    Gy = 1 + y * exp(y)
    kp = sqrt(rb0) * exp(y / 2); bp = x * x * exp(-y / 2) * xim
    k1 = min(1.0, kp)
    Wp2 = min(k1 * k1, 2 * kp / sqrt(bp) + k1 * k1 / L)
    amin2 = rb0 / (min(exp(y), 1 + y / rb0) * (1 + y * Cn + x * x * Gy * Gy * abar * abar * Wp2))
    lower = xim * exp(-y / 2) * amin2 / Cd
    upper = min(1.0, Gy * Gy * abar * abar * Wp2 * L / ((L - 1) * rb0))
    return lower, upper, x, y

def loop(L, chat, rb0, sV, sO, eV, eO, q0, grid=None):
    """All solutions c of c^2 L J(L;c) = chat^2 (law E) on a fine log grid + bisection; also monotonicity of g."""
    grid = np.exp(np.linspace(np.log(chat / L) - 1e-9, np.log(chat / sqrt(L)) + 1e-9, 400)) if grid is None else grid
    gf = lambda c: c * c * L * (1 + (L - 1) * rec(L, c, rb0, sV, sO, eV, eO, q0)) - chat * chat
    vals = np.array([gf(c) for c in grid])
    roots = []
    for i in range(len(grid) - 1):
        if vals[i] <= 0 < vals[i + 1] or vals[i] >= 0 > vals[i + 1]:
            lo, hi = grid[i], grid[i + 1]
            for _ in range(60):
                mid = sqrt(lo * hi)
                if (gf(mid) > 0) == (vals[i + 1] > 0): hi = mid
                else: lo = mid
            roots.append(sqrt(lo * hi))
    return roots, bool(np.all(np.diff(vals) > 0))
