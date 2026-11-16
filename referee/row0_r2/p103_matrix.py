"""P103 matrix checks (sections 5-7): E[C C^T d^2 int p K^2 psi(C.(l' + l1 d K))^2] against (48)-(58), (75)-(76).

The (s, d) integral of the deficit is composite Gauss-Legendre in float64 (the deficit is O(log 1/eps), so float64 resolves
the eps^(1/2) remainder); the Mellin coefficients J_sigma and the leading kernel mass use mpmath.
Run: python -m referee.row0_r2.p103_matrix.
"""
import math

import mpmath as mp
import numpy as np
from scipy import special

from tools.referee_p85.common import Angular, check, slope, summary
from .gauss import CHI, D0, D2

mp.mp.dps = 40
U, ETA, TAU = 1.3, 0.5, 1.0
ANG = Angular(8, "0.7")
P0 = float(ANG.p0)
L1 = np.array([1.0, -0.5, -0.5])
LP = np.array([0.3, 0.5, -0.8])
LAMB = float(np.linalg.norm(L1))
PL = np.outer(L1, L1) / LAMB ** 2
TL = np.eye(3) - PL
CC = math.sqrt(2 / math.pi)
LAM = 7 * math.log(2) - 7 - float(mp.euler)
DLO, DHI = -0.5, 1.5   # d ~ U[DLO, DHI]
EPSS = [10.0 ** -k for k in range(4, 13)]
MU = [float(2 ** (n / 2) * mp.gamma((n + 1) / 2) / mp.sqrt(mp.pi)) for n in range(50)]


def jf(d):
    z = d / math.sqrt(2)
    return CC * (math.sqrt(math.pi) * special.dawsn(z) - 0.5 * np.exp(-z * z) * special.expi(z * z))


def tail(d, shift):
    return sum((-1) ** k * (k + 1) * MU[k + 2 + shift] / d ** (k + 2) for k in range(40))


def d0d2(w):
    """Vectorised float64 D0, D2 (closed form for delta <= 20, the large-delta expansion above)."""
    d = ETA / np.maximum(w, 1e-300)
    big = d > 20
    db = np.where(big, 1.0, d)
    j = jf(db)
    d0 = 2 * db * j - CC * db + db * db - db ** 3 * j
    d2 = 2 * CC * db - 3 * db * db + 4 * db ** 3 * j - CC * db ** 3 + db ** 4 - db ** 5 * j
    dd = np.where(big, d, 1.0)
    return np.where(big, 1 - tail(dd, 0), d0), np.where(big, 1 - tail(dd, 2), d2)


GL_X, GL_W = np.polynomial.legendre.leggauss(48)


def panels(pts):
    pts = np.unique(np.asarray(pts, dtype=float))
    a, b = pts[:-1], pts[1:]
    x = (0.5 * (b - a))[:, None] * GL_X[None, :] + (0.5 * (a + b))[:, None]
    w = (0.5 * (b - a))[:, None] * GL_W[None, :]
    return x.ravel(), w.ravel()


def p_np(s):
    z = np.abs(s) / float(ANG.beta)
    return np.where(z < 1, float(ANG.c) / float(ANG.beta) * np.clip(1 - z * z, 0, None) ** float(ANG.alpha), 0.0)


def deficit(eps, lp):
    """int p K^2 E_d[d^2 tau^2 (D0 (I - P_L) + D2 P_L)] ds, a 3x3 matrix."""
    sig = math.sqrt(eps / U)
    beta = float(ANG.beta)
    sp = [0.0, beta] + [sig * 3 ** k for k in range(40) if sig * 3 ** k < beta]
    sp += [math.sqrt(max(((eps / kk) ** (2 / 3) - eps) / U, 0)) for kk in (0.1, 0.3, 1, 3, 10)]
    s, ws = panels([x for x in sp if 0 <= x <= beta])
    k = eps / (eps + U * s * s) ** 1.5
    out = np.zeros((3, 3))
    dstar = -(lp @ L1) / LAMB ** 2
    for kk, wk, pk in zip(k, ws, p_np(s)):
        c0 = dstar / kk
        pts = [DLO, DHI, 0.0, c0] + [c0 + sg * 10.0 ** e / kk for sg in (-1, 1) for e in range(-3, 3)]
        d, wd = panels([x for x in pts if DLO <= x <= DHI])
        L = lp[None, :] + np.outer(d * kk, L1)
        nrm = np.linalg.norm(L, axis=1)
        e = L / np.maximum(nrm, 1e-300)[:, None]
        e = np.where(nrm[:, None] > 0, e, L1 / LAMB)
        a0, a2 = d0d2(TAU * nrm)
        wt = 0.5 * wd * d * d * TAU ** 2      # density 1/2 on [DLO, DHI]
        pe = np.einsum("n,ni,nj->ij", wt * (a2 - a0), e, e)
        out += 2 * wk * pk * kk * kk * (np.sum(wt * a0) * np.eye(3) + pe)
    return out


def moments():
    f = lambda g: 0.5 * float(mp.quad(g, [DLO, 0, DHI]))
    return f(lambda d: d * d), f(lambda d: abs(d)), f(lambda d: abs(d) ** (mp.mpf(1) / 3)), f(lambda d: abs(d) * mp.log(abs(d)) if d else 0)


M2, M1, M13, MLOG = moments()


def i2_minus_lead(eps):
    e = mp.mpf(eps)
    sig = mp.sqrt(e / U)
    pts = sorted({mp.mpf(0), ANG.beta} | {sig * 3 ** k for k in range(40) if sig * 3 ** k < ANG.beta})
    i2 = 2 * mp.quad(lambda s: ANG.p(s) * (e / (e + U * s * s) ** mp.mpf(1.5)) ** 2, pts)
    return float(i2 - 3 * mp.pi * ANG.p0 / (8 * mp.sqrt(U * e)))


class Setup:
    def __init__(self, lp):
        self.lp = lp
        self.a = 2 * CC * TAU * ETA / LAMB
        self.h = math.log(TAU * LAMB / ETA) + float(CHI)
        r = float(np.linalg.norm(lp)) / LAMB
        T = max(1, 2 * r)
        self.C = max(TAU ** 2 * T ** 2 + self.a * T * (abs(self.h) + 2), self.a * r * (24 + 8 * math.log(2) + 8 * abs(self.h)) + 12 * ETA ** 2 / LAMB ** 2)
        low = 2 * TAU ** 2 * T ** 2 + 8 * math.sqrt(3) * TAU ** 3 * LAMB / (27 * ETA) * T ** 3 + self.a * (1 / math.e + T * math.log(T) + (abs(self.h) + 2) * T)
        high = self.a * (8 * r + r * r * (24 / math.e + 24 * abs(self.h) + 52 + 24 * math.log(2))) + 120 * ETA ** 2 / LAMB ** 2
        self.L = max(low, high)

    def s_def(self, eps):
        """The deficit part of (48): S = lead I - s_def."""
        return self.a * P0 / math.sqrt(U) * (M1 * TL * math.log(1 / eps) + (M1 * (2 * math.log(TAU * LAMB / ETA) + LAM) + 2 * MLOG) * TL + 2 * M1 * PL)

    def R(self, t, sg):
        """(51) in mpmath, the 3x3 residual."""
        l1, lp = mp.matrix(L1.tolist()), mp.matrix(self.lp.tolist())
        L = lp + l1 * (sg * t)
        n = mp.norm(L)
        e = L / n
        P = e * e.T
        w = TAU * n
        a0, a2 = D0(w, ETA), D2(w, ETA)
        lam = mp.norm(l1)
        Pl = l1 * l1.T / lam ** 2
        Tl = mp.eye(3) - Pl
        a = 2 * mp.sqrt(2 / mp.pi) * TAU * ETA / lam
        h = mp.log(TAU * lam / ETA) + CHI
        return t * t * TAU ** 2 * (a0 * (mp.eye(3) - P) + a2 * P) - a * t * ((mp.log(t) + h) * Tl + Pl)

    def Jsig(self, sg):
        """(52) entrywise, in y = log t, at high precision (t^2 D - a t log t cancels log10 t digits)."""
        out = np.zeros((3, 3))
        with mp.workdps(110):
            for i in range(3):
                for j in range(i, 3):
                    f = lambda y: self.R(mp.e ** y, sg)[i, j] * mp.e ** (-y / 3)
                    out[i, j] = out[j, i] = float(mp.mpf(2) / 3 * mp.quad(f, [-150, -20, -5, 0, 5, 20, 60, 150]))
        return out


def gauss_tensor_mc():
    """(57) at fixed L, Monte Carlo over C."""
    rng = np.random.default_rng(3)
    worst = 0
    for L in (np.array([0.2, -0.1, 0.05]), np.array([1.0, 2.0, -0.5]) * 3):
        c = TAU * rng.standard_normal((4_000_000, 3))
        z = c @ L
        y = 1 - (z / (np.abs(z) + ETA)) ** 2
        mc = np.einsum("n,ni,nj->ij", y, c, c) / len(y)
        n = np.linalg.norm(L)
        P = np.outer(L, L) / n ** 2
        a0, a2 = d0d2(np.array([TAU * n]))
        pred = TAU ** 2 * (a0[0] * (np.eye(3) - P) + a2[0] * P)
        se = np.sqrt(np.einsum("n,ni,nj->ij", y * y, c * c, c * c) / len(y) - mc * mc) / math.sqrt(len(y))
        worst = max(worst, float(np.max(np.abs(mc - pred) / se)))
    check("(57) Gaussian tensor decomposition (MC)", worst < 4.5, f"max |MC - formula|/SE over entries {worst:.2f}")


def float_vs_mp():
    """The deficit enters as d^2 K^2 D(w): w >= tau |l'_perp| = 0.92 when l' != 0, and d^2 K^2 = (w / tau lambda)^2 when l' = 0,
    so the float64 error that matters is |err| min(1, w^2)."""
    ws = np.array([1e-4, 3e-3, 0.025, 0.03, 0.05, 0.1, 0.4, 0.9, 1.0, 7.0, 300.0, 1e6])
    a0, a2 = d0d2(ws)
    err = [max(abs(a0[i] - float(D0(mp.mpf(w), mp.mpf(ETA)))), abs(a2[i] - float(D2(mp.mpf(w), mp.mpf(ETA))))) for i, w in enumerate(ws)]
    wt = max(e * min(1, w * w) for e, w in zip(err, ws))
    check("float64 D0/D2 against mpmath", wt < 1e-13 and max(e for e, w in zip(err, ws) if w >= 0.9) < 1e-13,
          f"max |err| min(1, w^2) {wt:.2e}; max |err| at w >= 0.9 {max(e for e, w in zip(err, ws) if w >= 0.9):.2e}; raw max {max(err):.2e}")


def matrix(lp, tag):
    st = Setup(lp)
    jp, jm = st.Jsig(1), st.Jsig(-1)
    third = 1 / 3
    md_p = 0.5 * DHI ** (4 * third) * 0.75
    md_m = 0.5 * (-DLO) ** (4 * third) * 0.75
    ej = md_p * jp + md_m * jm   # E[|d|^(1/3) J_sgn d]
    check(f"(53) |J_sigma| <= 21 C_l / 2, {tag}", max(np.linalg.norm(jp, 2), np.linalg.norm(jm, 2)) <= 10.5 * st.C,
          f"|J+| {np.linalg.norm(jp, 2):.5f}, |J-| {np.linalg.norm(jm, 2):.5f}, bound {10.5 * st.C:.3f}")
    if not lp.any():
        zeta = float(2 ** (mp.mpf(1) / 6) * mp.gamma(mp.mpf(2) / 3) / mp.sqrt(mp.pi))
        pred = 16 * math.pi * zeta / (3 * math.sqrt(3)) * ETA ** (5 / 3) * TAU ** third * LAMB ** (-5 / 3) * (TL - 2 / 3 * PL)
        err = max(np.max(np.abs(jp - pred)), np.max(np.abs(jm - pred)))
        check("(75) closed J_sigma at l' = 0", err < 1e-9, f"max entry error {err:.2e}; J+ = {np.round(jp, 8).tolist()}")
    ts = [10.0 ** (k / 3) for k in range(-12, 25)]
    env = 0
    for t in ts:
        for sg in (1, -1):
            with mp.workdps(60):
                r = st.R(mp.mpf(t), sg)
                n = float(np.linalg.norm(np.array(r.tolist(), dtype=float), 2))
            q = t * (1 - math.log(t)) if t <= 1 else 1 + math.log(t)
            env = max(env, n / (st.C * q))
    check(f"(58) envelope |R_sigma| <= C_l q*, {tag}", env <= 1, f"max ratio {env:.4f}")
    diffs, rems, r50, r56 = [], [], 0, 0
    from .p103 import delta_p
    for eps in EPSS:
        lead_err = TAU ** 2 * M2 * i2_minus_lead(eps)
        q_minus_s = lead_err * np.eye(3) - (deficit(eps, lp) - st.s_def(eps))
        nxt = -P0 / math.sqrt(U) * eps ** third * ej
        dpe = TAU ** 2 * M2 * float(delta_p(mp.mpf(eps)))
        b50 = 21 * P0 * st.C * M13 / (2 * math.sqrt(U)) * eps ** third + dpe
        b56 = 3 * math.pi * P0 * st.L / math.sqrt(U) * math.sqrt(eps) + dpe
        diffs.append(np.linalg.norm(q_minus_s, 2))
        rems.append(np.linalg.norm(q_minus_s - nxt, 2))
        r50, r56 = max(r50, diffs[-1] / b50), max(r56, rems[-1] / b56)
        pp = float(L1 @ (q_minus_s - st.s_def(eps)) @ L1) / LAMB ** 2   # Q - lead = (Q - S) - s_def
        print(f"      {tag} eps={eps:.0e}: |Q-S| {diffs[-1]:.3e}, |Q-S-next| {rems[-1]:.3e}, P-part of (Q - lead) {pp:+.8f}")
    check(f"(50) |Q - S| bound, {tag}", r50 <= 1, f"max ratio {r50:.4f}")
    check(f"(56) |Q - S - eps^1/3 term| bound, {tag}", r56 <= 1, f"max ratio {r56:.4f}")
    s1 = slope(EPSS[4:], diffs[4:])
    check(f"(48)/(50) order of Q - S, {tag}", abs(s1 - 1 / 3) < 0.03, f"slope 1e-8..1e-12 {s1:.4f}")
    s2 = slope(EPSS[4:], rems[4:])
    check(f"(55)-(56) remainder order, {tag}", abs(s2 - 0.5) < 0.06, f"slope {s2:.4f}")
    pp_pred = -2 * st.a * P0 * M1 / math.sqrt(U)
    check(f"(48) longitudinal constant, no log, {tag}", abs(pp - pp_pred) < 0.05 * abs(pp_pred),
          f"P-part at 1e-12 {pp:+.6f} vs -4 c tau eta p0 m1/(lambda sqrt u) = {pp_pred:+.6f}")


if __name__ == "__main__":
    float_vs_mp()
    gauss_tensor_mc()
    matrix(LP, "l' = (0.3, 0.5, -0.8)")
    matrix(np.zeros(3), "l' = 0")
    summary()
