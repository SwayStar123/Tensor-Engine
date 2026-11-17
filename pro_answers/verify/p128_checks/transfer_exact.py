"""(10)-(14), (17)-(22), (28)-(31), (70): the independent-packet transfer against Monte Carlo of the executed scan, GDN
and KDA, d_k = d_v = 8, T = 32. Every law is a finite pool (keys, gates, query paths, value paths), so the transfer's
inputs are exact moments and the only error is the scan MC's. Keys / gates i.i.d. over positions (packets independent);
queries correlated over positions (random-tap conv, allowed by (14)); values silu(conv) (nonzero mean: h != 0) or
Gaussian AR(1). Gates: the engine's (beta = sigmoid(N(0,1)), alpha = exp(-5 sigmoid(N(0,1) - 4))) and a wide law
(alpha = exp(-5 sigmoid(2 N(0,1)))) where KDA differs from GDN."""
import sys
import numpy as np
from common import (D, P, W, check, summary, silu, sigmoid, decay_map, l2, conv, key_moments, gate_moments, transfer)

rng = np.random.default_rng(1281)
T = 32
NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
POOL = 20_000
CHUNK = 25_000


def gate_pool(kda, wide):
    beta = sigmoid(rng.standard_normal(POOL))
    x = rng.standard_normal((POOL, D) if kda else POOL)
    alpha = np.exp(-5 * sigmoid(2 * x)) if wide else decay_map(x)
    return beta, alpha


def value_pool(law):
    if law == "silu-conv":
        return silu(conv(rng.standard_normal((POOL, T, P)), rng.standard_normal((POOL, P, W)) / 2))
    z = rng.standard_normal((POOL, T, P))
    v = np.empty_like(z)
    v[:, 0] = z[:, 0]
    for t in range(1, T):
        v[:, t] = 0.8 * v[:, t - 1] + 0.6 * z[:, t]
    return v


kpool = l2(silu(rng.standard_normal((POOL, D))))
qpool = l2(silu(conv(rng.standard_normal((POOL, T, D)), rng.standard_normal((POOL, D, W)) / 2)))
KM = key_moments(kpool)
QQ = np.einsum("ntd,nse->tsde", qpool, qpool, optimize=True) / POOL


def mc(kda, beta_p, alpha_p, vpool, adjoint=False):
    """Scan MC: per head, keys and gates drawn i.i.d. per position from their pools, one query and one value path.
    adjoint: also E|vbar_t|^2 and E|qbar_t|^2 for i.i.d. N(0, I_p) cotangents on every o_t (raw, no RMS)."""
    sums = [0, 0, 0, 0]
    for _ in range(NMC // CHUNK):
        m = CHUNK
        ik, ig = rng.integers(POOL, size=(m, T)), rng.integers(POOL, size=(m, T))
        k, beta, alpha = kpool[ik], beta_p[ig], alpha_p[ig]
        q, v = qpool[rng.integers(POOL, size=m)], vpool[rng.integers(POOL, size=m)]
        S = np.zeros((m, D, P))
        outs, states = [], []
        for t in range(T):
            a = alpha[:, t]
            S = (a[:, :, None] if kda else a[:, None, None]) * S
            bk = beta[:, t, None] * k[:, t]
            S = S - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], S)[:, None, :]
            S = S + bk[:, :, None] * v[:, t, None, :]
            outs.append(np.einsum("nk,nkv->nv", q[:, t], S))
            states.append(S)
        o = np.stack(outs, 1)
        per = np.einsum("ntp,nsp->nts", o, o) / P
        sums[0] = sums[0] + per.sum(0)
        sums[1] = sums[1] + (per ** 2).sum(0)
        if adjoint:   # G_t = g_t q_t^T + G_{t+1} (H Lam)_{t+1}, engine orientation Gs = G^T (d x p)
            g = rng.standard_normal((m, T, P))
            Gs = np.zeros((m, D, P))
            vb, qb = np.zeros((m, T)), np.zeros((m, T))
            for t in reversed(range(T)):
                Gs = Gs + q[:, t, :, None] * g[:, t, None, :]
                vb[:, t] = (beta[:, t, None] ** 2 * np.einsum("nk,nkv->nv", k[:, t], Gs) ** 2).sum(-1)
                qb[:, t] = (np.einsum("nkv,nv->nk", states[t], g[:, t]) ** 2).sum(-1)
                a = alpha[:, t]   # Gs <- Lam H Gs (the transpose of G H Lam)
                Gs = Gs - beta[:, t, None, None] * k[:, t, :, None] * np.einsum("nk,nkv->nv", k[:, t], Gs)[:, None, :]
                Gs = (a[:, :, None] if kda else a[:, None, None]) * Gs
            sums[2] = sums[2] + np.stack([vb.sum(0), qb.sum(0)])
            sums[3] = sums[3] + np.stack([(vb ** 2).sum(0), (qb ** 2).sum(0)])
    n = (NMC // CHUNK) * CHUNK
    mean = sums[0] / n
    se = np.sqrt((sums[1] / n - mean ** 2) / n)
    adj = None
    if adjoint:
        am = sums[2] / n
        adj = am, np.sqrt((sums[3] / n - am ** 2) / n)
    return mean, se, adj


def zmax(pred, mean, se):
    iu = np.tril_indices(T)
    return np.abs((pred - mean)[iu] / se[iu]).max()


def adjoint_transfer(km, gm, dual=True):
    """(70) with sources: W_t = E[G_t^T G_t] = p E[q_t q_t^T] + T*(W_{t+1}), T*(W) = E[A^T W A] = E[Lam H W H Lam]
    = G0 o W - G1 o (M2 W + W M2) + G2 o K4(W); E|vbar_t|^2 = E b^2 <M2, W_t>. dual=False: the forward map
    E[A W A^T] = E[H Lam W Lam H] (the wrong twin for KDA; equal for GDN)."""
    m1, m2, m3, m4 = km
    G, g1, Eb, Eb2 = gm
    Wt = np.zeros((D, D))
    vb = np.zeros(T)
    for t in reversed(range(T)):
        Wt = Wt + P * QQ[t, t]
        vb[t] = Eb2 * np.sum(m2 * Wt)
        if dual:
            Wt = G[0] * Wt - G[1] * (m2 @ Wt + Wt @ m2) + G[2] * np.einsum("ijkl,jk->il", m4, Wt)
        else:
            B = [G[j] * Wt for j in range(3)]
            Wt = B[0] - m2 @ B[1] - B[1] @ m2 + np.einsum("ijkl,jk->il", m4, B[2])
    return vb


for wide in (False, True):
    gate_name = "wide gates" if wide else "engine gates"
    pools = {kda: gate_pool(kda, wide) for kda in (False, True)}
    for kda in (False, True):
        name = ("KDA " if kda else "GDN ") + gate_name
        beta_p, alpha_p = pools[kda]
        gm = gate_moments(beta_p, alpha_p)
        for value_law in ("silu-conv", "AR1"):
            vpool = value_pool(value_law)
            R = np.einsum("ntp,nsp->ts", vpool, vpool) / (POOL * P)
            adjoint = value_law == "silu-conv"
            mean, se, adj = mc(kda, beta_p, alpha_p, vpool, adjoint)
            pred = transfer([KM] * T, [gm] * T, R, QQ)
            z = zmax(pred, mean, se)
            check(f"{name} {value_law}: transfer (10)-(14) = MC on all {T * (T + 1) // 2} (t, s)", z < 4.5,
                  f"max|z| {z:.2f}, max|err|/max {np.abs(pred - mean).max() / np.abs(mean).max():.1e}; "
                  f"E o_31.o_31/p MC {mean[-1, -1]:.5f} +- {se[-1, -1]:.5f} pred {pred[-1, -1]:.5f}; "
                  f"E o_31.o_20/p MC {mean[-1, 20]:.6f} +- {se[-1, 20]:.6f} pred {pred[-1, 20]:.6f}")
            nomix = transfer([KM] * T, [gm] * T, R, QQ, drop_mixed=True)
            if value_law == "AR1" or not wide:      # wide gates forget fast: silu-conv's h barely enters
                check(f"{name} {value_law}: control without the mixed terms M(h) of (11) fires",
                      zmax(nomix, mean, se) > 6, f"max|z| {zmax(nomix, mean, se):.1f}")
            else:
                print(f"INFO {name} {value_law}: without M(h) max|z| {zmax(nomix, mean, se):.1f} (short memory)")
            G, g1, Eb, Eb2 = gm
            naive = ([np.outer(g1[0], g1[0]) * [1, Eb, Eb2][j] for j in range(3)], g1, Eb, Eb2)
            pn = transfer([KM] * T, [naive] * T, R, QQ)
            check(f"{name} {value_law}: control E b^j Ea_a Ea_b for E[b^j a_a a_b] (the 3.4 mistake) fires",
                  zmax(pn, mean, se) > 6, f"max|z| {zmax(pn, mean, se):.1f}")
            if kda:
                g_gdn = gate_moments(pools[False][0], pools[False][1])
                pg = transfer([KM] * T, [g_gdn] * T, R, QQ)
                print(f"INFO {name} {value_law}: a GDN transfer with KDA's marginal decay law: max|z| "
                      f"{zmax(pg, mean, se):.1f}, E o_31.o_31/p {pg[-1, -1]:.5f}")
            if adj is not None:
                am, ase = adj
                vb = adjoint_transfer(KM, gm)
                zv = np.abs((vb - am[0]) / ase[0]).max()
                check(f"{name}: (70) reverse transfer E|vbar_t|^2 = MC, all t (raw, i.i.d. cotangents)", zv < 4,
                      f"max|z| {zv:.2f}; t=0: {vb[0]:.5f} vs {am[0, 0]:.5f} +- {ase[0, 0]:.5f}")
                if kda:
                    vf = adjoint_transfer(KM, gm, dual=False)
                    zf = np.abs((vf - am[0]) / ase[0]).max()
                    print(f"INFO {name}: the forward map E[A W A^T] in place of the dual (70): max|z| {zf:.2f}")
check("silu keys break sign symmetry: E k_i > 0 (5.2)", KM[0].min() > 0.05, f"E k_i = {KM[0].mean():.4f}")
summary()
