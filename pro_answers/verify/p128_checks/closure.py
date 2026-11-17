"""The engine question: on the executed GDN / KDA block (DeltaMixer: random-tap width-4 conv on q, k, v, silu, L2 norm,
sigmoid beta, exp(-5 sigmoid(. - 4)) decay, gated delta rule, per-head RMS eps 1e-6), d_k = d_v = 8, T = 32, how far
are the answer's cheap pieces from the truth (MC)?
  IP   : the independent-packet transfer (10)-(14) with the true per-position marginal laws of (k_t, gates) and the true
         query pair law / value second moments (exact if keys and gates were independent over positions);
  RMS1 : Gaussian value elimination + second-moment closure, E[y_t . y_s]/p ~ psi_8(F_ts / sqrt(F_tt F_ss)) (55);
  RMS2 : Gaussian value elimination per head, E psi_8(rho_ts(head)) with Gamma = l^T R l (5), (60) (exact for Gaussian
         centred values: checked against an MC with such values);
  ADJ  : (70) with the RMS Jacobian read independent of the scan (source E tr J_t^2), for E|vbar_t|^2.
Scenarios: block 0 distinct tokens (random taps; fixed taps 1/2), block 0 with repeated tokens (Zipf over 24 ids),
deeper (C = 0.5 I + 0.5 J; AR(1) 0.7)."""
import sys
import time
import numpy as np
from scipy import special
from common import (D, P, W, RMS_EPS, check, summary, silu, sigmoid, decay_map, l2, conv, key_moments, gate_moments,
                    transfer)

rng = np.random.default_rng(12801)
T = 32
NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
CH = 10_000
SCEN = sys.argv[2].split(",") if len(sys.argv) > 2 else ["distinct", "fixedtaps", "repeats", "factor", "ar1"]


def psi8(rho):
    n = np.arange(60)
    coef = np.exp(2 * special.gammaln(n + 0.5) - 2 * special.gammaln(0.5) - special.gammaln(n + 5) + special.gammaln(5)
                  - special.gammaln(n + 1))
    rho = np.clip(rho, -1, 1)
    return 1225 * np.pi / 4096 * rho * np.polyval(coef[::-1], rho ** 2)


def chol_of(scen):
    t = np.arange(T)
    if scen == "factor":
        return np.linalg.cholesky(0.5 * np.eye(T) + 0.5 + 1e-12 * np.eye(T))
    if scen == "ar1":
        return np.linalg.cholesky(0.7 ** np.abs(np.subtract.outer(t, t)))
    return np.eye(T)


def preact(scen, m, ch, tokens):
    """(m, T, ch) preactivations of one projection."""
    if scen == "repeats":
        table = rng.standard_normal((m, 24, ch))
        return table[np.arange(m)[:, None], tokens]
    return np.einsum("ts,nsc->ntc", chol_of(scen), rng.standard_normal((m, T, ch)))


def taps(scen, m):
    if scen == "fixedtaps":
        return np.full((m, D, W), 0.5)
    return rng.standard_normal((m, D, W)) / np.sqrt(W)


def draw(scen, kda, m, tokens=None, part="all"):
    if scen == "repeats" and tokens is None:
        tokens = zipf_tokens(m)
    k = l2(silu(conv(preact(scen, m, D, tokens), taps(scen, m))))
    beta = sigmoid(preact(scen, m, 1, tokens)[..., 0])
    alpha = decay_map(preact(scen, m, D if kda else 1, tokens))
    alpha = alpha if kda else alpha[..., 0]
    if part == "packets":
        return k, beta, alpha
    q = l2(silu(conv(preact(scen, m, D, tokens), taps(scen, m))))
    v = silu(conv(preact(scen, m, P, tokens), taps(scen, m)))
    return q, k, v, beta, alpha


def zipf_tokens(m):
    w = 1 / np.arange(1, 25) ** 1.1
    return rng.choice(24, size=(m, T), p=w / w.sum())


def run_mc(scen, kda, gauss_values=None):
    """Truth: F = E o.o/p, Y = E y.y/p, adjoint E|vbar|^2, E|kbar|^2, E betabar^2, E|qbar|^2 (cotangent g ~ N(0, I) on y),
    E tr J_t^2, E|S_t|^2 / p, RMS2's E psi_8(rho_head) and l-based Gamma."""
    acc = {}

    def add(key, x):
        s, s2 = acc.get(key, (0, 0))
        acc[key] = (s + x.sum(0), s2 + (x ** 2).sum(0))
    for _ in range(NMC // CH):
        q, k, v, beta, alpha = draw(scen, kda, CH)
        if gauss_values is not None:
            v = np.einsum("ts,nsp->ntp", gauss_values, rng.standard_normal((CH, T, P)))
        S = np.zeros((CH, D, P))
        L = np.zeros((CH, D, T))          # the value-history coefficients (4): S = L V
        states, outs, ells = [S], [], []
        for t in range(T):
            a = alpha[:, t]
            dec = a[:, :, None] if kda else a[:, None, None]
            bk = beta[:, t, None] * k[:, t]
            S = dec * S
            S = S - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], S)[:, None, :] + bk[:, :, None] * v[:, t, None, :]
            L = dec * L
            L = L - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], L)[:, None, :]
            L[:, :, t] += bk
            states.append(S)
            outs.append(np.einsum("nk,nkv->nv", q[:, t], S))
            ells.append(np.einsum("nk,nks->ns", q[:, t], L))
        o = np.stack(outs, 1)
        r = np.sqrt((o ** 2).mean(-1, keepdims=True) + RMS_EPS)
        y = o / r
        add("F", np.einsum("ntp,nsp->nts", o, o) / P)
        add("Y", np.einsum("ntp,nsp->nts", y, y) / P)
        add("S2", np.stack([(s ** 2).sum((1, 2)) / P for s in states[1:]], 1))
        ell = np.stack(ells, 1)                                       # (n, T, T): l_t padded
        add("ell", ell)
        store = acc.setdefault("_ell_store", [])
        if len(store) * CH < 50_000:
            store.append(ell)
        g = rng.standard_normal((CH, T, P))
        ob = g / r - o * (o * g).sum(-1, keepdims=True) / (P * r ** 3)   # J_eps g, J symmetric (73)
        x = (o ** 2).sum(-1) / (P * r[..., 0] ** 2)                      # tr J^2 = (p - 2x + x^2) / r^2
        add("trJ2", (P - 2 * x + x ** 2) / r[..., 0] ** 2)
        Gs = np.zeros((CH, D, P))
        vb, kb, bb, qb = (np.zeros((CH, T)) for _ in range(4))
        for t in reversed(range(T)):
            Gs = Gs + q[:, t, :, None] * ob[:, t, None, :]
            Y = states[t]
            a = alpha[:, t]
            U = (a[:, :, None] if kda else a[:, None, None]) * Y
            Gk = np.einsum("nk,nkv->nv", k[:, t], Gs)
            e = v[:, t] - np.einsum("nk,nkv->nv", k[:, t], U)
            vb[:, t] = (beta[:, t, None] ** 2 * Gk ** 2).sum(-1)
            bb[:, t] = (e * Gk).sum(-1) ** 2
            kb[:, t] = (beta[:, t, None] ** 2 * (np.einsum("nkv,nv->nk", Gs, e) - np.einsum("nkv,nv->nk", U, Gk)) ** 2).sum(-1)
            qb[:, t] = (np.einsum("nkv,nv->nk", states[t + 1], ob[:, t]) ** 2).sum(-1)
            Gs = Gs - beta[:, t, None, None] * k[:, t, :, None] * Gk[:, None, :]
            Gs = (a[:, :, None] if kda else a[:, None, None]) * Gs
        for key, x in (("vbar", vb), ("kbar", kb), ("bbar", bb), ("qbar", qb)):
            add(key, x)
    n = (NMC // CH) * CH
    out = {key: (s / n, np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0) / n)) for key, (s, s2) in
           ((key, val) for key, val in acc.items() if key[0] != "_")}
    out["_ell"] = np.concatenate(acc["_ell_store"])
    return out


def marginal_moments(scen, kda, n=1_000_000):
    """Per-position marginal moments of (k_t, gates): the IP closure's inputs. Positions 0, 1, 2 see the conv's zero
    padding; from 3 on every scenario's marginal law is stationary (position 3 stands for all)."""
    acc = [[0, 0, 0, 0] for _ in range(4)]
    betas, alphas = [], []
    reps = n // 50_000
    for _ in range(reps):
        k, beta, alpha = draw(scen, kda, 50_000, part="packets")
        for c in range(4):
            for i, x in enumerate(key_moments(k[:, c])):
                acc[c][i] = acc[c][i] + x / reps
        betas.append(beta[:, 3:].reshape(-1)[:20_000])
        alphas.append(alpha[:, 3:].reshape(-1, *alpha.shape[2:])[:20_000])
    gm = gate_moments(np.concatenate(betas), np.concatenate(alphas))
    return [tuple(acc[min(t, 3)]) for t in range(T)], [gm] * T


def path_moments(scen, n=400_000):
    """Query pair law E[q_t q_s^T] and raw value moments E[v_t,a v_u,a] (independent of the scan in every scenario)."""
    Qq, R = 0, 0
    for _ in range(n // 50_000):
        tokens = zipf_tokens(50_000) if scen == "repeats" else None
        q, _, v, _, _ = draw(scen, False, 50_000, tokens)
        Qq = Qq + np.einsum("ntd,nse->tsde", q, q, optimize=True) / n
        R = R + np.einsum("ntp,nsp->ts", v, v) / (n * P)
    return Qq, R


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


iu = np.tril_indices(T, -1)
for scen in SCEN:
    for kda in (False, True):
        if scen not in ("distinct", "factor") and kda:
            continue
        name = f"{'KDA' if kda else 'GDN'} {scen}"
        t0 = time.time()
        mc = run_mc(scen, kda)
        tmc = time.time() - t0
        F, Fse = mc["F"]
        Y, Yse = mc["Y"]
        km, gm = marginal_moments(scen, kda)
        Qq, R = path_moments(scen)
        t0 = time.time()
        ip = transfer(km, gm, R, Qq)
        tip = time.time() - t0
        dg = np.diag(F)
        zd = np.abs((np.diag(ip) - dg) / np.diag(Fse))
        print(f"== {name}: MC {NMC} heads {tmc:.0f}s; IP transfer {tip:.2f}s", flush=True)
        print(f"   F_tt (MC): t=0 {dg[0]:.5f} t=3 {dg[3]:.5f} t=31 {dg[-1]:.5f}; IP: {ip[0, 0]:.5f} {ip[3, 3]:.5f} "
              f"{ip[-1, -1]:.5f}; F_31,30 {F[-1, -2]:.5f} IP {ip[-1, -2]:.5f}; F_31,0 {F[-1, 0]:.6f} IP {ip[-1, 0]:.6f}")
        print(f"   IP rel err: diag max {np.abs(np.diag(ip) / dg - 1).max():.3%} (max|z| {zd.max():.1f}); "
              f"off-diag max |err| / F_tt {(np.abs(ip - F)[iu] / np.sqrt(np.outer(dg, dg))[iu]).max():.3%}; "
              f"MC se/F_tt {np.max(np.diag(Fse) / dg):.2%}", flush=True)
        check(f"{name}: IP transfer (exact only for independent packets) vs MC, diag", True,
              f"max rel err {np.abs(np.diag(ip) / dg - 1).max():.3%}, max|z| {zd.max():.1f}")
        rho = F / np.sqrt(np.outer(dg, dg))
        r1 = psi8(rho)
        print(f"   RMS truth Y_31,30 {Y[-1, -2]:.5f} +- {Yse[-1, -2]:.5f}, Y_31,0 {Y[-1, 0]:.5f}, Y_tt min {np.diag(Y).min():.5f}; "
              f"RMS1 psi8(rho) {r1[-1, -2]:.5f}, {r1[-1, 0]:.5f}; max|RMS1 - Y| off-diag "
              f"{np.abs(r1 - Y)[iu].max():.4f} (max|Y| off {np.abs(Y[iu]).max():.4f})", flush=True)
        check(f"{name}: RMS1 (second-moment closure) error", True,
              f"max|psi8(rho_F) - Y| over t>s {np.abs(r1 - Y)[iu].max():.4f}, at max |Y_ts| {np.abs(Y[iu]).max():.4f}")
        ell = mc["_ell"]
        Gam = np.einsum("nta,ab,nsb->nts", ell, R, ell)
        gd = np.sqrt(np.einsum("ntt->nt", Gam))
        r2 = psi8(Gam / (gd[:, :, None] * gd[:, None, :] + 1e-300)).mean(0)
        print(f"   RMS2 E psi8(rho_head) {r2[-1, -2]:.5f}, {r2[-1, 0]:.5f}; max|RMS2 - Y| off-diag {np.abs(r2 - Y)[iu].max():.4f}",
              flush=True)
        check(f"{name}: RMS2 (Gaussian-value elimination per head) error", True,
              f"max|E psi8(rho_head) - Y| over t>s {np.abs(r2 - Y)[iu].max():.4f}")
        if scen == "distinct" and not kda:     # RMS2 exact for Gaussian centred values with covariance R x I_p
            Lr = np.linalg.cholesky(R + 1e-12 * np.eye(T))
            mg = run_mc(scen, kda, gauss_values=Lr)
            Yg, Ygse = mg["Y"]
            ellg = mg["_ell"]
            Gg = np.einsum("nta,ab,nsb->nts", ellg, R, ellg)
            gg = np.sqrt(np.einsum("ntt->nt", Gg))
            r2g = psi8(Gg / (gg[:, :, None] * gg[:, None, :] + 1e-300))
            z = np.abs(r2g.mean(0) - Yg)[iu] / np.sqrt(Ygse[iu] ** 2 + (r2g.std(0)[iu] / np.sqrt(len(r2g))) ** 2)
            check(f"{name}: (5)+(60) exact with Gaussian centred values (MC y vs E psi8 over heads)", z.max() < 4.5,
                  f"max|z| {z.max():.2f}; Y_31,30 {Yg[-1, -2]:.5f} vs {r2g.mean(0)[-1, -2]:.5f}")
            print(f"   silu values vs Gaussian-matched values: max|Y_silu - Y_gauss| off-diag {np.abs(Y - Yg)[iu].max():.4f}",
                  flush=True)
        trJ2 = mc["trJ2"][0]
        vb, vbse = mc["vbar"]
        m1, m2, m3, m4 = km[-1]
        Wt = np.zeros((D, D))
        cl = np.zeros(T)
        for t in reversed(range(T)):
            Wt = Wt + trJ2[t] * Qq[t, t]
            G, g1, Eb, Eb2 = gm[t]
            m2 = km[t][1]
            cl[t] = Eb2 * np.sum(m2 * Wt)
            Wt = G[0] * Wt - G[1] * (m2 @ Wt + Wt @ m2) + G[2] * np.einsum("ijkl,jk->il", km[t][3], Wt)
        qcl = trJ2 * mc["S2"][0]
        qb = mc["qbar"][0]
        print(f"   ADJ E|vbar_t|^2 MC t=0 {vb[0]:.4f} t=16 {vb[16]:.4f} t=31 {vb[-1]:.4f}; closure {cl[0]:.4f} {cl[16]:.4f} "
              f"{cl[-1]:.4f}; max rel {np.abs(cl / vb - 1).max():.2%}; E|qbar_t|^2 MC t=0 {qb[0]:.1f} t=31 {qb[-1]:.3f}, "
              f"J-independent closure {qcl[0]:.1f} {qcl[-1]:.3f}; E|kbar|^2 t=0 {mc['kbar'][0][0]:.1f} t=31 "
              f"{mc['kbar'][0][-1]:.3f}; E betabar^2 t=31 {mc['bbar'][0][-1]:.4f}", flush=True)
        check(f"{name}: ADJ closure error, E|vbar_t|^2", True, f"max rel err {np.abs(cl / vb - 1).max():.2%}")
        check(f"{name}: J-independence closure error, E|qbar_t|^2", True, f"max rel err {np.abs(qcl / qb - 1).max():.2%}")
summary()
