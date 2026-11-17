"""Diagonal + low-rank + small structure of the attention score covariance R^l = R_of(C^l) in the tiny pre-norm model.
Setup: B=4, T=32, d_h=8, depth 4, alpha^2=0.5, eps=1e-6; C^{l+1} = C^l + alpha^2 E_heads[P R P^T] (value-integrated)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import re
import sys
import time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from common import A_of, R_of, a_consts  # noqa: E402

B, T, D, L, EPS, ALPHA2 = 4, 32, 8, 4, 1e-6, 0.5
M = B * T
T0 = time.time()
NBIG = int(os.environ.get("NBIG", 400_000))
NSMALL = int(os.environ.get("NSMALL", 40_000))
RGRID = list(range(0, 41))
RSPARSE = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40)
RTAB = (0, 1, 2, 4, 8, 16, 32)


def tprint(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- tokens (copied from ref/first_block.py)
text = open("/usr/share/common-licenses/GPL-3").read().lower()
words = re.findall(r"\w+|[^\w\s]", text)
vocab = {}
wid = np.array([vocab.setdefault(w, len(vocab) + 1) for w in words])


def real_tokens(B_, T_, off=300):
    return np.array([[0] + wid[off + b * (T_ - 1): off + (b + 1) * (T_ - 1)].tolist() for b in range(B_)])


def zipf_tokens(B_, T_, seed):
    r = np.random.default_rng(seed)
    p = np.arange(1, 50304) ** -1.1
    p /= p.sum()
    return np.array([[0] + (1 + r.choice(len(p), T_ - 1, p=p)).tolist() for _ in range(B_)])


def tokens(name):
    return real_tokens(B, T) if name == "real" else zipf_tokens(B, T, 5)


def C0_of(tok):
    f = tok.reshape(-1)
    return (f[:, None] == f[None, :]).astype(float)


# ---------------------------------------------------------------- model
MASK = np.tril(np.ones((T, T), bool))


def mean_pRP(A, R, n, rng, ch=256):
    """E over n heads of P R P^T (M x M), P block diagonal causal softmax of q.k/d, q,k = A Z."""
    out = np.zeros((B, B, T, T))
    done = 0
    while done < n:
        m = min(ch, n - done)
        Y = (A @ rng.standard_normal((M, 2 * m * D))).reshape(M, 2, m, D)
        q = Y[:, 0].transpose(1, 0, 2).reshape(m, B, T, D)
        k = Y[:, 1].transpose(1, 0, 2).reshape(m, B, T, D)
        E = np.where(MASK, q @ k.transpose(0, 1, 3, 2) / D, -np.inf)
        E -= E.max(-1, keepdims=True)
        P = np.exp(E)
        P /= P.sum(-1, keepdims=True)
        Pf = [P[:, c].transpose(1, 0, 2).reshape(T, -1) for c in range(B)]  # (T, m*T)
        for b in range(B):
            PR = (P[:, b] @ R[b * T:(b + 1) * T, :]).reshape(m, T, B, T)
            for c in range(B):
                X = PR[:, :, c, :].transpose(1, 0, 2).reshape(T, -1)
                out[b, c] += X @ Pf[c].T
        done += m
    return out.transpose(0, 2, 1, 3).reshape(M, M) / n


def sim(args):
    name, n, traj = args
    tok = tokens(name)
    rng = np.random.default_rng(1000 * traj + 7 + (name == "zipf") * 500 + n % 997)
    C = C0_of(tok)
    Cs, noise = [C], [0.0]
    for _ in range(L):
        A, R = A_of(C, EPS), R_of(C, EPS)
        ha, hb = mean_pRP(A, R, n // 2, rng), mean_pRP(A, R, n // 2, rng)
        h = (ha + hb) / 2
        h = (h + h.T) / 2
        noise.append(ALPHA2 * np.linalg.norm((ha - hb + (ha - hb).T) / 2, 2) / 2)
        C = C + ALPHA2 * h
        Cs.append(C)
    return args, Cs, noise


# ---------------------------------------------------------------- closed-form head law (score_closure.py (67))
def omega0(a, R):
    return a @ R @ a.T


def omega2(a, Q, K, R, d=D):
    KA, RA = a @ K, a @ R
    aKa = np.einsum("tu,tu->t", a, KA)
    Qd = np.diag(Q)
    bKb = np.diag(K)[None, :] - 2 * KA + aKa[:, None]
    trDK = a @ np.diag(K) - aKa
    g = (Qd / d)[:, None] * a * (bKb - trDK[:, None])
    tr = ((a @ (R * K) @ a.T) - np.einsum("tv,sv,tv->ts", RA, a, KA)
          - np.einsum("su,tu,su->ts", KA, a, RA) + (a @ R @ a.T) * (a @ K @ a.T))
    G = g @ R @ a.T
    return Q / d * tr + 0.5 * (G + G.T)


A_UNI = np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]


def omega_blocks(Rm):
    """Omega_0 + Omega_2 (theta=1) per sequence block, a = uniform causal weights, Q=K=R=diagonal block."""
    res = []
    for b in range(B):
        Rb = Rm[b * T:(b + 1) * T, b * T:(b + 1) * T]
        res.append(omega0(A_UNI, Rb) + omega2(A_UNI, Rb, Rb, Rb))
    return np.array(res)


def sqrtm_psd(C):
    w, Q = np.linalg.eigh(C)
    return (Q * np.sqrt(np.clip(w, 0, None))) @ Q.T


def verify_omega2(Rb, label, N=200_000, batch=2000, seed=3):
    """omega2 vs CRN Monte Carlo of the exact second theta-derivative (as in score_closure.py Part 1)."""
    A = sqrtm_psd(Rb)
    rng = np.random.default_rng(seed)
    RAt = Rb @ A_UNI.T
    s = s2 = 0
    for _ in range(N // batch):
        Q = A @ rng.standard_normal((batch, T, D))
        K = A @ rng.standard_normal((batch, T, D))
        Xm = np.where(MASK, Q @ K.swapaxes(-1, -2) / D, 0.0)
        dev = Xm - (A_UNI * Xm).sum(-1, keepdims=True)
        p1 = A_UNI * dev
        p2 = A_UNI * (dev ** 2 - (A_UNI * dev ** 2).sum(-1, keepdims=True))
        Gm = p2 @ RAt
        x = (Gm + Gm.swapaxes(-1, -2) + 2 * (p1 @ Rb) @ p1.swapaxes(-1, -2)) / 2
        s, s2 = s + x.sum(0), s2 + (x * x).sum(0)
    mean = s / N
    se = np.sqrt(np.maximum(s2 / N - mean ** 2, 0) / N)
    o2 = omega2(A_UNI, Rb, Rb, Rb)
    iu = np.triu_indices(T)
    z = ((o2 - mean) / np.maximum(se, 1e-12))[iu]
    ctrl = omega2(A_UNI, Rb, Rb, Rb) * 0.5
    zc = ((ctrl - mean) / np.maximum(se, 1e-12))[iu]
    tprint(f"omega2 vs MC [{label}] N={N}: max|Omega2|={np.abs(o2).max():.4e} max|diff|={np.abs(o2 - mean).max():.2e} "
           f"max se={se.max():.2e} max|z|={np.abs(z).max():.2f} (<5 {'PASS' if np.abs(z).max() < 5 else 'FAIL'}); "
           f"control Omega2/2 max|z|={np.abs(zc).max():.1f} (must be >8 {'PASS' if np.abs(zc).max() > 8 else 'FAIL'})")


# ---------------------------------------------------------------- fit R ~ D + G + F F^T
def fit(R, r, D, cls=None, mode="none", iters=400, tol=1e-11):
    """Alternating minimisation of ||R - D - G - F F^T||_F; G: none / one scalar gamma * C0 / per-class gamma_k 1_k 1_k^T."""
    G = np.zeros_like(R)
    prev = np.inf
    for _ in range(iters):
        w, V = np.linalg.eigh(R - D - G)
        idx = np.argsort(w)[::-1][:r]
        wk = np.clip(w[idx], 0, None)
        FF = (V[:, idx] * wk) @ V[:, idx].T
        if mode != "none":
            S = R - D - FF
            if mode == "gamma":
                C0m = (cls[:, None] == cls[None, :]).astype(float)
                G = max(0.0, (S * C0m).sum() / C0m.sum()) * C0m
            else:
                G = np.zeros_like(R)
                off = ~np.eye(M, dtype=bool)
                for k in np.unique(cls):
                    ix = np.where(cls == k)[0]
                    if len(ix) > 1:
                        sub = np.ix_(ix, ix)
                        o = off[sub]
                        G[sub] = max(0.0, S[sub][o].mean())
        D = np.diag(np.clip(np.diag(R - G - FF), 0, None))
        res = np.linalg.norm(R - D - G - FF)
        if prev - res < tol * max(res, 1e-300):
            break
        prev = res
    return D, G, FF, R - D - G - FF


def rel(E, R):
    nR = np.linalg.norm(R, 2)
    return np.linalg.norm(E, 2) / nR, np.linalg.norm(E) / np.linalg.norm(R), np.abs(E).max() / nR


def sweep(R, grid, cls=None, mode="none"):
    """returns {r: (D, G, FF, E)} warm-started along grid."""
    D = np.diag(np.diag(R))
    out = {}
    for r in grid:
        D, G, FF, E = fit(R, r, D, cls, mode)
        out[r] = (D, G, FF, E)
    return out


def rstar(vals, grid, thr):
    for r, v in zip(grid, vals):
        if v < thr:
            return r
    return None


def haar_psd(R, rng):
    w = np.clip(np.linalg.eigvalsh(R), 0, None)
    Q, _ = np.linalg.qr(rng.standard_normal((M, M)))
    return (Q * w) @ Q.T


def fmt_r(x):
    return "none" if x is None else str(x)


def analyse(name, Cbars, noises, Csmall):
    """Cbars: layer -> averaged C (big n); Csmall: layer -> averaged C (small n); noises: layer -> dict of floors."""
    lines = []
    P = lines.append
    tok = tokens(name)
    cls = tok.reshape(-1)
    summary = []
    for l in range(L + 1):
        C = Cbars[l]
        R = R_of(C, EPS)
        nR = np.linalg.norm(R, 2)
        a1 = a_consts(M, C.diagonal().min(), EPS)[1]
        nz = noises[l]
        P(f"\n===== [{name}] layer l={l}: ||R||_op={nR:.4f} ||R||_F={np.linalg.norm(R):.4f} c0=min diag C={C.diagonal().min():.4f} a1={a1:.4f}")
        P(f"  noise floors (op, relative to ||R||_op): traj-diff/2 = {nz['traj']:.3e}  split-half(one-layer increment, alpha^2) = {nz['split']:.3e}")
        ev = np.sort(np.linalg.eigvalsh(R))[::-1]
        P("  eig(R) top20: " + " ".join(f"{x:.3f}" for x in ev[:20]))
        P(f"  eig(R) idx 20,30,40,60,80,100,127: " + " ".join(f"{ev[i]:.2e}" for i in (20, 30, 40, 60, 80, 100, 127)))
        fits = sweep(R, RGRID)
        rows = {r: rel(fits[r][3], R) for r in RGRID}
        eop = np.array([rows[r][0] for r in RGRID])
        mono = bool(np.all(np.diff([np.linalg.norm(fits[r][3]) for r in RGRID]) <= 1e-9 * np.linalg.norm(R)))
        P(f"  Frobenius residual monotone non-increasing in r: {mono}")
        P("  r | ||E||op/||R||op  ||E||F/||R||F  max|E|/||R||op | a1*||E||op(abs)")
        for r in RTAB + (20, 40):
            P(f"  {r:2d} | {rows[r][0]:.3e}   {rows[r][1]:.3e}   {rows[r][2]:.3e} | {a1 * rows[r][0] * nR:.3e}")
        a1E = a1 * eop * nR
        r_a1 = rstar(a1E, RGRID, 1e-3)
        r_rel = rstar(eop, RGRID, 1e-3)
        r_noise = rstar(eop, RGRID, max(nz["traj"], 1e-300) if nz["traj"] > 0 else 1e-12)
        # head law
        Om = omega_blocks(R)
        mO = np.abs(Om).max()
        dO = np.array([np.abs(omega_blocks(fits[r][0] + fits[r][2]) - Om).max() / mO for r in RGRID])
        r_om = rstar(dO, RGRID, 1e-3)
        P("  r | max|dOmega|/max|Omega| (D_r + F_r F_r^T replaces R, Omega0+Omega2 per block)")
        P("   " + "  ".join(f"r={r}:{dO[r]:.2e}" for r in RTAB + (20, 40)))
        P(f"  r*(a1*||E||op<1e-3)={fmt_r(r_a1)}  r*(||E||op/||R||op<1e-3)={fmt_r(r_rel)}  r*(dOmega/Omega<1e-3)={fmt_r(r_om)}  r(||E||op <= noise)={fmt_r(r_noise)}")
        for r in (0, 4, 16):
            D_ = fits[r][0]
            w = np.sort(np.linalg.eigvalsh(R - D_))[::-1]
            P(f"  eig(R-D_{r}) top20: " + " ".join(f"{x:.3f}" for x in w[:20]))
            P(f"  eig(R-D_{r}) idx 20,30,40,60,80,100,127: " + " ".join(f"{w[i]:.2e}" for i in (20, 30, 40, 60, 80, 100, 127)))
        # small head count
        Rs = R_of(Csmall[l], EPS)
        nRs = np.linalg.norm(Rs, 2)
        a1s = a_consts(M, Csmall[l].diagonal().min(), EPS)[1]
        fs = sweep(Rs, RGRID)
        es = np.array([rel(fs[r][3], Rs)[0] for r in RGRID])
        P(f"  small head count (n={NSMALL}): noise traj-diff/2 = {noises[l]['traj_small']:.3e}; ||E_r||op/||R||op at r=0,1,2,4,8,16,32: "
          + " ".join(f"{es[r]:.3e}" for r in RTAB)
          + f"; r*(a1||E||<1e-3)={fmt_r(rstar(a1s * es * nRs, RGRID, 1e-3))}; r(||E||op<=noise_small)={fmt_r(rstar(es, RGRID, noises[l]['traj_small'] if noises[l]['traj_small'] > 0 else 1e-12))}")
        # token-identity-exact variants
        gr = {}
        for mode in ("gamma", "classgamma"):
            fg = sweep(R, RSPARSE, cls, mode)
            eg = {r: rel(fg[r][3], R)[0] for r in RSPARSE}
            P(f"  mode={mode}: gamma(s)={'%.4f' % (fg[0][1][0, :].max()) if mode == 'gamma' else 'per class'}; ||E_r||op/||R||op: "
              + " ".join(f"r={r}:{eg[r]:.2e}" for r in RSPARSE))
            gr[mode] = rstar([eg[r] * a1 * nR for r in RSPARSE], RSPARSE, 1e-3)
            gom = np.array([np.abs(omega_blocks(fg[r][0] + fg[r][1] + fg[r][2]) - Om).max() / mO for r in RSPARSE])
            P(f"     dOmega/Omega: " + " ".join(f"r={r}:{gom[i]:.2e}" for i, r in enumerate(RSPARSE)))
            gr[mode + "_om"] = rstar(gom, RSPARSE, 1e-3)
        P(f"  token-class variants r*(a1||E||<1e-3): gamma={fmt_r(gr['gamma'])} classgamma={fmt_r(gr['classgamma'])}; r*(dOmega<1e-3): gamma={fmt_r(gr['gamma_om'])} classgamma={fmt_r(gr['classgamma_om'])}")
        # control: Haar eigenvectors, same spectrum
        rng = np.random.default_rng(99 + l)
        Rc = haar_psd(R, rng)
        fc = sweep(Rc, RGRID)
        ec = np.array([rel(fc[r][3], Rc)[0] for r in RGRID])
        P(f"  CONTROL (random eigenvectors, same spectrum): ||E_r||op/||R||op: " + " ".join(f"r={r}:{ec[r]:.3e}" for r in RTAB)
          + f"; r*(a1||E||<1e-3)={fmt_r(rstar(a1 * ec * nR, RGRID, 1e-3))}  r*(rel<1e-3)={fmt_r(rstar(ec, RGRID, 1e-3))}")
        summary.append((l, [rows[r][0] for r in RTAB], r_a1, r_om, nz["traj"], nz["traj_small"], gr, r_rel))
    return "\n".join(lines), summary


def analyse_task(args):
    return analyse(*args)


if __name__ == "__main__":
    tprint(f"NBIG={NBIG} NSMALL={NSMALL} M={M} d={D} L={L} alpha2={ALPHA2} eps={EPS}")
    # ---- verify omega2 once
    tok = real_tokens(B, T)
    C = C0_of(tok)
    C1 = C + ALPHA2 * mean_pRP(A_of(C, EPS), R_of(C, EPS), 20000, np.random.default_rng(5))
    Rb = R_of(C1, EPS)[:T, :T]
    verify_omega2(Rb, "real tokens, block 0 of R^1 (20k-head C^1)")
    # ---- simulate
    tasks = [(nm, NBIG, t) for nm in ("real", "zipf") for t in (0, 1)] + [(nm, NSMALL, t) for nm in ("real", "zipf") for t in (0, 1)]
    tasks.sort(key=lambda a: -a[1])
    with mp.get_context("fork").Pool(2) as pool:
        res = {}
        for args, Cs, nz in pool.imap_unordered(sim, tasks):
            res[args] = (Cs, nz)
            tprint(f"sim done {args}")
        out = {}
        jobs = []
        for nm in ("real", "zipf"):
            Cb, Cs_, nzs = {}, {}, {}
            r0, r1 = res[(nm, NBIG, 0)], res[(nm, NBIG, 1)]
            s0, s1 = res[(nm, NSMALL, 0)], res[(nm, NSMALL, 1)]
            noises = {}
            for l in range(L + 1):
                Cb[l] = (r0[0][l] + r1[0][l]) / 2
                Cs_[l] = (s0[0][l] + s1[0][l]) / 2
                Ra, Rbb = R_of(r0[0][l], EPS), R_of(r1[0][l], EPS)
                Rsa, Rsb = R_of(s0[0][l], EPS), R_of(s1[0][l], EPS)
                noises[l] = dict(traj=np.linalg.norm(Ra - Rbb, 2) / 2 / np.linalg.norm(R_of(Cb[l], EPS), 2),
                                 traj_small=np.linalg.norm(Rsa - Rsb, 2) / 2 / np.linalg.norm(R_of(Cs_[l], EPS), 2),
                                 split=(r0[1][l] + r1[1][l]) / 2 / np.linalg.norm(R_of(Cb[l], EPS), 2) / (2 ** 0.5))
            jobs.append((nm, Cb, noises, Cs_))
        for nm, (txt, summ) in zip(("real", "zipf"), pool.map(analyse_task, jobs)):
            print(txt, flush=True)
            out[nm] = summ
    print("\n\n######## SUMMARY (averaged over two independent trajectories of NBIG heads/layer)")
    print("columns: l | ||E_r||op/||R||op for r=" + ",".join(map(str, RTAB)) + " | r*(a1||E||<1e-3) | r*(dOmega<1e-3) | noise(traj/2, big) | noise(small) | r*(rel<1e-3)")
    for nm in out:
        print(f"-- {nm}")
        for l, e, ra, ro, nb, ns, gr, rr in out[nm]:
            print(f"{l} | " + " ".join(f"{x:.2e}" for x in e) + f" | {fmt_r(ra)} | {fmt_r(ro)} | {nb:.2e} | {ns:.2e} | {fmt_r(rr)}"
                  f" | tokclass r*(a1E): gamma={fmt_r(gr['gamma'])} classgamma={fmt_r(gr['classgamma'])}")
    tprint("done")
