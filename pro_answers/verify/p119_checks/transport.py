"""P119 sections 2 and 4 vs brute force on a tiny 2-block pre-norm attention transformer (float64).

Run: python transport.py > transport.log
Conventions: x^{l+1} = x^l + alpha * y_l, y_l = W_o concat(heads); K_{a,s} = dz_a/dy_s (y before alpha, as P119 2.1 states);
Pi_{(a,s),(i,s')} = <K_as, K_is'>_F / n.  W ~ N(0, sigma_b^2 / fan_in).
"""
import sys
import time
import numpy as np
import torch
from scipy import integrate, interpolate, stats

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
FAILS = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---------------------------------------------------------------- shared constants
EPS, ALPHA = 0.1, 0.7
SIG2 = dict(q=1.5, k=0.8, v=1.2, o=2.0)
TOKENS = np.array([[0, 1, 2, 3], [1, 4, 0, 5], [2, 6, 7, 1]])  # seq 0,1 train; seq 2 held-out
BS, T = TOKENS.shape
R = BS * T
TRAIN = np.arange(0, 2 * T)
HELD = np.arange(2 * T, R)
TOKEQ = (TOKENS.reshape(-1)[:, None] == TOKENS.reshape(-1)[None, :]).astype(float)
SEQ = np.repeat(np.arange(BS), T)
POS = np.tile(np.arange(T), BS)
KCLS = 3
rng0 = np.random.default_rng(7)
CLS = rng0.integers(0, KCLS, R)
W_ROW = np.where(np.isin(np.arange(R), TRAIN), 1.0 / len(TRAIN), 0.0)
RR = (CLS[:, None] == CLS[None, :]) - 1.0 / KCLS  # r_i . r_j
UUT = W_ROW[:, None] * W_ROW[None, :] * RR  # (U U^T)_{ij}, zero on held-out rows
Uk = np.zeros((R, KCLS))
for i in TRAIN:
    Uk[i] = W_ROW[i] * (1.0 / KCLS - np.eye(KCLS)[CLS[i]])
CPOP0 = TOKEQ / (1 + EPS)  # population Gram of N(x^0)


# ---------------------------------------------------------------- model
def rms(X):
    return X / torch.sqrt((X * X).mean(-1, keepdim=True) + EPS)


def make_params(n, dh, dv, seed):
    g = torch.Generator().manual_seed(seed)
    H = n // dh
    P = dict(E=torch.randn(8, n, generator=g))
    for l in (1, 2):
        P[f"q{l}"] = torch.randn(H * dh, n, generator=g) * np.sqrt(SIG2["q"] / n)
        P[f"k{l}"] = torch.randn(H * dh, n, generator=g) * np.sqrt(SIG2["k"] / n)
        P[f"v{l}"] = torch.randn(H * dv, n, generator=g) * np.sqrt(SIG2["v"] / n)
        P[f"o{l}"] = torch.randn(n, H * dv, generator=g) * np.sqrt(SIG2["o"] / (H * dv))
    return P


def heads(N, Wq, Wk, Wv, dh, dv):
    n = N.shape[-1]
    H = Wq.shape[0] // dh
    q = (N @ Wq.T).view(BS, T, H, dh)
    k = (N @ Wk.T).view(BS, T, H, dh)
    v = (N @ Wv.T).view(BS, T, H, dv)
    sc = torch.einsum("bthd,buhd->bhtu", q, k) / dh
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    p = torch.softmax(sc.masked_fill(mask, -torch.inf), -1)
    o = torch.einsum("bhtu,buhc->bthc", p, v)
    return q, k, v, p, o


def block(X, P, l, dh, dv):
    q, k, v, p, o = heads(rms(X), P[f"q{l}"], P[f"k{l}"], P[f"v{l}"], dh, dv)
    return o.reshape(BS, T, -1) @ P[f"o{l}"].T


def forward(P, dh, dv, Y1=None):
    X0 = P["E"][torch.as_tensor(TOKENS)]
    if Y1 is None:
        Y1 = block(X0, P, 1, dh, dv)
    X1 = X0 + ALPHA * Y1
    X2 = X1 + ALPHA * block(X1, P, 2, dh, dv)
    return X0, Y1, X1, X2, rms(X2)


# ---------------------------------------------------------------- explicit K = dz/dy (block-1 output) by exact linearisation
def kmats(P, dh, dv, proj=True):
    """Returns pair list [(a, s)] and K[(a,s)] (n_in x n_out) = dz_a/dy_s, rows = basis directions of y_s."""
    X0, Y1, X1, X2, Z = forward(P, dh, dv)
    n = X0.shape[-1]
    X1f, X2f = X1.reshape(R, n), X2.reshape(R, n)
    s1 = torch.sqrt((X1f ** 2).mean(-1) + EPS)
    s2 = torch.sqrt((X2f ** 2).mean(-1) + EPS)
    q, k, v, p, o = heads(rms(X1), P["q2"], P["k2"], P["v2"], dh, dv)
    H = q.shape[2]
    Wo = P["o2"]
    pairs = [(a, s) for a in range(R) for s in range(R) if SEQ[a] == SEQ[s] and POS[s] <= POS[a]]
    idx = {pr: m for m, pr in enumerate(pairs)}
    Kst = torch.empty(len(pairs), n, n)
    eye = torch.eye(n)
    for r0 in range(R):
        b, t0 = SEQ[r0], POS[r0]
        x, sg = X1f[r0], s1[r0]

        def dproj(W, w):
            # rows k: d(W N(x1_{r0}))/d y_{r0,k}, with d x1 = alpha * e_k
            base = W.T.clone()
            if proj:
                base -= torch.outer(x, x @ W.T) / (n * sg ** 2)
            return (ALPHA / sg * base).view(n, H, w)

        dq, dk, dvv = dproj(P["q2"], dh), dproj(P["k2"], dh), dproj(P["v2"], dv)
        qb, kb, vb, pb = q[b], k[b], v[b], p[b]
        ds = torch.zeros(n, H, T, T)
        ds[:, :, t0, : t0 + 1] += torch.einsum("khd,uhd->khu", dq, kb[: t0 + 1]) / dh
        ds[:, :, t0:, t0] += torch.einsum("thd,khd->kht", qb[t0:], dk) / dh
        dp = pb * (ds - (pb * ds).sum(-1, keepdim=True))
        do = torch.einsum("khtu,uhc->kthc", dp, vb)
        do[:, t0:] += torch.einsum("ht,khc->kthc", pb[:, t0:, t0], dvv)
        for t in range(t0, T):
            r = b * T + t
            dX2 = ALPHA * (do[:, t].reshape(n, H * dv) @ Wo.T)
            if t == t0:
                dX2 += ALPHA * eye
            x2, sg2 = X2f[r], s2[r]
            dZ = dX2.clone()
            if proj:
                dZ -= torch.outer(dX2 @ x2, x2) / (n * sg2 ** 2)
            Kst[idx[(r, r0)]] = dZ / sg2
        del ds, dp, do
    return pairs, Kst, dict(X0=X0, X1=X1f, X2=X2f, s1=s1, s2=s2, H=H)


def pi_from_K(pairs, Kst):
    n = Kst.shape[1]
    Kf = Kst.view(len(pairs), -1)
    G = (Kf @ Kf.T).numpy() / n
    Pi = np.zeros((R, R, R, R))
    for m1, (a, s) in enumerate(pairs):
        for m2, (i, t) in enumerate(pairs):
            Pi[a, s, i, t] = G[m1, m2]
    return Pi


# ---------------------------------------------------------------- head Jacobians (2.6)-(2.8), block-diag over sequences
def head_J(q, k, v, p, o, dh, invd=True, omit_o=False):
    """q,k:(BS,T,H,dh) v,o:(BS,T,H,dv) p:(BS,H,T,T) -> dict b -> (H, j, R, R, c), J[...,s,u,c] = do_s,c / da^b_{u,j}."""
    sc = 1.0 / dh if invd else 1.0
    oo = 0 * o if omit_o else o
    BSn, Tn, H, dv = v.shape
    vmo = v[:, None, :, :, :] - oo[:, :, None, :, :]  # (b, s, w, h, c): v_w - o_s
    Jq_diag = sc * torch.einsum("bhsw,bwhj,bswhc->bhjsc", p, k, vmo)  # u = s
    eyeT = torch.eye(Tn)
    Jq = torch.einsum("bhjsc,su->bhjsuc", Jq_diag, eyeT)
    Jk = sc * torch.einsum("bshj,bhsu,bsuhc->bhjsuc", q, p, vmo)
    Jv = torch.einsum("bhsu,jc->bhjsuc", p, torch.eye(dv))
    out = {}
    for name, J in (("q", Jq), ("k", Jk), ("v", Jv)):
        F = torch.zeros(H, J.shape[2], R, R, dv)
        for b in range(BSn):
            sl = slice(b * Tn, (b + 1) * Tn)
            F[:, :, sl, sl, :] = J[b]
        out[name] = F.numpy()
    return out


# ---------------------------------------------------------------- L_e and helpers
_LCACHE = {}


def make_L(e):
    if e not in _LCACHE:
        _LCACHE[e] = _make_L(e)
    return _LCACHE[e]


def _make_L(e):
    if e == 0:
        return lambda v: np.sqrt(2 / np.pi) / np.sqrt(v)
    ts = np.logspace(-6, 6, 2400)
    phi = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)

    def Kq(t):
        f = lambda x: 2 * t / (x + t) ** 2 * phi(x)
        cut = min(20 * t, 12.0)
        return (integrate.quad(f, 0, cut, epsabs=0, epsrel=1e-12, limit=400)[0]
                + integrate.quad(f, cut, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0])
    Kt = np.array([Kq(t) for t in ts])
    sp = interpolate.CubicSpline(np.log(ts), np.log(Kt))

    def L(v):
        v = np.asarray(v, float)
        t = np.clip(e / np.sqrt(v), ts[0], ts[-1])
        return np.exp(sp(np.log(t))) / np.sqrt(v)
    return L


def L_quad(v, e):
    if e == 0:
        return np.sqrt(2 / np.pi / v)
    f = lambda z: 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * e / (e + np.sqrt(v) * z) ** 2
    return integrate.quad(f, 0, np.inf, epsabs=0, epsrel=1e-12)[0]


def psd_sqrt(C):
    w, V = np.linalg.eigh(C)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def mu(z):
    if z == 0:
        return 1.0
    return integrate.quad(lambda w: np.exp(-w) * w * w / (w * w + z * z), 0, np.inf, epsabs=0, epsrel=1e-12)[0]


def det_weights(A, C, e, project=False):
    """(3.2): returns W with I(A,B,C) = tr(B W). W = c* C^{1/2} [int mu det^{-1/2} (I+2s^2M)^{-1}] C^{1/2}; project -> (3.5)."""
    Ch = psd_sqrt(C)
    M = Ch @ A @ Ch
    lam, V = np.linalg.eigh(M)
    lam = np.clip(lam, 0, None)
    act = lam > 1e-10 * lam.max()
    cst = 2 * np.sqrt(2) / np.pi
    wk = np.zeros(len(lam))
    for kk in range(len(lam)):
        if project and not act[kk]:
            continue
        f = lambda s: cst * mu(np.sqrt(2) * e * s) * np.prod((1 + 2 * s * s * lam[act]) ** -0.5) / (1 + 2 * s * s * lam[kk])
        wk[kk] = integrate.quad(f, 0, np.inf, epsabs=0, epsrel=1e-10, limit=400)[0]
    return Ch @ (V * wk) @ V.T @ Ch, Ch, lam, V


# ================================================================ check 1: local Jacobians
def check1():
    print("=== check 1: Jacobians (2.6)-(2.8), (2.10)-(2.13) vs central finite differences ===")
    rng = np.random.default_rng(1)
    Tn, d = 4, 4
    q0, k0, v0 = rng.normal(size=(Tn, d)), rng.normal(size=(Tn, d)), rng.normal(size=(Tn, d))

    def attn(q, k, v):
        sc = q @ k.T / d
        sc = np.where(np.tril(np.ones((Tn, Tn))) > 0, sc, -np.inf)
        p = np.exp(sc - sc.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return p @ v, p

    o0, p0 = attn(q0, k0, v0)
    h = 1e-6
    fd = {}
    for name in "qkv":
        F = np.zeros((d, Tn, Tn, d))  # j, s, u, c
        for u in range(Tn):
            for j in range(d):
                arg = dict(q=q0.copy(), k=k0.copy(), v=v0.copy())
                arg[name][u, j] += h
                op = attn(**arg)[0]
                arg[name][u, j] -= 2 * h
                om = attn(**arg)[0]
                F[j, :, u, :] = (op - om) / (2 * h)
        fd[name] = F

    def form(invd=True, omit_o=False):
        sc = 1 / d if invd else 1.0
        oo = 0 * o0 if omit_o else o0
        Jq, Jk, Jv = np.zeros((d, Tn, Tn, d)), np.zeros((d, Tn, Tn, d)), np.zeros((d, Tn, Tn, d))
        for j in range(d):
            for s in range(Tn):
                Jq[j, s, s] = sc * sum(p0[s, w] * k0[w, j] * (v0[w] - oo[s]) for w in range(s + 1))
                for u in range(s + 1):
                    Jk[j, s, u] = sc * q0[s, j] * p0[s, u] * (v0[u] - oo[s])
                    Jv[j, s, u, j] = p0[s, u]
        return dict(q=Jq, k=Jk, v=Jv)

    J = form()
    for name, eq in (("q", "2.6"), ("k", "2.7"), ("v", "2.8")):
        e_ = np.abs(J[name] - fd[name]).max()
        check(f"({eq}) J^{name} vs FD", e_ < 1e-8, f"max|err|={e_:.2e}, max|J|={np.abs(fd[name]).max():.3f}")
    check("(2.6)/(2.7) one-key zeros J^q_0 = J^k_0 = 0", np.abs(fd["q"][:, 0]).max() < 1e-9 and np.abs(fd["k"][:, 0]).max() < 1e-9,
          f"max|FD J^q_(s=0)|={np.abs(fd['q'][:, 0]).max():.1e}, J^k={np.abs(fd['k'][:, 0]).max():.1e}")
    Jb = form(invd=False)
    e_ = np.abs(Jb["q"] - fd["q"]).max()
    check("control (2.6) without 1/d fires", e_ > 1e-3, f"max|err|={e_:.2e}")
    Jb = form(omit_o=True)
    e_ = np.abs(Jb["k"] - fd["k"]).max()
    check("control (2.7) without -o_s fires", e_ > 1e-3, f"max|err|={e_:.2e}")

    # (2.10) GDN scan
    Tn, dk_, dv_ = 5, 3, 4
    al, be = rng.uniform(0.3, 0.95, Tn), rng.uniform(0.1, 0.9, Tn)
    kk = rng.normal(size=(Tn, dk_))
    kk /= np.linalg.norm(kk, axis=1, keepdims=True)
    vv, qq = rng.normal(size=(Tn, dv_)), rng.normal(size=(Tn, dk_))
    da, db, dkk, dvv, dqq = (rng.normal(size=x.shape) for x in (al, be, kk, vv, qq))

    def scan(a, b, k, v, q):
        S = np.zeros((dv_, dk_))
        out, Ss = [], []
        for t in range(Tn):
            Ss.append(S)
            S = a[t] * S @ (np.eye(dk_) - b[t] * np.outer(k[t], k[t])) + b[t] * np.outer(v[t], k[t])
            out.append(S @ q[t])
        return np.array(out), Ss

    def rec(drop=False):
        _, Sprev = scan(al, be, kk, vv, qq)
        S = np.zeros((dv_, dk_))
        dS = np.zeros((dv_, dk_))
        out = []
        for t in range(Tn):
            Sp = Sprev[t]
            Ht = np.eye(dk_) - be[t] * np.outer(kk[t], kk[t])
            dS = (al[t] * dS @ Ht + da[t] * Sp @ Ht + db[t] * np.outer(vv[t] - al[t] * Sp @ kk[t], kk[t])
                  + be[t] * np.outer(dvv[t], kk[t])
                  + be[t] * (np.outer(vv[t] - al[t] * Sp @ kk[t], dkk[t]) - (0 if drop else al[t] * np.outer(Sp @ dkk[t], kk[t]))))
            S = al[t] * Sp @ Ht + be[t] * np.outer(vv[t], kk[t])
            out.append(dS @ qq[t] + S @ dqq[t])
        return np.array(out)

    fdo = (scan(al + h * da, be + h * db, kk + h * dkk, vv + h * dvv, qq + h * dqq)[0]
           - scan(al - h * da, be - h * db, kk - h * dkk, vv - h * dvv, qq - h * dqq)[0]) / (2 * h)
    e_ = np.abs(rec() - fdo).max()
    check("(2.10) GDN directional recurrence (all of alpha,beta,k,v,q) vs FD", e_ < 1e-8, f"max|err|={e_:.2e}, max|do|={np.abs(fdo).max():.3f}")
    e_ = np.abs(rec(drop=True) - fdo).max()
    check("control (2.10) without -alpha S kdot k^T fires", e_ > 1e-3, f"max|err|={e_:.2e}")

    # (2.11) clamped L2
    dl = 1.0
    nrm = lambda z: z / max(np.linalg.norm(z), dl)
    for lab, scale in (("inside", 0.4), ("outside", 2.5)):
        z = rng.normal(size=4)
        z *= scale / np.linalg.norm(z)
        Jfd = np.array([(nrm(z + h * e) - nrm(z - h * e)) / (2 * h) for e in np.eye(4)]).T
        nz = np.linalg.norm(z)
        Jf = np.eye(4) / dl if nz < dl else np.eye(4) / nz - np.outer(z, z) / nz ** 3
        check(f"(2.11) clamped L2 Jacobian {lab}", np.abs(Jf - Jfd).max() < 1e-8, f"max|err|={np.abs(Jf - Jfd).max():.2e}")
        if nz > dl:
            e_ = np.abs(np.eye(4) / nz - Jfd).max()
            check("control (2.11) without -zz^T/|z|^3 fires", e_ > 1e-3, f"max|err|={e_:.2e}")
    # (2.12) head RMS, (2.13) output gate
    dvh, ep = 6, 0.3
    o, g = rng.normal(size=dvh), rng.normal(size=dvh)
    Nf = lambda o: o / np.sqrt(ep + o @ o / dvh)
    sg = np.sqrt(ep + o @ o / dvh)
    JN = np.eye(dvh) / sg - np.outer(o, o) / (dvh * sg ** 3)
    Jfd = np.array([(Nf(o + h * e) - Nf(o - h * e)) / (2 * h) for e in np.eye(dvh)]).T
    check("(2.12) head RMS Jacobian", np.abs(JN - Jfd).max() < 1e-8, f"max|err|={np.abs(JN - Jfd).max():.2e}")
    e_ = np.abs(np.eye(dvh) / sg - np.outer(o, o) / sg ** 3 - Jfd).max()
    check("control (2.12) without 1/d_v fires", e_ > 1e-3, f"max|err|={e_:.2e}")
    sig = lambda x: 1 / (1 + np.exp(-x))
    gate = lambda o, g: sig(g) * Nf(o)
    do_, dg = rng.normal(size=dvh), rng.normal(size=dvh)
    fdg = (gate(o + h * do_, g + h * dg) - gate(o - h * do_, g - h * dg)) / (2 * h)
    pred = sig(g) * (JN @ do_) + sig(g) * (1 - sig(g)) * Nf(o) * dg
    check("(2.13) output gate tangent", np.abs(pred - fdg).max() < 1e-8, f"max|err|={np.abs(pred - fdg).max():.2e}")
    e_ = np.abs(sig(g) * (JN @ do_) - fdg).max()
    check("control (2.13) without gamma' term fires", e_ > 1e-3, f"max|err|={e_:.2e}")


# ================================================================ population head law (Monte Carlo over heads at population C)
def pop_head_law(dh, dv, nheads=200000, seed=11):
    rng = np.random.default_rng(seed)

    def sample_moments(GN, want_J, D=None):
        Lc = psd_sqrt(GN)
        EOO = np.zeros((R, R))
        Pit = np.zeros((R * R, R * R))
        done, chunk = 0, 2000
        while done < nheads:
            m = min(chunk, nheads - done)
            q = np.einsum("rs,msd->mrd", Lc, rng.normal(size=(m, R, dh))) * np.sqrt(SIG2["q"])
            k = np.einsum("rs,msd->mrd", Lc, rng.normal(size=(m, R, dh))) * np.sqrt(SIG2["k"])
            v = np.einsum("rs,msd->mrd", Lc, rng.normal(size=(m, R, dv))) * np.sqrt(SIG2["v"])
            # reshape heads as the H axis of a single "sequence batch"
            qt = torch.as_tensor(q.reshape(m, BS, T, dh).transpose(1, 2, 0, 3))
            kt = torch.as_tensor(k.reshape(m, BS, T, dh).transpose(1, 2, 0, 3))
            vt = torch.as_tensor(v.reshape(m, BS, T, dv).transpose(1, 2, 0, 3))
            sc = torch.einsum("bthd,buhd->bhtu", qt, kt) / dh
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            p = torch.softmax(sc.masked_fill(mask, -torch.inf), -1)
            o = torch.einsum("bhtu,buhc->bthc", p, vt)
            of = o.numpy().transpose(2, 0, 1, 3).reshape(m, R, dv)
            EOO += np.einsum("mrc,msc->rs", of, of)
            if want_J:
                Js = head_J(qt, kt, vt, p, o, dh)
                Pit += transport_sum(Js, D)
            done += m
        return EOO / nheads, Pit / nheads

    C0 = TOKEQ.copy()
    GN0 = CPOP0
    EOO1, _ = sample_moments(GN0, False)
    C1 = C0 + ALPHA ** 2 * SIG2["o"] / dv * EOO1
    D1 = 1 / np.sqrt(np.diag(C1) + EPS)
    GN1 = D1[:, None] * C1 * D1[None, :]
    EOO2, PiJ = sample_moments(GN1, True, D1)
    C2 = C1 + ALPHA ** 2 * SIG2["o"] / dv * EOO2
    return dict(C1=C1, C2=C2, D1=D1, PiJ=PiJ)


def transport_sum(Js, D):
    """sum over heads, b, j, c of sigma_b^2 J[a,s] D_s D_s' J[i,s'] as an (R*R)x(R*R) matrix indexed (a,s),(i,s')."""
    out = 0
    for b, J in Js.items():
        JD = J * D[None, None, None, :, None]  # (H, j, a, s, c)
        F = JD.transpose(2, 3, 0, 1, 4).reshape(R * R, -1)
        out = out + SIG2[b] * (F @ F.T)
    return out


def pi_tilde(PiJ_mean, D1, Df, dv, so2=None, ordinary=False, C2=None):
    """Predicted Pi via (4.9) + (4.8), injection alpha^2 (Pi w.r.t. y before alpha)."""
    so2 = SIG2["o"] / dv if so2 is None else so2
    Lmat = np.einsum("as,it->asit", np.eye(R), np.eye(R)) + ALPHA ** 2 * so2 * PiJ_mean.reshape(R, R, R, R)  # (4.9)
    Lmat = ALPHA ** 2 * Lmat  # injection: x^1 = x^0 + alpha y
    if not ordinary:
        return Df[:, None, None, None] * Df[None, None, :, None] * Lmat
    # control: ordinary derivative of C_ij/sqrt((C_ii+eps)(C_jj+eps)) applied to the transported Q
    dg = np.einsum("asat->ast", Lmat)  # L(E_st)_{aa}
    cc = 1 / (np.diag(C2) + EPS)
    out = np.empty_like(Lmat)
    for a in range(R):
        for i in range(R):
            out[a, :, i, :] = Lmat[a, :, i, :] - 0.5 * C2[a, i] * (cc[a] * dg[a] + cc[i] * dg[i])
    return Df[:, None, None, None] * Df[None, None, :, None] * out


# ================================================================ per-width run: checks 2-5
def run_width(n, seed, dh, dv, pop, full=False, projcheck=False):
    t0 = time.time()
    P = make_params(n, dh, dv, seed)
    pairs, Kst, st = kmats(P, dh, dv)
    Pi = pi_from_K(pairs, Kst)
    H = st["H"]
    tag = f"n={n} seed={seed} dh={dh} dv={dv}"
    res = {}
    # --- check 2: validate explicit K against autograd jvp
    g = torch.randn(BS, T, n, generator=torch.Generator().manual_seed(100 + seed))
    Y1 = forward(P, dh, dv)[1]
    _, dZ = torch.func.jvp(lambda Y: forward(P, dh, dv, Y)[4], (Y1,), (g,))
    dZf = dZ.reshape(R, n)
    gf = g.reshape(R, n)
    pred = torch.zeros(R, n)
    for m, (a, s) in enumerate(pairs):
        pred[a] += gf[s] @ Kst[m]
    e_ = float((pred - dZf).norm() / dZf.norm())
    check(f"[2] explicit K=dz/dy vs torch.func.jvp ({tag})", e_ < 1e-10, f"rel err={e_:.2e}")
    flat = Pi.reshape(R * R, R * R)
    ev = np.linalg.eigvalsh(flat)
    check(f"[2] Pi symmetric PSD ({tag})", np.abs(flat - flat.T).max() < 1e-10 and ev.min() > -1e-10 * ev.max(),
          f"min eig={ev.min():.2e}, max eig={ev.max():.3f}")
    if full:
        print(f"    Pi sample: Pi[(8,8),(0,0)]={Pi[8, 8, 0, 0]:.5f} Pi[(9,8),(1,0)]={Pi[9, 8, 1, 0]:.5f} "
              f"Pi[(11,11),(3,3)]={Pi[11, 11, 3, 3]:.5f} Pi[(11,8),(3,0)]={Pi[11, 8, 3, 0]:.5f}")
    if projcheck:
        pairs2, Kst2, _ = kmats(P, dh, dv, proj=False)
        Pi2 = pi_from_K(pairs2, Kst2)
        del Kst2
        res["proj"] = rel(Pi2, Pi)
        print(f"    RMSNorm projection terms: ||Pi_noproj - Pi||/||Pi|| = {res['proj']:.3e} ({tag}); n*that = {n * res['proj']:.3f}")

    # --- check 4: transport (4.9)+(4.8) vs explicit Pi
    q2, k2, v2, p2, o2 = heads(rms(st["X1"].view(BS, T, n)), P["q2"], P["k2"], P["v2"], dh, dv)
    J2 = head_J(q2, k2, v2, p2, o2, dh)
    D1 = (1 / st["s1"]).numpy()
    Df = (1 / st["s2"]).numpy()
    PiJ = transport_sum(J2, D1) / H
    Pt_real = pi_tilde(PiJ, D1, Df, dv)
    res["real"] = rel(Pt_real, Pi)
    res["real_dh"] = rel(pi_tilde(PiJ, D1, Df, dv, so2=SIG2["o"] / dh), Pi)
    res["real_noqk"] = rel(pi_tilde(transport_sum({"v": J2["v"]}, D1) / H, D1, Df, dv), Pi)
    res["real_nod"] = rel(pi_tilde(PiJ, D1, Df, dv, so2=SIG2["o"]), Pi)
    C2r = (st["X2"] @ st["X2"].T / n).numpy()
    res["real_ord"] = rel(pi_tilde(PiJ, D1, Df, dv, ordinary=True, C2=C2r), Pi)
    if pop is not None:
        Dfp = 1 / np.sqrt(np.diag(pop["C2"]) + EPS)
        res["pop"] = rel(pi_tilde(pop["PiJ"], pop["D1"], Dfp, dv), Pi)
        res["pop_ord"] = rel(pi_tilde(pop["PiJ"], pop["D1"], Dfp, dv, ordinary=True, C2=pop["C2"]), Pi)
    rngQ = np.random.default_rng(5)
    Gm = rngQ.normal(size=(R, R))
    Qs = dict(I=np.eye(R), wishart=Gm @ Gm.T / R, UUT=UUT / np.abs(UUT).max())
    res["Q"] = {k_: rel(np.einsum("asit,st->ai", Pt_real, Q), np.einsum("asit,st->ai", Pi, Q)) for k_, Q in Qs.items()}
    if pop is not None:
        Ptp = pi_tilde(pop["PiJ"], pop["D1"], 1 / np.sqrt(np.diag(pop["C2"]) + EPS), dv)
        res["Qpop"] = {k_: rel(np.einsum("asit,st->ai", Ptp, Q), np.einsum("asit,st->ai", Pi, Q)) for k_, Q in Qs.items()}
    print(f"    [4] {tag}: ||Pi~ - Pi||/||Pi||: realised heads {res['real']:.4e}; population law "
          f"{res.get('pop', float('nan')):.4e}; controls: sigma_o^2/d_h {res['real_dh']:.4e}, v-path only {res['real_noqk']:.4e}, no 1/d_v {res['real_nod']:.4e}, "
          f"ordinary-derivative final norm (realised) {res['real_ord']:.4e} (pop {res.get('pop_ord', float('nan')):.4e})")
    print(f"        T(Q) rel err, realised: " + ", ".join(f"{k_}={v_:.3e}" for k_, v_ in res["Q"].items())
          + ("; population: " + ", ".join(f"{k_}={v_:.3e}" for k_, v_ in res["Qpop"].items()) if pop is not None else ""))

    # --- check 3: per-coordinate law for block-1 projections
    X0 = st["X0"]
    N0 = rms(X0)
    q1, k1, v1, p1, o1 = heads(N0, P["q1"], P["k1"], P["v1"], dh, dv)
    J1 = head_J(q1, k1, v1, p1, o1, dh)
    J1nod = head_J(q1, k1, v1, p1, o1, dh, invd=False)
    xs = N0.reshape(R, n).numpy()  # x_beta = xs[:, beta]
    Wo1 = P["o1"].numpy()
    Kn = Kst.numpy()
    pidx = {pr: m for m, pr in enumerate(pairs)}
    res["c3"] = {}
    hs = [0, 1, H // 2]
    for b in ("v", "q", "k"):
        errS, errG, errB, iso = [], [], [], []
        errB_ans, errB_ctl, errB_fan = [], [], []
        Sscale, Sun = [], []
        for h in hs:
            for j in (0, dh - 1):
                Jh = J1[b][h, j]  # (s, u, c)
                WJ = np.einsum("nc,suc->sun", Wo1[:, h * dv:(h + 1) * dv], Jh)
                G = np.zeros((R, R, n))
                for (a, s), m in pidx.items():
                    G[a] += WJ[s] @ Kn[m]
                Mx = np.einsum("aun,ivn->aiuv", G, G)
                # theory B (2.4) with Pi w.r.t. y: sigma_o^2 * sum Pi <J,J>; answer's B has an extra alpha^2
                Bc = SIG2["o"] * np.einsum("asit,suc,tvc->aiuv", Pi, Jh, Jh)
                Bctl = np.einsum("asit,suc,tvc->aiuv", Pi, Jh, Jh)  # control: no sigma_o^2
                Jq_ = J1nod[b][h, j]
                Bnod = SIG2["o"] * np.einsum("asit,suc,tvc->aiuv", Pi, Jq_, Jq_)
                Bs = 0.5 * (Bc + Bc.transpose(0, 1, 3, 2))
                Ms = 0.5 * (Mx + Mx.transpose(0, 1, 3, 2))
                errB.append(rel(Bs, Ms))
                errB_ans.append(rel(ALPHA ** 2 * Bs, Ms))
                errB_fan.append(rel(dh / dv * Bs, Ms))
                errB_ctl.append(rel(Bctl, Ms) if b != "q" else rel(0.5 * (Bnod + Bnod.transpose(0, 1, 3, 2)), Ms))
                # isotropy (2.2): W_oh^T K_as^T K_is' W_oh -> sigma_o^2 Pi I
                Woh = Wo1[:, h * dv:(h + 1) * dv]
                m1, m2 = pidx[(HELD[-1], HELD[1])], pidx[(TRAIN[3], TRAIN[1])]
                Wk1, Wk2 = Kn[m1].T @ Woh, Kn[m2].T @ Woh
                lhs = Wk1.T @ Wk2
                iso.append(np.abs(lhs - SIG2["o"] * Pi[HELD[-1], HELD[1], TRAIN[3], TRAIN[1]] * np.eye(dv)).max()
                           / (SIG2["o"] * abs(Pi[HELD[-1], HELD[1], TRAIN[3], TRAIN[1]])))
                # per-coordinate S and Gamma over all beta
                nS = np.einsum("aiuv,ub,vb->aib", Mx, xs, xs)  # n^2 S_ai(beta), exact finite width
                th = np.einsum("aiuv,ub,vb->aib", Bs, xs, xs)
                A_ex = np.einsum("ij,ijuv->uv", UUT, Ms)
                A_th = np.einsum("ij,ijuv->uv", UUT, Bs)
                nG = np.einsum("uv,ub,vb->b", A_ex, xs, xs)
                thG = np.einsum("uv,ub,vb->b", A_th, xs, xs)
                ai = (HELD[-1], TRAIN[-1])
                errS.append(np.abs(nS[ai] - th[ai]).max() / np.sqrt(np.mean(nS[ai] ** 2)))
                errG.append(np.median(np.abs(nG - thG) / nG))
                Sscale.append(np.sqrt(np.mean(nS[ai] ** 2)))
                Sun.append(np.sqrt(np.mean(nS[ai] ** 2)) / n ** 2)
                if b == "v" and h == hs[0] and j == 0:
                    keep = dict(A_th=A_th, nG=nG, Bs=Bs, Jh=Jh, nS=nS, h=h, j=j, xs=xs)
                    # autograd: D_ap by jvp w.r.t. a W_v1 entry, vs sum_u x_u G[a,u]
                    errs = []
                    for beta in (0, n // 3, n - 1):
                        tW = torch.zeros_like(P["v1"])
                        tW[h * dv + j, beta] = 1.0

                        def f(W):
                            P2 = dict(P)
                            P2["v1"] = W
                            return forward(P2, dh, dv)[4]
                        _, dz = torch.func.jvp(f, (P["v1"],), (tW,))
                        Dex = dz.reshape(R, n).numpy()
                        Dg = np.einsum("u,aun->an", xs[:, beta], G)
                        errs.append(rel(Dg, Dex))
                    keep["autograd"] = max(errs)
        res["c3"][b] = dict(B=np.mean(errB), Bans=np.mean(errB_ans), Bctl=np.mean(errB_ctl), Bfan=np.mean(errB_fan), S=np.mean(errS),
                            G=np.mean(errG), iso=np.mean(iso), scale=np.mean(Sscale), unscaled=np.mean(Sun))
        r3 = res["c3"][b]
        print(f"    [3] {tag} W_{b}: rel||M_exact - B(2.4 as Pi_y, no alpha^2)||={r3['B']:.3e}; with answer's alpha^2: {r3['Bans']:.3e}; "
              f"control ({'no 1/d in J^q' if b == 'q' else 'no sigma_o^2'}) {r3['Bctl']:.3e}; isotropy (2.2) max rel dev {r3['iso']:.3e}; "
              f"per-coord max|n2S-xBx|/rms {r3['S']:.3e}; median per-coord rel err n2Gamma {r3['G']:.3e}; rms n2S {r3['scale']:.3e}, rms S {r3['unscaled']:.3e}")
    res["keep"] = keep
    # W_o law (2.9)
    oh = o1.numpy().reshape(R, H, dv)
    hW, cW = 1, 2
    ov = oh[:, hW, cW]
    a_, i_ = HELD[-1], TRAIN[-1]
    rows = np.zeros(n)
    for (a, s), m1 in pidx.items():
        if a != a_:
            continue
        for (i, t), m2 in pidx.items():
            if i != i_:
                continue
            rows += ov[s] * ov[t] * (Kn[m1] * Kn[m2]).sum(1)
    th_o = sum(Pi[a_, s, i_, t] * ov[s] * ov[t] for s in range(R) for t in range(R))
    res["Wo"] = dict(mean=rel(rows.mean(), th_o), spread=float(rows.std() / abs(rows.mean())), ans=rel(ALPHA ** 2 * th_o, rows.mean()))
    print(f"    [3] {tag} W_o (2.9): mean_beta n2S={rows.mean():.5f} vs sum Pi o o={th_o:.5f} (rel {res['Wo']['mean']:.2e}); "
          f"with answer's alpha^2: rel {res['Wo']['ans']:.3e}; spread over beta std/mean={res['Wo']['spread']:.3e}")
    res["Pi"] = Pi
    res["J1"] = J1
    res["o1"] = oh
    print(f"    ({tag}: {time.time() - t0:.1f}s)", flush=True)
    del Kst, Kn
    return res


# ================================================================ check 5: adjoint algebra
def check5(r):
    print("=== check 5: adjoint algebra (4.2)-(4.7), (4.10) vs direct sums with explicit Pi ===")
    Pi = r["Pi"]
    T_ = lambda Q: np.einsum("asit,st->ai", Pi, Q)
    Tadj = lambda X: np.einsum("asit,ai->st", Pi, X)
    Pl = Tadj(UUT)  # (4.2)
    # adjointness
    Qr = np.random.default_rng(3).normal(size=(R, R))
    check("[5] adjointness tr(UU^T T(Q)) = tr(T*(UU^T) Q)", abs(np.sum(UUT * T_(Qr)) - np.sum(Pl * Qr)) < 1e-12 * np.abs(Pl).sum(),
          f"diff={abs(np.sum(UUT * T_(Qr)) - np.sum(Pl * Qr)):.2e}")
    so2 = SIG2["o"]
    for b in ("v", "q", "k"):
        Jh = r["J1"][b][0, 0]  # (s,u,c)
        B = so2 * np.einsum("asit,suc,tvc->aiuv", Pi, Jh, Jh)
        B = 0.5 * (B + B.transpose(0, 1, 3, 2))
        A25 = np.einsum("ij,ijuv->uv", UUT, B)
        A43 = so2 * sum(Jh[:, :, c].T @ Pl @ Jh[:, :, c] for c in range(Jh.shape[2]))
        A43 = 0.5 * (A43 + A43.T)
        check(f"[5] (4.3) A_j = sigma_o^2 sum_c J_c^T P J_c equals (2.5) [W_{b}]", rel(A43, A25) < 1e-12, f"rel={rel(A43, A25):.2e}")
        # SGD: M = C
        C = CPOP0
        tau = np.einsum("aiuv,uv->ai", B, C)
        Q = so2 * sum(Jh[:, :, c] @ C @ Jh[:, :, c].T for c in range(Jh.shape[2]))
        check(f"[5] SGD (4.4)-(4.5) T(Q)U = tau U [W_{b}]", rel(T_(Q) @ Uk, tau @ Uk) < 1e-12, f"rel={rel(T_(Q) @ Uk, tau @ Uk):.2e}")
        # Adam: direct per-pair (3.2) vs transport with Monte Carlo M_A^+ and M_A
        for e in (0.5, 0.0):
            Wd, Ch, lam, V = det_weights(A25, C, e)
            Wp, _, _, _ = det_weights(A25, C, e, project=True)
            tau_d = np.einsum("aiuv,uv->ai", B, Wd)  # direct tau_ai = tr(B_ai M_A) via (3.2)
            # Monte Carlo M_A^+ = E[x+ x+^T L(x^T A x)]
            L = make_L(e)
            rng = np.random.default_rng(17)
            act = lam > 1e-10 * lam.max()
            Pp = V[:, act] @ V[:, act].T
            nb, per = 20, 200000
            Mb = []
            for _ in range(nb):
                z = rng.normal(size=(per, R))
                x = z @ Ch
                xp = (z @ Pp) @ Ch
                Lv = L(np.einsum("mu,uv,mv->m", x, A25, x))
                Mb.append(np.einsum("mu,mv,m->uv", xp, xp, Lv) / per)
            Mb = np.array(Mb)
            Mmc = Mb.mean(0)
            Qp = so2 * sum(Jh[:, :, c] @ Mmc @ Jh[:, :, c].T for c in range(Jh.shape[2]))
            tU = T_(Qp) @ Uk
            tUb = np.array([T_(so2 * sum(Jh[:, :, c] @ m_ @ Jh[:, :, c].T for c in range(Jh.shape[2]))) @ Uk for m_ in Mb])
            se = tUb.std(0) / np.sqrt(nb)
            zmax = np.abs((tU - tau_d @ Uk) / np.maximum(se, 1e-300)).max()
            check(f"[5] Adam e={e} (4.4)-(4.5) T(Q[M_A^+ MC])U = direct tau U via (3.2) [W_{b}]", zmax < 5,
                  f"max |diff|/SE={zmax:.2f}, rel={rel(tU, tau_d @ Uk):.2e}, rel SE~{np.linalg.norm(se) / np.linalg.norm(tU):.1e}")
            # projected (3.5) gives the same tau U; and full tau differs from projected one only off U
            tau_p = np.einsum("aiuv,uv->ai", B, Wp)
            check(f"[5] e={e}: (3.5) range-projected M_A^+ preserves tau U exactly [W_{b}]", rel(tau_p @ Uk, tau_d @ Uk) < 1e-7,
                  f"rel={rel(tau_p @ Uk, tau_d @ Uk):.2e}; full tau vs projected tau differ by rel {rel(tau_p, tau_d):.2e}")
            # control: SGD weights in an Adam step
            check(f"[5] control e={e}: M_A replaced by C fires [W_{b}]", rel(tau @ Uk, tau_d @ Uk) > 1e-2, f"rel={rel(tau @ Uk, tau_d @ Uk):.2e}")
        # null-space removal
        Mz = Ch @ A25 @ Ch
        lam2, V2 = np.linalg.eigh(Mz)
        P0 = V2[:, lam2 < 1e-10 * lam2.max()]
        P0 = P0 @ P0.T
        Q0 = so2 * sum(Jh[:, :, c] @ Ch @ P0 @ Ch @ Jh[:, :, c].T for c in range(Jh.shape[2]))
        check(f"[5] null-space removal: T(Q_0)U = 0 while T(Q_0) != 0 [W_{b}]",
              np.linalg.norm(T_(Q0) @ Uk) < 1e-10 * np.linalg.norm(T_(Q0)) * np.linalg.norm(Uk) and np.linalg.norm(T_(Q0)) > 1e-6,
              f"||T(Q0)U||={np.linalg.norm(T_(Q0) @ Uk):.2e}, ||T(Q0)||={np.linalg.norm(T_(Q0)):.3e}, tr(P Q0)={np.sum(Pl * Q0):.2e}, null rank={int(round(np.trace(P0)))}, dim range C={int(np.sum(np.linalg.eigvalsh(CPOP0) > 1e-9))}")
    # (4.6) W_o and (4.7) direct per-head parameter
    oh = r["o1"]
    for e in (0.5, 0.0):
        L = lambda v: L_quad(v, e)
        tau = np.zeros((R, R))
        Qs = np.zeros((R, R))
        for h in (0, 1):
            for c in range(oh.shape[2]):
                oc = oh[:, h, c]
                S = np.einsum("asit,s,t->ai", Pi, oc, oc)  # n^2 S from (2.9) with Pi_y
                G = float(np.sum(UUT * S))
                tau += S * L(G)
                Qs += np.outer(oc, oc) * L(oc @ Pl @ oc)
        check(f"[5] (4.6) W_o source, e={e}: T(Q)U = direct tau U", rel(T_(Qs) @ Uk, tau @ Uk) < 1e-10, f"rel={rel(T_(Qs) @ Uk, tau @ Uk):.2e}")
        Tm = oh[:, 0, :]  # head tangent for a per-head v-scale parameter: delta o = o
        S = so2 * np.einsum("asit,sc,tc->ai", Pi, Tm, Tm)
        tau = S * L(float(np.sum(UUT * S)))
        Q7 = so2 * Tm @ Tm.T * L(so2 * np.trace(Pl @ Tm @ Tm.T))
        check(f"[5] (4.7) per-head parameter source, e={e}: T(Q)U = direct tau U", rel(T_(Q7) @ Uk, tau @ Uk) < 1e-10, f"rel={rel(T_(Q7) @ Uk, tau @ Uk):.2e}")
    # (4.10) class sums at K = 50304
    K = 50304
    rng = np.random.default_rng(23)
    NT, NH = 40, 6
    cls = np.concatenate([rng.integers(0, K, NT // 2), rng.integers(0, 4, NT - NT // 2)])
    w = rng.uniform(0.5, 1.5, NT)
    om = rng.uniform(0.5, 1.5, NH)
    tau = rng.normal(size=(NH, NT))
    r_ = np.full((NT, K), 1.0 / K)
    r_[np.arange(NT), cls] -= 1
    Hr = r_ / K - np.outer(r_.sum(1), np.ones(K)) / K ** 2  # H0 r_j
    RHR = r_ @ Hr.T
    direct = sum(om[a] * np.sum(np.outer(w * tau[a], w * tau[a]) * RHR) for a in range(NH))
    uc = np.unique(cls)
    zac = np.array([[np.sum(w[cls == c] * tau[a, cls == c]) for c in uc] for a in range(NH)])
    b410 = np.sum(om * ((zac ** 2).sum(1) - zac.sum(1) ** 2 / K)) / K
    check("[5] (4.10) class-sum curvature = brute force with explicit r_i in R^K, H0", abs(b410 - direct) < 1e-12 * abs(direct),
          f"b(4.10)={b410:.12e}, brute={direct:.12e}, stored classes={len(uc)}")


def check3_dist(r, n):
    k = r["keep"]
    A = k["A_th"]
    rng = np.random.default_rng(31)
    Ch = psd_sqrt(CPOP0)
    x = rng.normal(size=(400000, R)) @ Ch
    law = np.einsum("mu,uv,mv->m", x, A, x)
    ks = stats.ks_2samp(k["nG"], law)
    ks_a = stats.ks_2samp(k["nG"], ALPHA ** 2 * law)
    mean_ex, mean_th = k["nG"].mean(), np.trace(A @ CPOP0)
    var_ex, var_th = k["nG"].var(), 2 * np.trace(A @ CPOP0 @ A @ CPOP0)
    Chat = k["xs"] @ k["xs"].T / n
    print(f"    [3] n={n} n2Gamma over beta vs law x^T A x, x~N(0,C_pop): KS D={ks.statistic:.4f} p={ks.pvalue:.2e}; mean {mean_ex:.5f} vs tr(AC) {mean_th:.5f} "
          f"(vs tr(A Chat) {np.trace(A @ Chat):.5f}); var {var_ex:.3e} vs 2tr((AC)^2) {var_th:.3e}; ||Chat-C_pop||/||C_pop||={rel(Chat, CPOP0):.3e}; "
          f"control alpha^2*A: KS D={ks_a.statistic:.4f} p={ks_a.pvalue:.1e}")
    # end-to-end: (1/n) sum_beta n2S L(n2Gamma) vs E_x[x^T B x L(x^T A x)] via (3.2)
    for e in (0.5, 0.0):
        L = make_L(e)
        ai = (HELD[-1], TRAIN[-1])
        emp = np.mean(k["nS"][ai] * L(k["nG"]))
        Wd = det_weights(A, CPOP0, e)[0]
        th = np.sum(k["Bs"][ai] * Wd)
        sd = np.std(k["nS"][ai] * L(k["nG"])) / np.sqrt(n)
        print(f"    [3] n={n} e={e}: (1/n)sum_beta n2S L(n2Gamma) = {emp:.5f} vs E_x[xBx L(xAx)] (3.2) = {th:.5f}, "
              f"diff/SE={(emp - th) / sd:.2f}, rel {abs(emp - th) / abs(th):.3e}")
    return ks.statistic, ks_a.statistic


def check6():
    print("=== check 6: cost table section 4.4 ===")
    GiB, MiB = 2 ** 30, 2 ** 20
    rows = [("Pi demo (N_H T)(N_T T) 8B", 512 * 256 * 512 * 256 * 8 / GiB, 128, "GiB"),
            ("Pi tiny", 128 * 32 * 128 * 32 * 8 / MiB, 128, "MiB"),
            ("joint cov demo M=1024", 1024 ** 2 * 8 / MiB, 8, "MiB"),
            ("joint cov tiny M=256", 256 ** 2 * 8 / MiB, 0.5, "MiB"),
            ("tau block demo 512x512", 512 ** 2 * 8 / MiB, 2, "MiB"),
            ("tau block tiny 128x128", 128 ** 2 * 8 / MiB, 0.125, "MiB"),
            ("13 cov + 12 adj demo", 25 * 1024 ** 2 * 8 / MiB, 200, "MiB"),
            ("5 cov + 4 adj tiny", 9 * 256 ** 2 * 8 / MiB, 4.5, "MiB")]
    for name, got, claim, u in rows:
        check(f"[6] {name}", abs(got - claim) < 1e-9, f"{got} {u} (claimed {claim})")
    for b_, T_, claim in ((4, 256, 10737418240), (8, 32, 83886080)):
        got = 40 * b_ ** 2 * T_ ** 3
        check(f"[6] 40 b^2 T^3 at b={b_},T={T_}", got == claim, f"{got} (claimed {claim})")
        # d_v+2 products of 4 b^2 T^3: P (bT x bT dense) times block-diagonal X (b blocks T x T), twice
        prod = 2 * (2 * (b_ * T_) * T_ * T_ * b_)
        check(f"[6] one P X P^T with block-diag X costs 4b^2T^3 at b={b_},T={T_}", prod == 4 * b_ ** 2 * T_ ** 3, f"{prod}")
    for b_, T_, claim in ((4, 256, 2.92e11), (8, 32, 2.28e9)):
        got = 4 * 34 * 8 * b_ ** 2 * T_ ** 3
        check(f"[6] GDN 4*34*8*b^2T^3 at b={b_},T={T_}", abs(got / claim - 1) < 5e-3, f"{got:.4e} (claimed {claim:.2e})")


def main():
    t_all = time.time()
    check1()
    check6()
    print("=== population head law (Monte Carlo, 60k heads per block) ===", flush=True)
    pop = pop_head_law(8, 8, nheads=60000)
    print(f"    C1 diag {np.round(np.diag(pop['C1']), 4)}; C2 diag {np.round(np.diag(pop['C2']), 4)}")
    print("=== checks 2-4 across widths (d_h = d_v = 8) ===", flush=True)
    runs = {}
    plan = [(256, 0), (256, 1), (256, 2), (512, 0), (512, 1), (512, 2), (1024, 0), (1024, 1), (2048, 0), (2048, 1), (4096, 0)]
    for n, sd in plan:
        runs[(n, sd)] = run_width(n, sd, 8, 8, pop, full=(sd == 0), projcheck=(sd == 0 and n <= 2048))
        if sd == 0:
            r = runs[(n, sd)]
            r["ks"], r["ks_a"] = check3_dist(r, n)
            if n == 1024:
                check5(r)
        for k_ in ("Pi", "J1", "keep"):
            if (n, sd) != (1024, 0):
                runs[(n, sd)].pop(k_, None)
    print("=== summaries vs n (mean over seeds) ===")
    ns = sorted({n for n, _ in plan})
    agg = lambda f: np.array([np.mean([f(runs[(n, s)]) for (m, s) in plan if m == n]) for n in ns])
    tab = dict(real=agg(lambda r: r["real"]), pop=agg(lambda r: r["pop"]),
               ord_=agg(lambda r: r["real_ord"]), noqk=agg(lambda r: r["real_noqk"]), nod=agg(lambda r: r["real_nod"]),
               B_v=agg(lambda r: r["c3"]["v"]["B"]), B_q=agg(lambda r: r["c3"]["q"]["B"]), B_k=agg(lambda r: r["c3"]["k"]["B"]),
               Bans=agg(lambda r: r["c3"]["v"]["Bans"]), iso=agg(lambda r: r["c3"]["v"]["iso"]),
               Sv=agg(lambda r: r["c3"]["v"]["S"]), Gv=agg(lambda r: r["c3"]["v"]["G"]), Wo=agg(lambda r: r["Wo"]["mean"]),
               Wospr=agg(lambda r: r["Wo"]["spread"]), scale=agg(lambda r: r["c3"]["v"]["scale"]), uns=agg(lambda r: r["c3"]["v"]["unscaled"]))
    for k_, v_ in tab.items():
        sl = np.polyfit(np.log(ns), np.log(v_), 1)[0]
        print(f"    {k_:6s}: " + " ".join(f"{x:.3e}" for x in v_) + f"   slope vs log n = {sl:+.3f}")
    proj = [(n, runs[(n, 0)]["proj"]) for n in ns if "proj" in runs[(n, 0)]]
    slp = np.polyfit(np.log([p[0] for p in proj]), np.log([p[1] for p in proj]), 1)[0]
    sl = lambda k_: np.polyfit(np.log(ns), np.log(tab[k_]), 1)[0]
    check("[4] transport (4.9)+(4.8), realised heads, error ~ n^-1/2", tab["real"][-1] < 0.01 and sl("real") < -0.3,
          f"err {tab['real'][0]:.3e} -> {tab['real'][-1]:.3e}, slope {sl('real'):+.3f}")
    check("[4] transport (4.9)+(4.8), population head law, error ~ n^-1/2", tab["pop"][-1] < 0.02 and sl("pop") < -0.3,
          f"err {tab['pop'][0]:.3e} -> {tab['pop'][-1]:.3e}, slope {sl('pop'):+.3f}")
    check("[4] control: ordinary derivative through RMSNorm (4.2 warning) fires", tab["ord_"][-1] > 10 * tab["real"][-1] and sl("ord_") > -0.1,
          f"err {tab['ord_'][-1]:.3e} at n={ns[-1]}, slope {sl('ord_'):+.3f}")
    check("[4] control: dropping the q,k paths of (4.9) fires at large n", tab["noqk"][-1] > 2 * tab["real"][-1], f"err {tab['noqk'][-1]:.3e} vs {tab['real'][-1]:.3e}")
    check("[4] control: sigma_o^2 without 1/d_v fires", tab["nod"][-1] > 10 * tab["real"][-1], f"err {tab['nod'][-1]:.3e}")
    check("[4] RMSNorm projection term -xx^T/(n(C+eps)) drops out, O(1/n)", -1.2 < slp < -0.8 and proj[-1][1] < 1e-2,
          f"rel effect {proj[0][1]:.3e} -> {proj[-1][1]:.3e}, slope {slp:+.3f}")
    for b in ("v", "q", "k"):
        check(f"[3] (2.4) B for W_{b} (Pi w.r.t. y, no extra alpha^2) -> exact M, error ~ n^-1/2", tab[f"B_{b}"][-1] < 0.05 and sl(f"B_{b}") < -0.3,
              f"err {tab[f'B_{b}'][0]:.3e} -> {tab[f'B_{b}'][-1]:.3e}, slope {sl(f'B_{b}'):+.3f}")
    check("[3] (2.4) exactly as written (alpha^2 with Pi = dz/dy) matches", tab["Bans"][-1] < 0.05,
          f"err {tab['Bans'][-1]:.3e} at n={ns[-1]} (= |1-alpha^2| = {1 - ALPHA ** 2:.3f} expected if alpha double-counted)")
    check("[3] isotropy (2.2) W_oh^T K^T K W_oh -> sigma_o^2 Pi I", tab["iso"][-1] < 0.1 and sl("iso") < -0.3, f"max rel dev {tab['iso'][0]:.3e} -> {tab['iso'][-1]:.3e}, slope {sl('iso'):+.3f}")
    check("[3] per-coordinate n2Gamma = x^T A x (median rel err) shrinks", tab["Gv"][-1] < 0.05 and sl("Gv") < -0.3, f"{tab['Gv'][0]:.3e} -> {tab['Gv'][-1]:.3e}, slope {sl('Gv'):+.3f}")
    check("[3] per-coordinate n2S = x^T B x (max over beta / rms) shrinks", sl("Sv") < -0.3, f"{tab['Sv'][0]:.3e} -> {tab['Sv'][-1]:.3e}, slope {sl('Sv'):+.3f}")
    check("[3] scale: n2S = O(1), S -> 0", abs(sl("scale")) < 0.1 and sl("uns") < -1.9, f"rms n2S slope {sl('scale'):+.3f}, rms S slope {sl('uns'):+.3f}")
    check("[3] W_o law (2.9) with Pi_y (no alpha^2): beta-mean matches, spread ~ n^-1/2", tab["Wo"][-1] < 0.02 and sl("Wospr") < -0.3,
          f"mean rel {tab['Wo'][-1]:.3e}, spread {tab['Wospr'][0]:.3e} -> {tab['Wospr'][-1]:.3e} slope {sl('Wospr'):+.3f}")
    print("=== d_h != d_v discrimination (d_h=4, d_v=8): which factor in (4.9) and (2.2) ===", flush=True)
    for n in (512, 1024):
        r = run_width(n, 0, 4, 8, None)
        print(f"    n={n}: (4.9) with sigma_o^2/d_v err {r['real']:.3e}; with sigma_o^2/d_h err {r['real_dh']:.3e}; "
              f"isotropy (2.2) with plain sigma_o^2 dev (v) {r['c3']['v']['iso']:.3e}; B(2.4, sigma_o^2) err (v) {r['c3']['v']['B']:.3e}; "
              f"B with sigma_o^2 d_h/d_v err (v,q,k) {r['c3']['v']['Bfan']:.3e}, {r['c3']['q']['Bfan']:.3e}, {r['c3']['k']['Bfan']:.3e} "
              f"(alpha^2 = {ALPHA ** 2:.2f} ~ d_h/d_v = 0.5 here, so the answer's alpha^2 variant matches only by coincidence)")
    check("[4] d_h=4,d_v=8: sigma_o^2/d_v (W_o fan_in = H d_v) is right, sigma_o^2/d_h is wrong", r["real"] < 0.02 and r["real_dh"] > 0.1,
          f"err {r['real']:.3e} vs {r['real_dh']:.3e}")
    check("[3] d_h=4,d_v=8: (2.2)/(2.4) need sigma_o^2 d_h/d_v (W_o fan_in = H d_v); plain sigma_o^2 fails",
          r["c3"]["v"]["B"] > 0.5 and max(r["c3"][b]["Bfan"] for b in "vqk") < 0.1,
          f"plain sigma_o^2 err {r['c3']['v']['B']:.3e}; d_h/d_v-scaled err v,q,k {r['c3']['v']['Bfan']:.3e}, {r['c3']['q']['Bfan']:.3e}, {r['c3']['k']['Bfan']:.3e}")
    ksn = [(n, runs[(n, 0)]["ks"], runs[(n, 0)]["ks_a"]) for n in ns]
    print("    KS D (n2Gamma over beta vs x^T A x law) by n: " + ", ".join(f"n={a}: {b:.4f} (alpha^2 control {c:.4f})" for a, b, c in ksn))
    check("[3] beta-distribution of n2Gamma approaches x^T A x law (KS D at largest n < at smallest n, and < alpha^2 control)",
          ksn[-1][1] < ksn[0][1] and ksn[-1][1] < 0.5 * ksn[-1][2], f"D {ksn[0][1]:.4f} -> {ksn[-1][1]:.4f}; control {ksn[-1][2]:.4f}")
    print(f"total time {time.time() - t_all:.0f}s")
    print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""))


if __name__ == "__main__":
    main()
