"""O1: toy simulator and the spectral mean-field recursion (NSR) for the final-loss-optimal base lr.

Model class. m iid rows, weight W (m x n) from 0, atoms v = 1..V with law p, features x_v (rows of X, V x n), residual
r = W X^T - A, population loss L = (1/2m) sum_v p_v |r_v|^2. A batch is multinomial counts c ~ Mult(P, p) plus label
noise tau: G = (c * r - sqrt(c) tau zeta) X. Update W -= (eta0 s_t / n) u_t, u from SGD(momentum) / sign / Adam.

Whitened function space: rt = r D^(1/2), M = D^(1/2) X X^T D^(1/2) / n = Q Lam Q^T, z = rt Q, L = |z|^2 / 2m.
NSR tracks per mode the second moments of (z, EMA of z, EMA of batch noise) under
   u = (c_s Gbar + c_n N) / sigma_N + nu xi,   xi white in weight space,
with c_s, c_n, nu^2 the Bussgang constants of the entrywise map at the per-entry signal-to-noise rho^2(t).
"""
import numpy as np

KAPPA_ADAM = 0.985347          # stationary linear response of Adam(0.9, 0.95) (round 1, exact quadrature)
C2_ADAM = 0.979326             # its long-run variance per unit noise
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()


def zipf(V, a=1.0, q=2.7):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def schedule(T, warm=0.02, floor=0.1):
    t = np.arange(1, T + 1)
    w = max(1, round(warm * T))
    return np.where(t <= w, t / w, floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t - w) / max(1, T - w))))


def instance(cfg, n, seed):
    """Features X (V x n) and targets A (m x V); widths nested in one draw of size cfg['nmax']."""
    V, m = cfg["V"], cfg.get("m", 8)
    p = cfg["p"]
    rng = np.random.default_rng(seed)
    nmax = cfg.get("nmax", 2048)
    E = rng.standard_normal((V, nmax))[:, :n]
    g = rng.standard_normal(nmax)[:n]
    s = cfg.get("spike", 0.0)
    feat = cfg.get("feat", "gauss")
    if feat == "gauss":
        X = np.sqrt(1 - s) * E + np.sqrt(s) * g[None]
    elif feat == "orth":
        Qm, _ = np.linalg.qr(np.random.default_rng(50_000 + seed + n).standard_normal((n, V)))
        X = np.sqrt(n) * Qm.T
    trng = np.random.default_rng(20_000 + seed)
    tgt = cfg.get("target", "iid")
    A0 = trng.standard_normal((m, V))
    a0 = trng.standard_normal((m, 1))
    b = cfg.get("tshare", 0.0)
    A = (np.sqrt(1 - b) * A0 + np.sqrt(b) * a0) * cfg.get("tscale", 1.0)
    if tgt == "teacher":            # W* in R^(m x n): the task changes with n (the referee's `gauss`)
        Ws = rng.standard_normal((m, nmax))[:, :n] / np.sqrt(n)
        A = Ws @ X.T
    elif tgt == "spectral":         # A = Z f(M) D^(-1/2): mode energies e_k = f(lam_k)^2, f given per width
        lam, Q, _ = modes(p, X)
        f = cfg["f"](lam, n)
        Z = trng.standard_normal((m, len(lam)))
        A = (Z * f) @ Q.T / np.sqrt(p)
    return X, cfg.get("kappa", 1.0) * A


def modes(p, X):
    n = X.shape[1]
    Y = np.sqrt(p)[:, None] * X / np.sqrt(n)
    Q, sv, _ = np.linalg.svd(Y, full_matrices=False)
    lam = sv**2
    keep = lam > 1e-12 * lam.max()
    return lam[keep], Q[:, keep], None


def simulate(cfg, n, seed, eta0s, opt, T, P, tau, betas=(0.9, 0.95), track=False):
    p = cfg["p"]
    X, A = instance(cfg, n, seed)
    m, V = A.shape
    drng = np.random.default_rng(10_000 + seed)
    L = len(eta0s)
    W = np.zeros((L, m, n))
    m1 = np.zeros_like(W)
    v2 = np.zeros_like(W)
    lrs = schedule(T) if cfg.get("sched", "demo") == "demo" else np.ones(T)
    eta = np.asarray(eta0s)[:, None, None] / n
    b1, b2 = betas
    hist = []
    for t in range(1, T + 1):
        cnt = drng.multinomial(P, p).astype(float)
        zeta = drng.standard_normal((m, V))
        R = W @ X.T - A[None]
        Bm = cnt * R - np.sqrt(cnt) * tau * zeta[None]
        G = Bm @ X
        if opt == "sign":
            u = np.sign(G)
        elif opt == "sgd":
            m1 = b1 * m1 + (1 - b1) * G
            u = m1 / (1 - b1**t) / P
        elif opt == "adam":
            m1 = b1 * m1 + (1 - b1) * G
            v2 = b2 * v2 + (1 - b2) * G * G
            u = (m1 / (1 - b1**t)) / (np.sqrt(v2 / (1 - b2**t)) + 1e-30)
        W -= eta * lrs[t - 1] * u
        if track:
            R = W @ X.T - A[None]
            hist.append(0.5 * np.einsum("lmv,v->l", R * R, p) / m)
    R = W @ X.T - A[None]
    out = 0.5 * np.einsum("lmv,v->l", R * R, p) / m
    return (out, np.array(hist)) if track else out


def spectrum(cfg, n, seed):
    """(lam, Q2, e0, null_v) of an instance: mode curvatures, squared eigenvectors, initial mode energies per row."""
    p = cfg["p"]
    X, A = instance(cfg, n, seed)
    lam, Q, _ = modes(p, X)
    rt = -A * np.sqrt(p)
    z = rt @ Q
    e0 = (z**2).mean(0)
    null = ((rt - z @ Q.T) ** 2).mean(0)
    return lam, Q**2, e0, null


def _adam(rho2, pers):
    """Adam gains at per-entry SNR^2 rho2 (L,), of which the share pers (L,) persists over the second-moment window:
    v_ij = sigma_N^2 (1 + rho_f^2 + r_ij^2), r ~ N(0, rho_p^2). Returns (gain on a persistent signal, gain on fresh
    parts, white variance), all per unit sigma_N."""
    rp, rf = pers * rho2, (1 - pers) * rho2
    r2 = (rp / (1 + rf))[..., None] * GH_X**2
    a32 = ((1 + r2) ** -1.5 * GH_W).sum(-1)
    a12 = ((1 + r2) ** -0.5 * GH_W).sum(-1)
    a1 = ((1 + r2) ** -1.0 * GH_W).sum(-1)
    f2 = (r2 / (1 + r2) * GH_W).sum(-1)
    nu = f2 - rp / (1 + rf) * a32**2 + KAPPA_ADAM**2 * (a1 - a12**2) + (C2_ADAM - KAPPA_ADAM**2) * a1
    sc = 1 / np.sqrt(1 + rf)
    return KAPPA_ADAM * a32 * sc, KAPPA_ADAM * a12 * sc, nu


def _bussgang(rho2, opt):
    """(c_s, c_n, nu2) for per-entry SNR^2 rho2 (arrays)."""
    if opt == "sgd":
        return np.ones_like(rho2), np.ones_like(rho2), np.zeros_like(rho2)
    if opt == "sign":
        q = rho2 / (1 + rho2)
        c = np.sqrt(2 / np.pi) / np.sqrt(1 + rho2)
        return c, c, 1 - 2 / np.pi + 0 * q
    r2 = rho2[..., None] * GH_X**2
    a32 = ((1 + r2) ** -1.5 * GH_W).sum(-1)
    a12 = ((1 + r2) ** -0.5 * GH_W).sum(-1)
    a1 = ((1 + r2) ** -1.0 * GH_W).sum(-1)
    f2 = (r2 / (1 + r2) * GH_W).sum(-1)
    nu_p = f2 - rho2 * a32**2
    nu_f = KAPPA_ADAM**2 * (a1 - a12**2) + (C2_ADAM - KAPPA_ADAM**2) * a1
    return KAPPA_ADAM * a32, KAPPA_ADAM * a12, nu_p + nu_f


def nsr(lam, Q2, e0, null, p, n, eta0s, opt, T, P, tau, betas=(0.9, 0.95), sched="demo", track=False, white=1.0,
        mult=True, persist=True, final=False):
    """Final population loss per eta0 from the spectral recursion. State per (lr, mode): cov of (z, mz, me)."""
    L, K = len(eta0s), len(lam)
    b1 = 0.0 if opt == "sign" else betas[0]
    b2 = betas[1]
    a = np.asarray(eta0s)[:, None]
    s = schedule(T) if sched == "demo" else np.ones(T)
    C = np.zeros((L, K, 3, 3))
    C[:, :, 0, 0] = e0[None]
    vs = np.zeros(L)
    vn = np.zeros(L)
    hist = []
    cst = 0.5 * null.sum()
    for t in range(1, T + 1):
        e = C[:, :, 0, 0]
        if mult:
            rho_v = e @ Q2.T + null[None]
            N = (tau**2 + (rho_v / p[None]) @ Q2 - e) / P
        else:
            N = np.full((L, K), tau**2 / P)
        N = np.maximum(N, 1e-300)
        sig = (lam * e).sum(1)
        noi = (lam * N).sum(1)
        if opt == "adam":
            vs = b2 * vs + (1 - b2) * sig
            vn = b2 * vn + (1 - b2) * noi
            sig_h, noi_h = vs / (1 - b2**t), vn / (1 - b2**t)
        else:
            sig_h, noi_h = sig, noi
        rho2 = sig_h / noi_h
        bc = 1 - b1**t if b1 > 0 else 1.0
        if opt == "adam" and persist:
            pk = np.clip(C[:, :, 1, 1] / bc**2 / np.maximum(e, 1e-300), 0, 1) if t > 1 else np.ones((L, K))
            pers = (lam * e * pk).sum(1) / np.maximum(sig, 1e-300)
            cp, cf, nu2 = _adam(rho2, pers)
            gs = (pk * cp[:, None] + (1 - pk) * cf[:, None]) / np.sqrt(noi_h)[:, None]
            gn = (cf / np.sqrt(noi_h))[:, None]
        elif opt == "sgd":
            gs = gn = np.ones((L, 1))
            nu2 = np.zeros(L)
        else:
            cs, cn, nu2 = _bussgang(rho2, opt)
            gs, gn = (cs / np.sqrt(noi_h))[:, None], (cn / np.sqrt(noi_h))[:, None]
        al = a * s[t - 1] * lam[None] / bc                       # (L, K)
        A = np.zeros((L, K, 3, 3))
        A[:, :, 1, 0] = 1 - b1
        A[:, :, 1, 1] = b1
        A[:, :, 2, 2] = b1
        A[:, :, 0, 0] = 1 - al * gs * (1 - b1)
        A[:, :, 0, 1] = -al * gs * b1
        A[:, :, 0, 2] = -al * gn * b1
        bz = -al * gn * (1 - b1)                        # coefficient of the fresh noise in z
        bvec = np.zeros((L, K, 3))
        bvec[:, :, 0] = bz
        bvec[:, :, 2] = 1 - b1
        C = A @ C @ A.transpose(0, 1, 3, 2) + N[:, :, None, None] * bvec[:, :, :, None] * bvec[:, :, None, :]
        C[:, :, 0, 0] += white * (a * s[t - 1]) ** 2 * nu2[:, None] * lam[None] / n
        if track:
            hist.append(0.5 * C[:, :, 0, 0].sum(1) + cst)
    out = 0.5 * C[:, :, 0, 0].sum(1) + cst
    if final:
        return out, C[:, :, 0, 0]
    return (out, np.array(hist)) if track else out


def parab_opt(octs, logl, half=4):
    """Vertex of a parabola through the points within `half` grid steps of the minimum; (optimum, flagged)."""
    ll = np.where(np.isfinite(logl), logl, 1e3)
    k = int(np.argmin(ll))
    for h in (half, 2, 1):
        j = slice(max(0, k - h), min(len(octs), k + h + 1))
        if j.stop - j.start < 3:
            continue
        aa, bb, _ = np.polyfit(octs[j], ll[j], 2)
        if aa > 0 and octs[j][0] <= -bb / (2 * aa) <= octs[j][-1]:
            return -bb / (2 * aa), k in (0, len(octs) - 1)
    return octs[k], True


def find_opt(fn, lo=-8.0, hi=10.0, fine=0.125, half=1.5):
    """fn(eta0s) -> losses. Coarse 1-octave scan, then a fine grid around its minimum and a parabola fit."""
    co = np.arange(lo, hi + 1e-9, 1.0)
    with np.errstate(all="ignore"):
        lc = np.log(fn(2.0**co))
        o0 = co[int(np.argmin(np.where(np.isfinite(lc), lc, 1e3)))]
        fo = o0 + np.arange(-half, half + 1e-9, fine)
        ll = np.log(fn(2.0**fo))
    o, edge = parab_opt(fo, ll)
    return o, edge, fo, ll
