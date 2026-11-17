"""Shared machinery for block0.py / contraction_cost.py (p127 sections 7-8)."""
import itertools
import math
import numpy as np
from scipy import special

SQ2 = math.sqrt(2.0)
D_H = 8


# ---------------- (7.1) and (2.6) -----------------
def compositions(T, D):
    """All r in N^T with |r| = D (rows)."""
    out = []
    for c in itertools.combinations(range(D + T - 1), T - 1):
        b = (-1,) + c + (D + T - 1,)
        out.append([b[i + 1] - b[i] - 1 for i in range(T)])
    return np.array(out, dtype=np.int64)


def eq71(Sig, a, k, R=None, drop_diag=False):
    """k! sum_{|r|=k+2} a^r/r! e^{r^T Sig r/2} (r r^T - diag r) (or its contraction with R)."""
    rs = compositions(len(a), k + 2)
    logc = (rs * np.log(a)).sum(1) - special.gammaln(rs + 1).sum(1) + 0.5 * np.einsum('ni,ij,nj->n', rs, Sig, rs)
    c = math.factorial(k) * np.exp(logc)
    if R is None:
        mat = rs[:, :, None] * rs[:, None, :] - (0 if drop_diag else np.einsum('ni,ij->nij', rs, np.eye(len(a))))
        return np.einsum('n,nij->ij', c, mat)
    q = np.einsum('ni,ij,nj->n', rs, R, rs) - (0 if drop_diag else rs @ np.diag(R))
    return c @ q


def direct26(Sig, a, k):
    """sum over index tuples (i,j,i_1..i_k) of a_i a_j prod a exp(v^T Sig v/2) -> matrix (i,j)."""
    T = len(a)
    M = np.zeros((T, T))
    for tup in itertools.product(range(T), repeat=k + 2):
        v = np.bincount(tup, minlength=T)
        M[tup[0], tup[1]] += np.prod(a[list(tup)]) * math.exp(0.5 * v @ Sig @ v)
    return M


# ---------------- (7.2) generating function -----------------
def gf_moment(w, beta, k, s2):
    """E[Y^beta Z^k | q] by (7.2); w, beta per distinct token."""
    D = k + sum(beta)
    j = np.arange(k + 1)
    fj = special.gammaln(j + 1)
    poly = np.zeros(k + 1)
    poly[0] = 1.0
    for wc, bc in zip(w, beta):
        f = np.exp(j * math.log(wc) - fj + 0.5 * s2 * (j + bc - D * wc) ** 2)
        poly = np.convolve(poly, f)[:k + 1]
    return math.factorial(k) * poly[k]


def gf_forward(w, k, s2):
    """E[sum_c w_c^2 Y_c^2 Z^k] with the two-polynomial (unmarked / one-marked) trick."""
    D = k + 2
    j = np.arange(k + 1)
    fj = special.gammaln(j + 1)
    P0 = np.zeros(k + 1)
    P0[0] = 1.0
    P1 = np.zeros(k + 1)
    for wc in w:
        U = np.exp(j * math.log(wc) - fj + 0.5 * s2 * (j - D * wc) ** 2)
        Mk = wc ** 2 * np.exp(j * math.log(wc) - fj + 0.5 * s2 * (j + 2 - D * wc) ** 2)
        P1 = np.convolve(P1, U)[:k + 1] + np.convolve(P0, Mk)[:k + 1]
        P0 = np.convolve(P0, U)[:k + 1]
    return math.factorial(k) * P1[k]


def gf_bivariate(w1, w2, b1, b2, k1, k2, S):
    """E[Y1^b1 Y2^b2 Z1^k1 Z2^k2] by bivariate generating polynomials (eta^T S eta / 2)."""
    D1, D2 = k1 + sum(b1), k2 + sum(b2)
    j1 = np.arange(k1 + 1)[:, None]
    j2 = np.arange(k2 + 1)[None, :]
    poly = np.zeros((k1 + 1, k2 + 1))
    poly[0, 0] = 1.0
    for c in range(len(w1)):
        e1 = j1 + b1[c] - D1 * w1[c]
        e2 = j2 + b2[c] - D2 * w2[c]
        q = 0.5 * (S[0, 0] * e1 ** 2 + 2 * S[0, 1] * e1 * e2 + S[1, 1] * e2 ** 2)
        with np.errstate(divide='ignore'):
            lw = np.where(j1 > 0, j1 * np.log(w1[c] if w1[c] > 0 else 1e-300), 0.0) + \
                np.where(j2 > 0, j2 * np.log(w2[c] if w2[c] > 0 else 1e-300), 0.0)
        f = np.exp(lw - special.gammaln(j1 + 1) - special.gammaln(j2 + 1) + q)
        if w1[c] == 0:
            f[1:, :] = 0
        if w2[c] == 0:
            f[:, 1:] = 0
        new = np.zeros_like(poly)
        for a in range(k1 + 1):
            for b in range(k2 + 1):
                new[a:, b:] += poly[a, b] * f[:k1 + 1 - a, :k2 + 1 - b]
        poly = new
    return math.factorial(k1) * math.factorial(k2) * poly[k1, k2]


def poslevel(rows, S, betas, ks):
    """(2.6) at position level. rows: list of token strings (prefixes); S: JxJ row score covariance;
    betas: list (per row) of dict token->beta (put on one representative position); ks: per-row Z powers.
    Returns E[prod_i Y_i^beta_i Z_i^k_i] by summing over position tuples."""
    J = len(rows)
    offs = np.cumsum([0] + [len(r) for r in rows])
    n = offs[-1]
    toks = [c for r in rows for c in r]
    rid = [i for i, r in enumerate(rows) for _ in r]
    Sg = np.array([[S[rid[u], rid[v]] * (toks[u] == toks[v]) for v in range(n)] for u in range(n)])
    Hm = np.zeros((n, n))  # h = Hm g
    for i, r in enumerate(rows):
        t = len(r)
        Hm[offs[i]:offs[i + 1], offs[i]:offs[i + 1]] = np.eye(t) - 1.0 / t
    Sh = Hm @ Sg @ Hm.T
    base = np.zeros(n)
    for i, r in enumerate(rows):
        for c, b in betas[i].items():
            base[offs[i] + r.index(c)] += b
    tot = 0.0
    ranges = [range(offs[i], offs[i + 1]) for i in range(J) for _ in range(ks[i])]
    wts = [1.0 / len(rows[i]) for i in range(J) for _ in range(ks[i])]
    pw = np.prod(wts) if wts else 1.0
    for tup in itertools.product(*ranges):
        v = base.copy()
        for u in tup:
            v[u] += 1
        tot += math.exp(0.5 * v @ Sh @ v)
    return pw * tot


# ---------------- Laplace quadrature (no RoPE) -----------------
def gh(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return x, w / math.sqrt(math.pi)


def ugrid(lo, hi, h):
    u = np.arange(lo, hi + h / 2, h)
    return u, np.full(u.size, h)


def outer_same(n):
    """chi_8 outer: returns s2 nodes (theta=sigma=1, d=8) and weights."""
    x, w = special.roots_genlaguerre(n, 3.0)
    return 2 * x / 64.0, w / math.gamma(4.0)


def outer_wishart(n1, nz, n2):
    """(R1, Z, R2) parameterisation: returns chol factors L (N,2,2) of S and weights."""
    x1, w1 = special.roots_genlaguerre(n1, 3.0)
    z, wz = gh(nz)
    x2, w2 = special.roots_genlaguerre(n2, 2.5)
    R1 = np.sqrt(2 * x1)
    Z = SQ2 * z
    R2 = np.sqrt(2 * x2)
    A, B, C = np.meshgrid(R1, Z, R2, indexing='ij')
    W = (w1[:, None, None] / math.gamma(4.0)) * wz[None, :, None] * (w2[None, None, :] / math.gamma(3.5))
    L = np.zeros(A.shape + (2, 2))
    L[..., 0, 0] = A
    L[..., 1, 0] = B
    L[..., 1, 1] = C
    return L.reshape(-1, 2, 2) / D_H, W.ravel()


def outer_indep(n1, n2):
    """Wrong-variant control: rows tensorised (independent q's -> S12 = 0)."""
    x1, w1 = special.roots_genlaguerre(n1, 3.0)
    x2, w2 = special.roots_genlaguerre(n2, 3.0)
    A, C = np.meshgrid(np.sqrt(2 * x1), np.sqrt(2 * x2), indexing='ij')
    W = np.outer(w1, w2) / 36.0
    L = np.zeros(A.shape + (2, 2))
    L[..., 0, 0] = A
    L[..., 1, 1] = C
    return L.reshape(-1, 2, 2) / D_H, W.ravel()


def laplace(terms, W, kind, outer, ng=40, ugr=(-24.0, 14.0, 0.5), chunk=None, gamma_factor=True):
    """sum over terms (coef, beta (J,ntok), r (J,)) of E_q prod_i 1/Gamma(r_i) int lam^{r-1} prod_c L_c dlam.
    W: (J, ntok) weights w_ic. kind 'same': rows share one query (outer=(s2, wts));
    'chol': J=2 rows with chol factors (outer=(L, wts))."""
    J, ntok = W.shape
    u, hu = ugrid(*ugr)
    lam = np.exp(u)
    nodes, ow = outer
    No = len(ow)
    x, wx = gh(ng)
    if kind == 'chol':
        X1, X2 = np.meshgrid(x, x, indexing='ij')
        X1, X2 = X1.ravel(), X2.ravel()
        WX = np.outer(wx, wx).ravel()
    if chunk is None:
        per = (u.size ** max(J, 2)) + u.size * (x.size if kind == 'same' else WX.size)
        chunk = max(1, int(2e7 // per))
    total = 0.0
    lamgrid = np.meshgrid(*([lam] * J), indexing='ij')
    for s0 in range(0, No, chunk):
        sl = slice(s0, min(No, s0 + chunk))
        nc = sl.stop - sl.start
        cache = {}

        def Lc(c, bc):
            key = (c, tuple(bc))
            if key in cache:
                return cache[key]
            if kind == 'same':
                s2 = nodes[sl]
                s = np.sqrt(s2)
                bt = float(sum(bc))
                eH = np.exp(bt * s2[:, None] + SQ2 * s[:, None] * x[None, :])  # (nc, ng)
                gw = np.broadcast_to(wx, eH.shape)
                eHs = [eH] * J
                pref = np.exp(0.5 * bt ** 2 * s2)
            else:
                Lch = nodes[sl]  # (nc,2,2)
                S = Lch @ np.swapaxes(Lch, 1, 2)
                b = np.array(bc, float)
                m = S @ b  # (nc,2)
                if W[1, c] == 0 and b[1] == 0:  # 1-D marginal suffices
                    eHs = [np.exp(m[:, 0, None] + SQ2 * Lch[:, 0, 0, None] * x[None, :]), None]
                    gw = np.broadcast_to(wx, eHs[0].shape)
                elif W[0, c] == 0 and b[0] == 0:
                    sd = np.sqrt(S[:, 1, 1])
                    eHs = [None, np.exp(m[:, 1, None] + SQ2 * sd[:, None] * x[None, :])]
                    gw = np.broadcast_to(wx, eHs[1].shape)
                else:
                    eHs = [np.exp(m[:, 0, None] + SQ2 * Lch[:, 0, 0, None] * X1[None, :]),
                           np.exp(m[:, 1, None] + SQ2 * (Lch[:, 1, 0, None] * X1[None, :] +
                                                         Lch[:, 1, 1, None] * X2[None, :]))]
                    gw = np.broadcast_to(WX, eHs[0].shape)
                pref = np.exp(0.5 * np.einsum('i,nij,j->n', b, S, b))
            # factor exp(-sum_i lam_i w_ic e^{H_i}) = prod_i A_i; contract the quadrature axis with BLAS
            facs = []
            for i in range(J):
                if eHs[i] is None or W[i, c] == 0:
                    facs.append(None)
                else:
                    facs.append(np.exp(-lam[None, :, None] * W[i, c] * eHs[i][:, None, :]))  # (nc,Nu,G)
            if J == 1:
                val = np.einsum('nug,ng->nu', facs[0], gw) if facs[0] is not None else np.ones((nc, u.size))
            else:
                A = [f if f is not None else np.ones((nc, u.size, gw.shape[-1])) for f in facs]
                val = (A[0] * gw[:, None, :]) @ np.swapaxes(A[1], 1, 2)  # (nc,Nu,Nu)
            val = val * pref.reshape((nc,) + (1,) * J)
            cache[key] = val
            return val

        for coef, beta, r in terms:
            prod = np.ones((nc,) + (u.size,) * J)
            for c in range(ntok):
                if np.all(W[:, c] == 0) and np.all(beta[:, c] == 0):
                    continue
                prod = prod * Lc(c, beta[:, c])
            for i in range(J):
                p = r[i] if gamma_factor else 1
                shp = [1] * (J + 1)
                shp[i + 1] = u.size
                prod = prod * (lam ** p * hu).reshape(shp)
                if gamma_factor:
                    prod = prod / math.gamma(r[i])
            total += coef * (prod.reshape(nc, -1).sum(1) @ ow[sl])
    return total


def row_weights(prefix, toks):
    t = len(prefix)
    return np.array([prefix.count(c) / t for c in toks])


# ---------------- brute-force Monte Carlo of the block-0 law -----------------
def rot_keys(k, delta, omega):
    """R_delta applied plane-wise to k (..., 8); planes (0,1),(2,3),(4,5),(6,7)."""
    out = np.empty_like(k)
    for j, w in enumerate(omega):
        c, s = math.cos(w * delta), math.sin(w * delta)
        a, b = k[..., 2 * j], k[..., 2 * j + 1]
        out[..., 2 * j] = c * a - s * b
        out[..., 2 * j + 1] = s * a + c * b
    return out


def mc(seqs, monos=(), n=10**7, chunk=200000, seed=0, omega=None, theta=1.0):
    """Rows = all (seq, t). Returns rows, Omega mean/se (MxM), monomial mean/se.
    mono = ((row, u), (row, u), ...) with 1-based positions; value = prod p_{row,u}."""
    toks = sorted(set(''.join(seqs)))
    ti = {c: i for i, c in enumerate(toks)}
    rows = [(b, t) for b, s in enumerate(seqs) for t in range(1, len(s) + 1)]
    ridx = {r: i for i, r in enumerate(rows)}
    M = len(rows)
    rng = np.random.default_rng(seed)
    S1 = np.zeros((M, M))
    S2 = np.zeros((M, M))
    m1 = np.zeros(len(monos))
    m2 = np.zeros(len(monos))
    done = 0
    while done < n:
        N = min(chunk, n - done)
        q = rng.standard_normal((N, len(toks), D_H))
        k = rng.standard_normal((N, len(toks), D_H))
        rotk = {}
        P = []
        PI = np.zeros((N, M, len(toks)))
        for i, (b, t) in enumerate(rows):
            s = seqs[b]
            qq = q[:, ti[s[t - 1]]]
            g = np.empty((N, t))
            for u in range(1, t + 1):
                kk = k[:, ti[s[u - 1]]]
                if omega is not None:
                    key = (ti[s[u - 1]], u - t)
                    if key not in rotk:
                        rotk[key] = rot_keys(kk, u - t, omega)
                    kk = rotk[key]
                g[:, u - 1] = theta * np.einsum('nd,nd->n', qq, kk) / D_H
            g -= g.max(1, keepdims=True)
            p = np.exp(g)
            p /= p.sum(1, keepdims=True)
            P.append(p)
            for u in range(1, t + 1):
                PI[:, i, ti[s[u - 1]]] += p[:, u - 1]
        Om = np.einsum('nic,njc->nij', PI, PI)
        S1 += Om.sum(0)
        S2 += (Om ** 2).sum(0)
        for mi, mono in enumerate(monos):
            v = np.ones(N)
            for (r, u) in mono:
                v = v * P[ridx[r]][:, u - 1]
            m1[mi] += v.sum()
            m2[mi] += (v ** 2).sum()
        done += N
    mean = S1 / n
    se = np.sqrt(np.maximum(S2 / n - mean ** 2, 0) / (n - 1))
    mm = m1 / n
    mse = np.sqrt(np.maximum(m2 / n - mm ** 2, 0) / (n - 1))
    return rows, mean, se, mm, mse


# ---------------- RoPE Laplace (one query token; one or two rows) -----------------
def outer_planes(n, nplanes=4):
    """Plane norms rho_j = ||q_j||^2 ~ chi^2_2 iid: nodes (N,4), weights."""
    x, w = special.roots_genlaguerre(n, 0.0)
    grids = np.meshgrid(*([x] * nplanes), indexing='ij')
    rho = np.stack([2 * g.ravel() for g in grids], 1)
    W = np.ones_like(grids[0])
    for j in range(nplanes):
        shp = [1] * nplanes
        shp[j] = n
        W = W * w.reshape(shp)
    return rho, W.ravel()


def rope_laplace(prefixes, omega, numer, n_plane=8, ng=12, ugr=(-20.0, 13.0, 0.5), theta=1.0, chunk=64):
    """Rows share one query token. numer: 'diag' -> E sum_c pi_c^2 (J=1); 'cross' -> E sum_c pi_1c pi_2c (J=2)."""
    J = len(prefixes)
    toks = sorted(set(''.join(prefixes)))
    occ = {c: [(i, u - len(p), 1.0 / len(p)) for i, p in enumerate(prefixes) for u in range(1, len(p) + 1)
               if p[u - 1] == c] for c in toks}
    u, hu = ugrid(*ugr)
    lam = np.exp(u)
    rho, ow = outer_planes(n_plane, len(omega))
    x, wx = gh(ng)
    om = np.asarray(omega)
    total = 0.0
    for s0 in range(0, len(ow), chunk):
        sl = slice(s0, min(len(ow), s0 + chunk))
        nc = sl.stop - sl.start
        Lc, Nc = {}, {}
        for c in toks:
            dl = np.array([d for _, d, _ in occ[c]], float)
            ri = np.array([i for i, _, _ in occ[c]])
            wa = np.array([w for _, _, w in occ[c]])
            cosm = np.cos(om[None, None, :] * (dl[:, None, None] - dl[None, :, None]))  # (m,m,4)
            C = theta ** 2 / D_H ** 2 * np.einsum('abj,nj->nab', cosm, rho[sl])
            ev, V = np.linalg.eigh(C)
            rk = int(max(1, (ev > 1e-10 * ev[:, -1:]).sum(1).max()))
            ev, V = np.clip(ev[:, -rk:], 0, None), V[:, :, -rk:]
            grids = np.meshgrid(*([x] * rk), indexing='ij')
            Xi = np.stack([g.ravel() for g in grids], 0)  # (rk, G)
            GW = np.ones(Xi.shape[1])
            for gq in np.meshgrid(*([wx] * rk), indexing='ij'):
                GW = GW * gq.ravel()
            G = np.einsum('nar,nr,rg->nag', V, np.sqrt(ev), SQ2 * Xi)  # (nc, m, G)
            S = np.stack([np.einsum('a,nag->ng', wa * (ri == i), np.exp(G)) for i in range(J)], 1)  # (nc,J,G)
            A = [np.exp(-lam[None, :, None] * S[:, i, None, :]) for i in range(J)]  # (nc,Nu,G)
            if J == 1:
                Lc[c] = A[0] @ GW
                Nc[c] = np.einsum('nug,g,ng->nu', A[0], GW, S[:, 0] ** 2)
            else:
                Lc[c] = (A[0] * GW) @ np.swapaxes(A[1], 1, 2)
                Nc[c] = (A[0] * (GW * S[:, 0])[:, None, :]) @ np.swapaxes(A[1] * S[:, 1, None, :], 1, 2)
        acc = 0.0
        for c in toks:
            p = Nc[c]
            for b in toks:
                if b != c:
                    p = p * Lc[b]
            acc = acc + p
        if J == 1:
            acc = acc * (lam ** 2 * hu)[None, :]  # r = 2: lam^{r-1} dlam = lam^2 du, Gamma(2) = 1
        else:
            acc = acc * (lam * hu)[None, :, None] * (lam * hu)[None, None, :]
        total += acc.reshape(nc, -1).sum(1) @ ow[sl]
    return total
