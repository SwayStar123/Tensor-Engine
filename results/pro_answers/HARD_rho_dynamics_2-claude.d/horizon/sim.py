"""Pre-norm ReLU-MLP residual stack, T sign steps, batch B, scalar normed read (frozen r), frozen embedding.
h_{l+1} = h_l + c W2_l relu(W1_l N(h_l)); f = r.N(h_{L+1})/n; loss 0.5 (f-y)^2; per-entry lr eta/n.  numpy only."""
import numpy as np
FT = np.float32

def simulate(n, L, c, eta1, eta2, T, ys, seed=0, s1=1.2, s2=1.3, q0=1.0, R=1.0, probe="train", B=1, rec=True):
    """ys: array (T, B) of targets. probe: 'train' (batch element 0; needs fixed batch) or 'fresh'.
    The batch inputs are fixed across steps (B = 1: one example) unless ys has attribute resample."""
    g = np.random.default_rng(seed)
    X = g.normal(0, np.sqrt(q0), (B, n)).astype(FT)
    xp = X[:1] if probe == "train" else g.normal(0, np.sqrt(q0), (1, n)).astype(FT)
    r = g.normal(0, np.sqrt(R), n).astype(FT)
    W1 = [g.normal(0, s1 / np.sqrt(n), (n, n)).astype(FT) for _ in range(L)]
    W2 = [g.normal(0, s2 / np.sqrt(n), (n, n)).astype(FT) for _ in range(L)]
    W20 = [w.copy() for w in W2]
    rms = lambda h: np.sqrt((h.astype(np.float64) ** 2).mean(-1, keepdims=True)).astype(FT)

    def fwd(h):
        cache = []
        for l in range(L):
            s = rms(h); v = h / s; z = v @ W1[l].T; a = np.maximum(z, 0); gl = a @ W2[l].T
            cache.append((s, v, z, a, gl)); h = h + c * gl
        S = rms(h); v = h / S
        return h, S, v, (v @ r) / n, cache

    hist = []
    for t in range(T):
        hp, Sp, vp, fp, cp = fwd(xp.copy())
        h, S, v, f, cache = fwd(X.copy())
        chi = (f - ys[t]).astype(FT)
        d = (r[None, :] - v * f[:, None]) / S
        rec_t = dict(F=float(fp[0]), S=float(Sp[0, 0]), Fb=f.copy(), chi=chi.copy(),
                     Sl=[float(x[0][0, 0]) for x in cp], a=[x[3][0].copy() for x in cp], g=[x[4][0].copy() for x in cp],
                     v=[x[1][0].copy() for x in cp], delta=[None] * L, gd=[0.0] * L, b=[None] * L)
        for l in reversed(range(L)):
            s_l, v_l, z, a, gl = cache[l]
            if rec:
                rec_t["delta"][l] = d.copy()          # delta_{l+1}, all batch elements
                rec_t["gd"][l] = float((gl[0].astype(np.float64) @ d[0]) / n)
            w = d @ W2[l]
            bz = (z > 0) * w
            if rec:
                rec_t["b"][l] = bz[0].copy()
            G2 = np.sign((chi[:, None] * d).T @ a)
            G1 = np.sign((chi[:, None] * bz).T @ v_l)
            dv = bz @ W1[l]
            d = d + c * (dv - v_l * ((v_l * dv).sum(-1, keepdims=True) / n)) / s_l
            if eta1:
                W1[l] -= FT(eta1 / n) * G1
            W2[l] -= FT(eta2 / n) * G2
        hist.append(rec_t)
    hp, Sp, vp, fp, cp = fwd(xp.copy())
    fin = dict(F=float(fp[0]), S=float(Sp[0, 0]), Sl=[float(x[0][0, 0]) for x in cp], a=[x[3][0] for x in cp],
               g=[x[4][0] for x in cp], v=[x[1][0] for x in cp])
    xi = np.array([W20[l] @ fin["a"][l] for l in range(L)], dtype=np.float64)      # init last map on the terminal features
    U = np.array(fin["g"], dtype=np.float64)                                       # U_l / c
    return dict(hist=hist, fin=fin, xi=xi, U=U, r=r, h1=xp[0].astype(np.float64), n=n, L=L, c=c, R=R, q0=q0)

def off(A, B_=None):
    B_ = A if B_ is None else B_
    M = A @ B_.T / A.shape[1]
    return float(M.sum() - np.trace(M))

def tr(A, B_=None):
    B_ = A if B_ is None else B_
    return float((A * B_).sum() / A.shape[1])

def gram_stats(o, split="reg"):
    """rho, J, and the split U/c = N + A. split 'init': N = W2(0) a^T. split 'reg': N = residual of W2(0) a^T after
    regression on the block's own backward history delta^s_{l+1} (training input 0, all s)."""
    U, xi, L, n, c = o["U"], o["xi"], o["L"], o["n"], o["c"]
    if split == "init":
        N = xi
    else:
        N = np.empty_like(xi)
        for l in range(L):
            Bm = np.array([h["delta"][l][0] for h in o["hist"]], dtype=np.float64).T
            coef = np.linalg.lstsq(Bm, xi[l], rcond=None)[0]
            N[l] = xi[l] - Bm @ coef
    A = U - N
    D, Q = tr(U), tr(U) + off(U)
    J = Q / D
    DA, QA = tr(A), tr(A) + off(A)
    res = dict(rho=(J - 1) / (L - 1), J=J, D=D, Q=Q, NN=off(N), ND=2 * off(N, A), DD=off(A), DN=tr(N), DA=DA,
               diagNA=2 * tr(N, A), JA_over_L=QA / DA / L, share=DA / D, QA=QA, QN=tr(N) + off(N))
    return res, N, A
