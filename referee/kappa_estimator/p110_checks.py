"""P110: exact readout integration with the realised residual (and P115 §2, the same formulas in other notation).

Every identity is checked against brute force over the Gaussian it integrates, with a wrong variant as control."""
import numpy as np

from common import check, control, hess, mse, residual, softmax, summary

rng = np.random.default_rng(110)
LAM = 0.7


def direct(R, Q, hH, hT, yH, yT):
    """(a, b) of the stated model at one readout draw R."""
    V = R.shape[1]
    fH, fT = R @ hH, R @ hT
    u, r, H = residual(fH, yH), residual(fT, yT), hess(fH)
    fdot = -LAM * V * R @ (Q @ (R.T @ r))
    return -u @ fdot, fdot @ H @ fdot


def tape(Q, hH, hT):
    X = np.stack([hH, hT], 1)
    P = X @ np.linalg.pinv(X)
    Pi = np.eye(len(hH)) - P
    return X, Pi, np.trace(Q @ Pi), np.trace(Q @ Pi @ Q.T @ Pi), np.trace(Q @ Pi @ Q @ Pi)


def conditional(F, Q, hH, hT, yH, yT, swap=False):
    """P110 (4)-(5): E[a | F], E[b | F]. ``swap`` is the control: Q^T where the answer insists on Q (alpha<->beta, cross)."""
    V = len(hH)
    X, Pi, tau, al, be = tape(Q, hH, hT)
    if swap:
        al, be = be, al
    M = F @ np.linalg.pinv(X)
    fH, fT = F[:, 0], F[:, 1]
    u, r, H = residual(fH, yH), residual(fT, yT), hess(fH)
    t, rho = M.T @ r, r @ r
    mu = M @ Q @ t + tau / V**2 * r
    cross = (M @ Q.T @ Pi @ Q @ t) if swap else (M @ Q @ Pi @ Q @ t)
    Ea = LAM * V * u @ mu
    Eb = LAM**2 * V**2 * (mu @ H @ mu
                          + (rho * np.trace(H @ M @ Q @ Pi @ Q.T @ M.T) + (t @ Q.T @ Pi @ Q @ t) * np.trace(H)
                             + 2 * r @ H @ cross) / V**2
                          + (al * rho * np.trace(H) + be * r @ H @ r) / V**4)
    return Ea, Eb


def compact(F, Q, hH, hT, yH, yT):
    """P110 Prop. 4 (17)-(18) with the preprocessing (19)-(21) and H never formed (22)."""
    V = len(hH)
    X = np.stack([hH, hT], 1)
    Uf, s, _ = np.linalg.svd(X, full_matrices=False)
    U = Uf[:, s > 1e-12 * max(s.max(), 1e-300)] if s.max() > 0 else Uf[:, :0]
    d = U.shape[1]
    B0 = U.T @ X
    Z = V * F @ B0.T @ np.linalg.inv(B0 @ B0.T) if d else np.zeros((F.shape[0], 0))
    P1, P2 = Q @ U, Q.T @ U
    q = U.T @ Q @ U
    S, T, D = P2.T @ P2 - q @ q.T, P1.T @ P1 - q.T @ q, P2.T @ P1 - q @ q
    tau = np.trace(Q) - np.trace(q)
    al = (Q**2).sum() - (P1**2).sum() - (P2**2).sum() + (q**2).sum()
    be = (Q * Q.T).sum() - 2 * np.trace(P2.T @ P1) + np.trace(q @ q)
    u, r = residual(F[:, 0], yH), residual(F[:, 1], yT)
    p = softmax(F[:, 0])
    w, rho = Z.T @ r, r @ r
    zbar = Z.T @ p
    L = (Z * p[:, None]).T @ Z - np.outer(zbar, zbar)
    c = Z.T @ (p * r) - zbar * (p @ r)
    chi, theta = p @ r**2 - (p @ r) ** 2, 1 - p @ p
    qw = q @ w
    Ea = LAM / V * (u @ Z @ qw + tau * u @ r)
    Eb = LAM**2 / V**2 * (qw @ L @ qw + 2 * c @ (tau * q + D) @ w + (tau**2 + be) * chi + rho * np.trace(L @ S)
                          + (w @ T @ w + al * rho) * theta)
    return Ea, Eb, (S, T, D, tau, al, be, U)


def case(V, K, rank=2, scale=1.0):
    Q = rng.standard_normal((V, V)) + 1.5 * np.triu(rng.standard_normal((V, V)), 1)   # strongly nonsymmetric
    hH = scale * rng.standard_normal(V) * np.sqrt(V)
    hT = scale * rng.standard_normal(V) * np.sqrt(V) if rank == 2 else (0.7 * hH if rank == 1 else 0 * hH)
    if rank == 0:
        hH = 0 * hH
    return Q, hH, hT, int(rng.integers(K)), int(rng.integers(K))


def conditional_mc():
    print("\n== Theorem 2 / Lemma 3: E[a|F], E[b|F] and Cov(Y|F) against brute force over R~ (R = M + R~ Pi)")
    for V, K in [(4, 5), (6, 3)]:
        Q, hH, hT, yH, yT = case(V, K, scale=3.0)
        X, Pi, *_ = tape(Q, hH, hT)
        F = (rng.standard_normal((K, V)) / V) @ X
        M = F @ np.linalg.pinv(X)
        N = 400_000
        Rt = rng.standard_normal((N, K, V)) / V
        R = M[None] + Rt @ Pi
        check(f"conditioning keeps F (V={V},K={K})", np.abs(R[:50] @ X - F).max() < 1e-12, "R X = F exactly")
        fH, fT = F[:, 0], F[:, 1]
        u, r, H = residual(fH, yH), residual(fT, yT), hess(fH)
        Y = np.einsum("nkv,vw,nlw,l->nk", R, Q, R, r)                  # Y = R Q R^T r
        fdot = -LAM * V * Y
        a = -fdot @ u
        b = np.einsum("nk,kl,nl->n", fdot, H, fdot)
        Ea, Eb = conditional(F, Q, hH, hT, yH, yT)
        Ea2, Eb2 = conditional(F, Q, hH, hT, yH, yT, swap=True)
        (ma, sa), (mb, sb) = mse(a), mse(b)
        check(f"E[a|F] (V={V},K={K})", abs(ma - Ea) / sa < 4, f"MC {ma:.6g}±{sa:.2g} vs {Ea:.6g}")
        check(f"E[b|F] (V={V},K={K})", abs(mb - Eb) / sb < 4, f"MC {mb:.6g}±{sb:.2g} vs {Eb:.6g}, z={abs(mb-Eb)/sb:.2f}")
        control(f"Q^T in alpha/beta/cross (V={V},K={K})", abs(mb - Eb2) / sb > 6, f"z={abs(mb-Eb2)/sb:.1f}")
        # Lemma 3, eq (6)/(7): the whole conditional covariance of Y, entrywise
        t, rho = M.T @ r, r @ r
        _, _, tau, al, be = tape(Q, hH, hT)
        c0 = M @ Q @ Pi @ Q @ t
        cov = ((rho * M @ Q @ Pi @ Q.T @ M.T + (t @ Q.T @ Pi @ Q @ t) * np.eye(K) + np.outer(c0, r) + np.outer(r, c0))
               / V**2 + (al * rho * np.eye(K) + be * np.outer(r, r)) / V**4)
        mu = M @ Q @ t + tau / V**2 * r
        emp_mu, emp_cov = Y.mean(0), np.cov(Y.T)
        se = np.sqrt(np.diag(cov) / N)
        err = np.abs(emp_cov - cov).max() / np.abs(cov).max()
        check(f"E[Y|F] = mu (V={V},K={K})", (np.abs(emp_mu - mu) / se).max() < 4.5, f"max z {(np.abs(emp_mu-mu)/se).max():.2f}")
        check(f"Cov(Y|F) eq (6) (V={V},K={K})", err < 0.01, f"max rel entry error {err:.2e}")
        bad = cov - (be - al) / V**4 * (rho * np.eye(K) - np.outer(r, r))   # alpha and beta exchanged
        errc = np.abs(emp_cov - bad).max() / np.abs(cov).max()
        control(f"alpha<->beta in Cov (V={V},K={K})", errc > 3 * err and errc > 0.01, f"err {errc:.2e} vs {err:.2e}")


def compact_identities():
    print("\n== Prop. 4 (17)-(18), preprocessing (19)-(21), H-free contractions (22): equal to (4)-(5)")
    worst = 0.0
    for rank in (2, 1, 0):
        for V, K in [(5, 7), (9, 33), (3, 2)]:
            Q, hH, hT, yH, yT = case(V, K, rank)
            X, Pi, tau, al, be = tape(Q, hH, hT)
            F = (rng.standard_normal((K, V)) / V) @ X
            Ea, Eb = conditional(F, Q, hH, hT, yH, yT)
            Ea2, Eb2, (S, T, D, tau2, al2, be2, U) = compact(F, Q, hH, hT, yH, yT)
            dir_ = [U.T @ Q @ Pi @ Q.T @ U, U.T @ Q.T @ Pi @ Q @ U, U.T @ Q @ Pi @ Q @ U]
            e = max(abs(Ea - Ea2) / (abs(Ea) + 1e-300), abs(Eb - Eb2) / abs(Eb),
                    *(np.abs(x - y).max(initial=0.0) for x, y in zip((S, T, D), dir_)), abs(tau - tau2), abs(al - al2), abs(be - be2))
            worst = max(worst, e)
    check("compact = coordinate-free (ranks 2, 1, 0)", worst < 1e-9, f"max rel diff {worst:.1e}")


def unconditional(V=16):
    print(f"\n== Theorem 2 integrated over F, against brute force over R; Rao-Blackwell (36) (V={V})")
    for K in (2, 8, 64, 512):
        Q, hH, hT, yH, yT = case(V, K)
        Q = Q / V
        hH, hT = hH / np.linalg.norm(hH) * np.sqrt(V), hT / np.linalg.norm(hT) * np.sqrt(V)   # RMS-normed tape
        X = np.stack([hH, hT], 1)
        N = 4000 if K <= 64 else 1500
        raw, rb = [], []
        for _ in range(N):
            R = rng.standard_normal((K, V)) / V
            raw.append(direct(R, Q, hH, hT, yH, yT))
            rb.append(conditional(R @ X, Q, hH, hT, yH, yT))
        raw, rb = np.array(raw), np.array(rb)
        for j, nm in ((0, "a"), (1, "b")):
            (m1, s1), (m2, s2) = mse(raw[:, j]), mse(rb[:, j])
            zz = abs(m1 - m2) / np.hypot(s1, s2)
            check(f"E{nm} raw MC = E_F[E[{nm}|F]] (K={K})", zz < 4,
                  f"{m1:.5g}±{s1:.2g} vs {m2:.5g}±{s2:.2g}; Var ratio {raw[:, j].var()/rb[:, j].var():.1f}x")
            check(f"Rao-Blackwell Var reduction {nm} (K={K})", rb[:, j].var() <= raw[:, j].var(), "")


def wishart_reduction():
    print("\n== §5: h_H = h_T, Q = I/V; (23)-(27) against W ~ Wishart(V-1); (30)-(32); zero logit (33)-(35)")
    V = 6
    for K in (2, 8, 64, 512):
        v = 0.8
        N = 20_000 if K <= 64 else 3000
        zs = rng.standard_normal((N, K))
        y = 0
        Wx = rng.standard_normal((N, V - 1, K))
        G = (np.einsum("nk,nl->nkl", zs, zs) + np.einsum("nik,nil->nkl", Wx, Wx)) / V
        s_, t_, g_, d_, ze_, th_, gr, ghg = (np.empty(N) for _ in range(8))
        for n in range(N):
            f = np.sqrt(v) * zs[n]
            r, H = residual(f, y), hess(f)
            s_[n], t_[n], g_[n] = r @ r, zs[n] @ r, zs[n] @ H @ r
            d_[n], ze_[n], th_[n] = r @ H @ r, zs[n] @ H @ zs[n], np.trace(H)
            gr[n], ghg[n] = r @ G[n] @ r, r @ G[n] @ H @ G[n] @ r
        Ew1 = s_ + (t_**2 - s_) / V                                         # E_W[r^T G r | z]
        Ew2 = d_ + (2 * t_ * g_ + s_ * th_ - d_) / V + (t_**2 * ze_ - 2 * t_ * g_ - s_ * th_) / V**2   # (29)
        for nm, raw, cond in (("r^T G r (24)", gr, Ew1), ("r^T G H G r (26)/(29)", ghg, Ew2)):
            dd = raw - cond                                                 # paired on z: only W's noise is left
            zz = abs(dd.mean()) / (dd.std() / np.sqrt(N))
            check(f"{nm} K={K}", zz < 4, f"{raw.mean():.5g} vs {cond.mean():.5g} (paired z={zz:.2f})")
        if K <= 8:                                                         # (29) at one fixed z, 4e5 Wisharts
            n0 = int(np.argmax(np.abs(t_**2 * ze_ - 2 * t_ * g_ - s_ * th_)))   # a z whose D2 term is visible
            f = np.sqrt(v) * zs[n0]
            r, H = residual(f, y), hess(f)
            Wr = rng.standard_normal((400_000, V - 1, K))
            Gr = (zs[n0] * (zs[n0] @ r) + np.einsum("nik,ni->nk", Wr, Wr @ r)) / V
            val = np.einsum("nk,kl,nl->n", Gr, H, Gr)
            m, se = val.mean(), val.std() / np.sqrt(len(val))
            full, nod2 = Ew2[n0], d_[n0] + (2 * t_[n0] * g_[n0] + s_[n0] * th_[n0] - d_[n0]) / V
            check(f"(29) at fixed z (K={K})", abs(m - full) / se < 4, f"{m:.6g} vs {full:.6g} (z={abs(m-full)/se:.2f})")
            control(f"(29) without D2/V^2 (K={K})", abs(m - nod2) / se > 5, f"z={abs(m-nod2)/se:.1f}")
        # P115 (9): D1, D2 in the L_z = zz^T - I form equal P110's (27) pointwise
        diff = 0.0
        for n in range(20):
            f = np.sqrt(v) * zs[n]
            r, H = residual(f, y), hess(f)
            Lz = np.outer(zs[n], zs[n]) - np.eye(K)
            Cr = (r @ r) * np.trace(H) + r @ H @ r
            d1 = 2 * r @ H @ Lz @ r + Cr
            d2 = r @ Lz @ H @ Lz @ r - Cr
            diff = max(diff, abs(d1 - (2 * t_[n] * g_[n] + s_[n] * th_[n] - d_[n])), abs(d2 - (t_[n]**2 * ze_[n] - 2 * t_[n] * g_[n] - s_[n] * th_[n])))
        check(f"P115 (9) D1,D2 = P110 (27) pointwise K={K}", diff < 1e-10, f"{diff:.1e}")
    # (30)-(32) by exact Gauss-Hermite quadrature at K = 2, 3 (MC is too weak to separate a wrong J)
    x, w = np.polynomial.hermite_e.hermegauss(48)
    w = w / w.sum()
    for K in (2, 3):
        v = 0.8
        grids = np.meshgrid(*([x] * K), indexing="ij")
        Zg = np.stack([g.ravel() for g in grids], 1)
        Wg = np.prod(np.meshgrid(*([w] * K), indexing="ij"), 0).ravel()
        P = softmax(np.sqrt(v) * Zg)
        S2, S3 = (P**2).sum(1), (P**3).sum(1)
        r = P.copy()
        r[:, 0] -= 1
        s_ = (r**2).sum(1)
        t_ = (Zg * r).sum(1)
        Hr = P * r - P * (P * r).sum(1, keepdims=True)
        d_ = (r * Hr).sum(1)
        A, J, B = Wg @ s_, Wg @ (t_**2 - s_), Wg @ d_
        for nm, lhs, rhs in (("A (30)", A, Wg @ (1 - 2 / K + S2)), ("B (32)", B, Wg @ (S3 - S2**2 + (1 - S2) / K)),
                             ("J (31)", J, v * Wg @ (1 - S2 - 6 * S3 + 6 * S2**2))):
            check(f"{nm} quadrature K={K}", abs(lhs - rhs) < 1e-10, f"{lhs:.12g} vs {rhs:.12g}")
        wrong = v * Wg @ (1 - S2 - 4 * S3 + 4 * S2**2)
        control(f"J with 4 S3 (K={K})", abs(J - wrong) > 1e-4, f"{J:.8g} vs {wrong:.8g}")
    # zero logits, exact (33)-(34): E over z at v = 0 by the closed-form moments, then brute force
    for K, V in ((5, 4), (64, 16)):
        r = np.full(K, 1 / K)
        r[0] -= 1
        H = (np.eye(K) - 1 / K) / K
        N = 40_000
        zs = rng.standard_normal((N, K))
        Wx = rng.standard_normal((N, V - 1, K))
        Gr = (zs * (zs @ r)[:, None] + np.einsum("nik,ni->nk", Wx, Wx @ r)) / V
        val = np.einsum("nk,kl,nl->n", Gr, H, Gr)
        pred = (K - 1) / K**2 * (1 + K / V)
        zz = abs(val.mean() - pred) / (val.std() / np.sqrt(N))
        check(f"zero logit (34) K={K} V={V}", zz < 4, f"{val.mean():.6g} vs {pred:.6g} (z={zz:.2f})")
        control(f"mean-Gram prediction (K={K})", abs(val.mean() - (K - 1) / K**2) / (val.std() / np.sqrt(N)) > 5,
                f"ratio E/mean-Gram = {val.mean()/((K-1)/K**2):.3f} vs 1+K/V = {1+K/V:.3f}")


def positivity_and_invariance():
    print("\n== Prop. 7 (37)-(39); §8.3 shift invariance; bounds (13)-(14)")
    worst = 0.0
    for _ in range(200):
        V = int(rng.integers(3, 9))
        Q = rng.standard_normal((V, V))
        X = rng.standard_normal((V, 2))
        Pi = np.eye(V) - X @ np.linalg.pinv(X)
        D = Pi @ Q @ Pi
        al, be = np.trace(Q @ Pi @ Q.T @ Pi), np.trace(Q @ Pi @ Q @ Pi)
        sym, sk = (D + D.T) / 2, (D - D.T) / 2
        worst = max(worst, abs(al + be - 2 * (sym**2).sum()), abs(al - be - 2 * (sk**2).sum()))
    check("(37) alpha+-beta = 2||sym/skew||^2", worst < 1e-10, f"{worst:.1e}")
    V, K = 7, 9
    Q, hH, hT, yH, yT = case(V, K)
    R = rng.standard_normal((K, V)) / V
    a0, b0 = direct(R, Q, hH, hT, yH, yT)
    w = rng.standard_normal(V)
    a1, b1 = direct(R + np.outer(np.ones(K), w), Q, hH, hT, yH, yT)
    a2, b2 = direct(R + np.outer(np.eye(K)[0], w), Q, hH, hT, yH, yT)
    check("§8.3 a, b depend on R only via J_K R", max(abs(a1 - a0), abs(b1 - b0)) < 1e-9 * (abs(a0) + abs(b0)), "")
    control("row-0 shift changes a, b", max(abs(a2 - a0), abs(b2 - b0)) > 1e-6 * (abs(a0) + abs(b0)), "")
    # (13)-(14): pointwise |a| <= 2|lam| V ||Q|| ||R||_F^2, b <= lam^2 V^2 ||Q||^2 ||R||_F^4; then expectations
    ok, tight = True, 0.0
    for _ in range(3000):
        R = rng.standard_normal((K, V)) / V * rng.uniform(0.2, 30)
        a, b = direct(R, Q, hH, hT, yH, yT)
        nq, nr = np.linalg.norm(Q, 2), (R**2).sum()
        ok &= abs(a) <= 2 * LAM * V * nq * nr * (1 + 1e-12) and -1e-12 * LAM**2 * V**2 * nq**2 * nr**2 <= b <= LAM**2 * V**2 * nq**2 * nr**2 * (1 + 1e-12)
        tight = max(tight, b / (LAM**2 * V**2 * nq**2 * nr**2))
    check("(14) pointwise bounds", ok, f"max b / bound = {tight:.3g}")
    N = 200_000
    nr = ((rng.standard_normal((N, K * V)) / V) ** 2).sum(1)
    check("E||R||_F^4 = KV(KV+2)/V^4", abs((nr**2).mean() / (K * V * (K * V + 2) / V**4) - 1) < 0.01, "")


if __name__ == "__main__":
    conditional_mc()
    compact_identities()
    unconditional()
    wishart_reduction()
    positivity_and_invariance()
    summary()
