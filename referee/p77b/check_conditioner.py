"""P77b §1 checks: two-sided Gaussian conditioner (1)-(2), next-query law (4), sequential updates (5)-(6),
inverse perturbation lemma; plus the cross-entropy constants (7)-(10) used in §2-§3."""
import numpy as np

rng = np.random.default_rng(0)


def pinv(a):
    return np.linalg.pinv(a, rcond=1e-10)


def closed_form(X, Y, U, V):
    QX = np.eye(X.shape[0]) - X @ pinv(X)
    M = Y @ pinv(X) + pinv(U).T @ V.T @ QX
    QU = np.eye(U.shape[0]) - U @ pinv(U)
    return M, QU, QX


def vec_conditional(X, Y, U, V, c):
    """Exact Gaussian conditioning on vec(W) (column-major) by the Schur complement, observations as a linear map."""
    p, m = Y.shape[0], X.shape[0]
    cols = []
    for j in range(m):
        for i in range(p):
            E = np.zeros((p, m))
            E[i, j] = 1
            cols.append(np.concatenate([(E @ X).ravel("F"), (E.T @ U).ravel("F")]))
    L = np.array(cols).T
    obs = np.concatenate([Y.ravel("F"), V.ravel("F")])
    G = pinv(L @ L.T)
    mean = L.T @ G @ obs
    cov = c * (np.eye(p * m) - L.T @ G @ L)
    return mean.reshape((p, m), order="F"), cov


def check_static():
    worst = 0.0
    naive_err = 0.0
    for trial in range(200):
        p, m = rng.integers(2, 6), rng.integers(2, 6)
        r, s = rng.integers(1, 4), rng.integers(1, 4)
        X = rng.normal(size=(m, r))
        U = rng.normal(size=(p, s))
        if trial % 3 == 0:  # rank-deficient observations
            X[:, -1] = X[:, 0] * 2.0
            U[:, -1] = -U[:, 0]
        Ws = rng.normal(size=(p, m))
        Y, V = Ws @ X, Ws.T @ U
        c = 0.7
        M, QU, QX = closed_form(X, Y, U, V)
        mean, cov = vec_conditional(X, Y, U, V, c)
        worst = max(worst, abs(M - mean).max(), abs(c * np.kron(QX, QU) - cov).max(),
                    abs(M @ X - Y).max(), abs(M.T @ U - V).max(), abs(QU @ M @ QX).max())
        naive_err = max(naive_err, abs(Y @ pinv(X) - mean).max())
    print(f"(1)-(2) closed form vs exact vec conditioning, 200 cases incl. rank-deficient: max err {worst:.2e}"
          f"  [negative control: one-sided Y X^+ err {naive_err:.2f}]")


def check_sequential(n_mc=40000, p=5, m=6, steps=6, sw=1.3):
    """Adaptive program: queries depend on earlier answers; standardised final residual must be N(0,1)."""
    v = rng.normal(size=p)
    stats, naive, worst_alg = [], [], 0.0
    for _ in range(n_mc):
        W = rng.normal(size=(p, m)) * sw / np.sqrt(m)
        M, QU, QX = np.zeros((p, m)), np.eye(p), np.eye(m)
        Xs, Ys, Us, Vs = [], [], [], []
        h, u = np.ones(m), np.ones(p)
        for t in range(steps):
            if t % 2 == 0:
                g = W @ h
                a = QX @ h
                if a @ a > 1e-12:
                    M = M + np.outer(g - M @ h, a) / (a @ a)
                    QX = QX - np.outer(a, a) / (a @ a)
                Xs.append(h)
                Ys.append(g)
                u = np.tanh(g) + 0.3
            else:
                g = W.T @ u
                tt = QU @ u
                if tt @ tt > 1e-12:
                    M = M + np.outer(tt, g - M.T @ u) / (tt @ tt)
                    QU = QU - np.outer(tt, tt) / (tt @ tt)
                Us.append(u)
                Vs.append(g)
                h = np.sin(g) + 0.5 * h
        if len(stats) < 50:  # sequential (5)-(6) equal the batch closed form
            Mc, QUc, QXc = closed_form(np.array(Xs).T, np.array(Ys).T, np.array(Us).T, np.array(Vs).T)
            worst_alg = max(worst_alg, abs(Mc - M).max(), abs(QUc - QU).max(), abs(QXc - QX).max())
        hq = np.cos(h) + h ** 2 / 4
        tau = sw / np.sqrt(m) * np.linalg.norm(QX @ hq)
        res = W @ hq - M @ hq
        stats.append(v @ res / (tau * np.linalg.norm(QU @ v)))
        naive.append(v @ res / (tau * np.linalg.norm(v)))
    s, nv = np.array(stats), np.array(naive)
    print(f"(5)-(6) sequential == closed form after adaptive queries: max err {worst_alg:.2e}")
    print(f"(4) adaptive next query, standardised residual: mean {s.mean():+.4f}, var {s.var():.4f}, "
          f"kurt {((s - s.mean())**4).mean() / s.var()**2:.3f} (N(0,1): 0, 1, 3; se var {np.sqrt(2 / n_mc):.4f})"
          f"  [negative control without Pi_V^perp: var {nv.var():.4f}]")


def check_inverse():
    worst = 0.0
    for _ in range(20000):
        k = rng.integers(1, 6)
        A = rng.normal(size=(k, k))
        lam = rng.uniform(0.1, 2)
        G = A @ A.T + lam * np.eye(k)
        lam = np.linalg.eigvalsh(G).min()
        E = rng.normal(size=(k, k))
        E = (E + E.T)
        E *= rng.uniform(0, 1) * lam / 2 / np.linalg.norm(E, 2)
        Gn = G + E
        r1 = np.linalg.norm(np.linalg.inv(Gn), 2) / (2 / lam)
        d = np.linalg.norm(E, 2)
        r2 = np.linalg.norm(np.linalg.inv(Gn) - np.linalg.inv(G), 2) / (2 / lam ** 2 * d) if d > 0 else 0
        worst = max(worst, r1, r2)
    lam = 1.0
    eq = (np.linalg.norm(np.linalg.inv(0.5 * np.eye(2)), 2) * lam / 2,
          np.linalg.norm(np.linalg.inv(0.5 * np.eye(2)) - np.eye(2), 2) / (2 * 0.5))
    print(f"inverse perturbation: max LHS/RHS over 20000 random cases {worst:.4f} (<= 1); "
          f"G = I, G_n = I/2 attains both: {eq[0]:.3f}, {eq[1]:.3f}")


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def hess(p):
    return np.diag(p) - np.outer(p, p)


def check_ce():
    from scipy.optimize import minimize
    best = {"r": 0, "H": 0, "pL": 0, "HL": 0}
    for K in (2, 3, 5, 10):
        for _ in range(300):
            f, g = rng.normal(size=K) * rng.uniform(0.01, 6), rng.normal(size=K) * rng.uniform(0.01, 6)
            p, q = softmax(f), softmax(g)
            best["r"] = max(best["r"], max(np.linalg.norm(p - np.eye(K)[j]) for j in range(K)) / np.sqrt(2))
            best["H"] = max(best["H"], np.linalg.eigvalsh(hess(p)).max() / 0.5)
            best["pL"] = max(best["pL"], np.linalg.norm(p - q) / np.linalg.norm(f - g) / 0.5)

        def neg(z):
            f, g = z[:K], z[K:]
            d = np.linalg.norm(f - g)
            return -np.linalg.norm(hess(softmax(f)) - hess(softmax(g)), 2) / d if d > 1e-9 else 0.0
        for _ in range(30):
            z0 = rng.normal(size=2 * K) * 2
            best["HL"] = max(best["HL"], -minimize(neg, z0, method="Nelder-Mead",
                                                   options={"maxiter": 4000, "xatol": 1e-9}).fun / 1.5)
    print("CE constants, sup LHS/RHS found (must be <= 1): "
          f"(7) ||r||/sqrt2 {best['r']:.4f}; (8) ||H||/(1/2) {best['H']:.4f}; (9) Lip p/(1/2) {best['pL']:.4f}; "
          f"(10) Lip H/(3/2) {best['HL']:.4f} (so the sharp Lipschitz constant is about {1.5 * best['HL']:.3f})")


if __name__ == "__main__":
    check_static()
    check_sequential()
    check_inverse()
    check_ce()
