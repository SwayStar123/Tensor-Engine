"""T3 item 4: Prop M4 (Lion, relu, frozen readout) under fresh batches.

MM network: x(xi) = relu(U xi) (U n x d iid N(0,1), frozen), h = W x (W n x n iid N(0,1/n), trained by Lion),
f = <v, relu(h)>/n (v frozen N(0,1)), loss (f - 1)^2/2.  Read: m_j = mean_i (h_j(xi*) - h_0(xi*)).
Fixed batch (xi1 = xi2 = xi*): M4 identity m_j = j t c_n mean(sign v 1[h0>0]) exactly.
FB (xi1 = e1, xi2 = e2, xi* = e2): prediction m_2 = t^2 a2 p_{H2}(0) P(H1>0|H2=0) (c* - a*) + o(t^2) > 0,
a2 = E[1[X1>0]X2], c* - a* = E[1[X1<=0<X2] X*].  Antithetic v -> -v pairs cancel the odd CLT part.
Also: the exact limit by the row reduction (rows iid: (H1, H2, H*, V)), at the same t.
"""
import numpy as np


def lion_run(n, xis, xi_read, t, b1, b2, seed, flip=False):
    rng = np.random.default_rng(seed)
    d = len(xi_read)
    U = rng.standard_normal((n, d))
    W0 = rng.standard_normal((n, n)) / np.sqrt(n)
    v = rng.standard_normal(n)
    if flip:
        v = -v
    X = [np.maximum(U @ xi, 0) for xi in xis]
    xr = np.maximum(U @ xi_read, 0)
    W = W0.copy()
    M = np.zeros((n, n))
    chis = []
    for x in X:
        h = W @ x
        f = v @ np.maximum(h, 0) / n
        chi = f - 1.0
        chis.append(chi)
        G = chi * np.outer(v * (h > 0), x)
        W -= (t / n) * np.sign(b1 * M + (1 - b1) * G)
        M = b2 * M + (1 - b2) * G
    m = ((W - W0) @ xr).mean()
    h0r = W0 @ xr
    c_n = np.mean(np.abs(X[0]) * 0 + np.sign(X[0]) * xr)  # (1/n) sum_j sign(x_j) x*_j
    m4 = len(X) * t * c_n * np.mean(np.sign(v) * (W0 @ X[0] > 0))
    return m, m4, chis


def row_limit(t, N=20_000_000, seed=0):
    """Exact n -> infinity limit of m_2 / t via the row reduction, xi1=e1, xi2=e2, xi*=e2 (labels 1, chi<0)."""
    rng = np.random.default_rng(seed)
    # column constants (limits): kappa_A(xi) = E[1[exists l in A: X_l > 0] X(xi)], X_l = relu(Z_l)
    phi0 = 1 / np.sqrt(2 * np.pi)
    a2 = 0.5 * phi0                     # E[1[Z1>0] relu Z2]
    k1_star = 0.5 * phi0                # kappa_{1}(e2) = E[1[Z1>0] relu Z2]
    k2_star = phi0                      # kappa_{2}(e2) = E[relu Z2]
    k12_star = phi0                     # kappa_{1,2}(e2) = E[1[Z1>0 or Z2>0] relu Z2] = E relu Z2
    # row Gaussians: H = W0 x, Cov(H1,H2) = E[X1 X2] = phi0^2... (relu kernel, orthogonal unit inputs)
    var, cov = 0.5, 1 / (2 * np.pi)
    L = np.linalg.cholesky(np.array([[var, cov], [cov, var]]))
    Z = rng.standard_normal((N, 2)) @ L.T
    H1, H2 = Z[:, 0], Z[:, 1]
    sV = np.sign(rng.standard_normal(N))
    A1 = H1 > 0
    step1 = np.where(A1, k1_star, 0.0)
    A2 = H2 + t * sV * np.where(A1, a2, 0.0) > 0
    kap = np.where(A1 & A2, k12_star, np.where(A1, k1_star, np.where(A2, k2_star, 0.0)))
    m2 = t * np.mean(sV * (step1 + kap))
    pred = t ** 2 * a2 * (1 / np.sqrt(np.pi)) * 0.5 * (0.5 * phi0)   # c*-a* = E[1[Z1<=0,Z2>0] relu Z2] = phi0/2
    return m2, pred


if __name__ == "__main__":
    e1, e2 = np.eye(2)
    b1, b2 = 0.9, 0.99
    print("== fixed batch (xi = e2 twice), M4 identity residual")
    for s in range(2):
        m, m4, chis = lion_run(2000, [e2, e2], e2, 0.5, b1, b2, s)
        print(f"seed {s}: m_2 = {m:+.6e}, M4 rhs = {m4:+.6e}, diff = {m - m4:+.2e}, chis = {np.round(chis, 3)}")
    for t in [0.25, 0.5]:
        lim, pred = row_limit(t)
        print(f"== FB t={t}: row-reduction limit m_2 = {lim:+.5f}; small-t prediction t^2*{pred / t**2:.5f} = {pred:+.5f}")
        vals = []
        for s in range(12):
            mp, _, ch = lion_run(2500, [e1, e2], e2, t, b1, b2, 100 + s)
            mm, _, _ = lion_run(2500, [e1, e2], e2, t, b1, b2, 100 + s, flip=True)
            vals.append(0.5 * (mp + mm))
        vals = np.array(vals)
        print(f"   full n=2500, 12 antithetic pairs: mean m_2 = {vals.mean():+.5f} +- {vals.std(ddof=1) / np.sqrt(len(vals)):.5f}")
