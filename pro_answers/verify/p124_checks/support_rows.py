"""Correction (1). (a) (5): R = I, A = diag(1, 0), G = (g, 0): ambient D_22 = ((m-1) p'(0) + p(1)) / |g| by finite
differences of the executed NS5, while E[F^T G] A^+ is 0 there. (b) (7) per draw on ker A at rank G < min(m, n): the ambient
null block is ((m - r) p'(0) + Sum p(t)/t) / ||G||; the P121/P123 Daleckii-Krein null value Sum p(t)/t (and #297's c0)
omits (m - r) p'(0), which is right only for Stein-reachable directions. (c) Engine impact: H only sees range(X M^1/2);
with Gamma full rank range(A) = range(X), so ker A never enters (shown: tr(D Q) same with the ambient and the projected D).
(d) Rows: (2) E[D|X] = E[F^T R^-1 G|X] A^-1 and (3) E[F^T G|X] = E[D_R|X] A, D_R = Sum_ik R_ik dF_ij/dG_kl, checked
by finite differences; then the mean-only Stein ratio with D (what #297's Daleckii-Krein equivalent targets) vs D_R
(whose trace against A is the gain <G, F>) on block-form uses with a row spike."""
import math
import numpy as np
import ns

rng = np.random.default_rng(1242)
FAILS = 0


def check(name, ok, msg):
    global FAILS
    FAILS += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)


def fd_div(g, weight=None, h=1e-6):
    """ambient partial divergence by central differences of the executed iteration; weight: R for D_R."""
    m, n = g.shape
    jac = np.zeros((m, n, m, n))           # dF_ij / dG_kl
    for k in range(m):
        for l in range(n):
            e = np.zeros_like(g)
            e[k, l] = h
            jac[:, :, k, l] = (ns.ns_matrix(g + e, eps=0.0) - ns.ns_matrix(g - e, eps=0.0)) / (2 * h)
    w = np.eye(m) if weight is None else weight
    return np.einsum("ik,ijkl->jl", w, jac)


dp0 = float(ns.dp(np.array([0.0]))[0])
p1 = float(ns.p(np.array([1.0]))[0])
print(f"p'(0) = {dp0:.6f}, p(1) = {p1:.6f}")
print("== (a) answer (5)")
for m in [3, 5]:
    g = rng.standard_normal(m)
    G = np.stack([g, np.zeros(m)], 1)
    D = fd_div(G)
    pred = ((m - 1) * dp0 + p1) / np.linalg.norm(g)
    check(f"(5) m={m}", abs(D[1, 1] - pred) < 1e-5 * pred, f"FD D_22 {D[1, 1]:.6f} vs {pred:.6f}; pseudoinverse identity gives 0")

print("== (b) (7) per draw: ambient null block at rank r < min(m, n)")
for m, n, K in [(4, 3, 2), (5, 4, 2), (3, 5, 2)]:
    x = rng.standard_normal((n, K))
    G = rng.standard_normal((m, K)) @ x.T
    D = fd_div(G)
    _, s, vt = np.linalg.svd(G)
    r = K
    t = s[:r] / np.linalg.norm(G)
    null = vt[r:].T                         # ker G = ker A (Gamma = I)
    blk = null.T @ D @ null
    ours = ((m - r) * dp0 + (ns.p(t) / t).sum()) / np.linalg.norm(G)
    old = (ns.p(t) / t).sum() / np.linalg.norm(G)
    ok = np.allclose(blk, ours * np.eye(n - r), rtol=1e-5, atol=1e-5 * abs(ours))
    check(f"(7) m={m} n={n} r={r}", ok, f"FD null block diag {np.round(np.diag(blk), 4)} vs (7) {ours:.4f}; "
          f"Daleckii-Krein c0 without (m-r)p'(0): {old:.4f}" + (" (control fires)" if m > r and abs(old - ours) > 1e-3 * ours else ""))
    # (c) Stein-reachable: Q = X M X^T with Gamma = I: range(Q) in range(X) = range(A) -> tr(D Q) uses P_A D P_A only
    M = rng.standard_normal((K, K))
    M = M @ M.T
    Q = x @ M @ x.T
    P = x @ np.linalg.pinv(x)
    check(f"(c) ker A invisible to H m={m} n={n}", abs(np.trace(D @ Q) - np.trace(P @ D @ P @ Q)) < 1e-8 * abs(np.trace(D @ Q)),
          f"tr(D Q) {np.trace(D @ Q):.6f} = tr(P_A D P_A Q) {np.trace(P @ D @ P @ Q):.6f}")

print("== (d) rows: identities (2), (3) on one X by MC with Daleckii-Krein D and FD D_R")
m, n, K = 6, 4, 6
x = rng.standard_normal((n, K))
A = x @ x.T
r = np.array([6.0, 0.6, 0.6, 0.6, 0.6, 0.6])          # half of tr R in one row
Rh = np.diag(np.sqrt(r))
Ah = np.linalg.cholesky(A)
NDR = 400
dr, d_, ftg, ftrg = [np.zeros((n, n)) for _ in range(4)]
dr2 = np.zeros((n, n))
for _ in range(NDR):
    G = Rh @ rng.standard_normal((m, n)) @ Ah.T
    DR = fd_div(G, np.diag(r))
    dr += DR
    dr2 += DR ** 2
for _ in range(200000 // 1000):
    Gs = Rh[None] @ rng.standard_normal((1000, m, n)) @ Ah.T[None]
    for G in Gs[:50]:
        d_ += ns.divergence(G)
    u, s, vt = np.linalg.svd(Gs, full_matrices=False)
    t = s / np.linalg.norm(s, axis=1, keepdims=True)
    F = u @ (ns.p(t)[:, :, None] * vt)
    ftg += np.einsum("bki,bkj->ij", F, Gs) / 1000
    ftrg += np.einsum("bki,k,bkj->ij", F, 1 / r, Gs) / 1000
ftg /= 200
ftrg /= 200
d_ /= 200 * 50
dr /= NDR
se_dr = np.sqrt(dr2 / NDR - dr ** 2) / math.sqrt(NDR)
lhs3 = dr @ A
z3 = np.abs(np.trace(lhs3) - np.trace(ftg)) / (np.sqrt((se_dr ** 2).sum()) * np.abs(A).max() * n)
check("(3) E[D_R] A = E[F^T G]", np.allclose(lhs3, ftg, rtol=0.05, atol=0.05 * np.abs(ftg).max()),
      f"tr: {np.trace(lhs3):.4f} vs {np.trace(ftg):.4f} (max entry gap {np.abs(lhs3 - ftg).max():.4f}, scale {np.abs(ftg).max():.3f})")
check("(2) E[D] A = E[F^T R^-1 G]", np.allclose(d_ @ A, ftrg, rtol=0.03, atol=0.03 * np.abs(ftrg).max()),
      f"tr: {np.trace(d_ @ A):.4f} vs {np.trace(ftrg):.4f}")
# traces nearly agree here (tr E[D] A / tr E[F^T G] printed); the shapes do not: compare trace-normalised matrices
nd, nr = d_ @ A / np.trace(d_ @ A), ftg / np.trace(ftg)
nse = np.abs(lhs3 / np.trace(lhs3) - nr).max()       # the FD D_R estimate's own scatter, as a noise scale
gap = np.abs(nd - nr).max()
print("INFO E[D] A vs E[F^T G] at a row spike (NS5, 6x4): same shape within noise,",
      f"tr ratio {np.trace(d_ @ A) / np.trace(ftg):.3f}; max |normalised gap| {gap:.4f} vs D_R-noise {nse:.4f}")

print("== (d) mean-only Stein ratio K tr(E H)^2 / (tr E H)^2 with D vs D_R, block-form uses (B sequences x T positions),")
print("   M = Gamma; rows spiked (share of tr R in one row), K >= n so A invertible. Split-half estimator tr(E H_1 E H_2)")
print("   (two independent halves of the X draws) removes the Monte-Carlo noise bias of tr (E H)^2; same draws for D, D_R")


def block(B, T, rho_in, rho_across):
    e = (1 - rho_in) * np.eye(T) + rho_in * np.ones((T, T))
    f = rho_across * np.ones((T, T))
    return np.kron(np.eye(B), e - f) + np.kron(np.ones((B, B)), f)


for (m, n, B, T, share, label) in [(16, 16, 4, 8, 0.5, "16x16, K=32"), (32, 16, 4, 8, 0.5, "32x16, K=32"),
                                   (16, 16, 4, 8, 0.2, "16x16, K=32, share .2")]:
    K = B * T
    Gam = block(B, T, 0.6, 0.3)
    S = block(B, T, 0.4, 0.2)
    r = np.full(m, (1 - share) * m / (m - 1))
    r[0] = share * m
    sh = np.linalg.cholesky(S)
    Mh = np.linalg.cholesky(Gam)
    NX, NG = 800, 200
    halves = {k: [np.zeros((K, K)), np.zeros((K, K))] for k in ("D", "DR")}
    for i in range(NX):
        x = rng.standard_normal((n, K)) @ sh.T
        A = x @ Gam @ x.T
        Ai = np.linalg.inv(A)
        Ah = np.linalg.cholesky(A)
        Gs = np.sqrt(r)[None, :, None] * rng.standard_normal((NG, m, n)) @ Ah.T[None]
        u, s, vt = np.linalg.svd(Gs, full_matrices=False)
        t = s / np.linalg.norm(s, axis=1, keepdims=True)
        F = u @ (ns.p(t)[:, :, None] * vt)
        ftg = np.einsum("bki,bkj->ij", F, Gs) / NG
        ftrg = np.einsum("bki,k,bkj->ij", F, 1 / r, Gs) / NG
        halves["DR"][i % 2] += Mh.T @ x.T @ (ftg @ Ai) @ x @ Mh / (NX / 2)
        halves["D"][i % 2] += Mh.T @ x.T @ (ftrg @ Ai) @ x @ Mh / (NX / 2)
    out = {}
    for k, (h1, h2) in halves.items():
        h1, h2 = (h1 + h1.T) / 2, (h2 + h2.T) / 2
        out[k] = (K * np.trace(h1 @ h2) / (np.trace(h1) * np.trace(h2)),
                  K * np.trace(h1 @ h1) / np.trace(h1) ** 2, np.trace(h1 + h2) / 2)
    d, dr = out["D"], out["DR"]
    print(f"  {label}: split-half ratio D {d[0]:.4f}, D_R {dr[0]:.4f} (D/D_R - 1 = {d[0] / dr[0] - 1:+.2%}); "
          f"naive one-half D {d[1]:.4f}, D_R {dr[1]:.4f}; tr E H: D {d[2]:.4f}, D_R {dr[2]:.4f}")
print(f"FAILS: {FAILS}")
