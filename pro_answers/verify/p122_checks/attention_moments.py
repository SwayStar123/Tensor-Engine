"""P122 §2: explicit moment bounds for attention's sample map (2.2)-(2.10), against brute force.
A(C)-derivative bounds by finite differences + adversarial search; Gaussian matrix moments; softmax derivative bounds;
L^p norms of O, DO, D^2O and h = OO^T/d by Monte Carlo over Z with finite differences in C; value integration (2.9)."""
import math
import numpy as np
from scipy import optimize
from common import (check, summary, gp, sym_unit, A_of, R_of, sqrtm_psd, a_consts, U_consts, G_consts, attn_out)

rng = np.random.default_rng(122)


def rand_C(M, c0, scale):
    W = rng.standard_normal((M, M)) * scale
    return c0 * np.eye(M) + W @ W.T


# ---- (2.2)/(2.3): ||A||, ||DA[U]||, ||D^2A[U,W]|| over C >= c0 I
def dA(C, U, eps, h=1e-5):
    return (A_of(C + h * U, eps) - A_of(C - h * U, eps)) / (2 * h)


def d2A(C, U, W, eps, h=1e-4):
    f = lambda a, b: A_of(C + a * U + b * W, eps)
    return (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)


def ratios(x, M, c0, eps):
    """x packs (L lower-tri of C - c0 I, U, W); returns (|DA|/a1, |D2A|/a2)."""
    k = M * M
    L = x[:k].reshape(M, M)
    C = c0 * np.eye(M) + L @ L.T
    U = x[k:2 * k].reshape(M, M)
    W = x[2 * k:].reshape(M, M)
    U, W = U + U.T, W + W.T
    U, W = U / np.linalg.norm(U), W / np.linalg.norm(W)
    _, a1, a2 = a_consts(M, c0, eps)
    return np.linalg.norm(dA(C, U, eps)) / a1, np.linalg.norm(d2A(C, U, W, eps)) / a2


worst = [0, 0, 0]
for M, c0, eps in ((2, 0.5, 0.1), (3, 0.2, 0.01), (4, 1.0, 1e-3), (3, 0.05, 0.5)):
    a0, a1, a2 = a_consts(M, c0, eps)
    for _ in range(300):
        C = rand_C(M, c0, rng.choice([0.01, 0.3, 3.0]))
        worst[0] = max(worst[0], np.linalg.norm(A_of(C, eps)) / a0)
    for trial in range(6):
        x0 = rng.standard_normal(3 * M * M) * rng.choice([0.05, 1.0])
        for j in (0, 1):
            r = optimize.minimize(lambda x: -ratios(x, M, c0, eps)[j], x0, method="Nelder-Mead",
                                  options=dict(maxiter=1500, xatol=1e-6, fatol=1e-9))
            worst[1 + j] = max(worst[1 + j], -r.fun)
check("(2.3) ||A(C)||_F <= a0 = sqrt(M) over C >= c0 I", worst[0] <= 1 + 1e-12, f"max ratio {worst[0]:.4f}")
check("(2.3) ||DA[U]||_F <= a1 (adversarial Nelder-Mead over C, U; 4 settings)", worst[1] <= 1 + 1e-6, f"sup ratio {worst[1]:.4f}")
check("(2.3) ||D^2A[U,W]||_F <= a2 (adversarial)", worst[2] <= 1 + 1e-6, f"sup ratio {worst[2]:.4f}")
# controls: the bounds without their normaliser (diagonal) terms are violated, so those terms are needed
def ratios_wrong(x, M, c0, eps):
    k = M * M
    L = x[:k].reshape(M, M)
    C = c0 * np.eye(M) + L @ L.T
    U = np.diag(x[k:k + M])
    U = U / np.linalg.norm(U)
    W = np.diag(x[k + M:k + 2 * M])
    W = W / np.linalg.norm(W)
    de = c0 + eps
    a1w = 1 / (2 * math.sqrt(c0 * de))
    a2w = 1 / (4 * de ** 0.5 * c0 ** 1.5)
    return np.linalg.norm(dA(C, U, eps)) / a1w, np.linalg.norm(d2A(C, U, W, eps)) / a2w


ww = [0, 0]
M, c0, eps = 2, 1.0, 1e-3
for trial in range(10):
    x0 = rng.standard_normal(M * M + 2 * M) * 0.01
    for j in (0, 1):
        r = optimize.minimize(lambda x: -ratios_wrong(x, M, c0, eps)[j], x0, method="Nelder-Mead", options=dict(maxiter=2000))
        ww[j] = max(ww[j], -r.fun)
print(f"note: a1 without its normaliser term is not violated here (sup ratio {ww[0]:.3f}): that term is slack")
check("(2.2) control: a2 with only its C^1/2 term is violated (diagonal U, W)", ww[1] > 1, f"sup ratio {ww[1]:.3f}")
# the answer's reason for A(C) over R(C)^1/2 (lambda_min(R) -> 0) is true but immaterial here: adversarially,
# ||D R^1/2[U]|| stays below a1 too (observation, not a claim of the answer)
def neg_rs(x, M, c0, eps):
    L = x[:M * M].reshape(M, M)
    C = c0 * np.eye(M) + L @ L.T
    U = x[M * M:].reshape(M, M)
    U = U + U.T
    U /= np.linalg.norm(U)
    h = 1e-6
    dd = (sqrtm_psd(R_of(C + h * U, eps)) - sqrtm_psd(R_of(C - h * U, eps))) / (2 * h)
    return -np.linalg.norm(dd) / a_consts(M, c0, eps)[1]


rs = max(-optimize.minimize(neg_rs, rng.standard_normal(8) * rng.choice([0.03, 0.3, 3]), args=(2, 1e-3, 1e-6),
                            method="Nelder-Mead", options=dict(maxiter=3000)).fun for _ in range(20))
lam = np.linalg.eigvalsh(R_of(np.eye(2) * 1e-3 + 1e4 * np.ones((2, 2)), 1e-6))[0]
print(f"note: lambda_min(R(C)) = {lam:.1e} at C = 1e-3 I + 1e4 11^T, yet sup ||D R^1/2[U]|| / a1 = {rs:.3f} (c0 = 1e-3)")

# ---- (2.4) Gaussian matrix moments
for d in (1, 2, 8):
    for p in (2, 4, 8):
        rk1 = np.zeros((3, 3))
        rk1[0, 0] = 2.0
        for lab, Bm in (("random", rng.standard_normal((3, 3))), ("rank one", rk1)):
            Z = rng.standard_normal((400_000, 3, d))
            emp = np.mean(np.linalg.norm(Bm @ Z, axis=(1, 2)) ** p) ** (1 / p)
            bd = np.linalg.norm(Bm) * gp(p, d)
            ok = emp <= bd * (1 + 4e-3) and (lab == "random" or abs(emp / bd - 1) < 1e-2)
            check(f"(2.4) d={d} p={p} {lab}: ||BZ||_Lp <= ||B||_F g_p(d){' (equality)' if lab != 'random' else ''}", ok,
                  f"{emp:.4f} vs {bd:.4f}")

# ---- (2.5) softmax derivative bounds
w1 = w2 = 0
for _ in range(20000):
    n = rng.integers(2, 9)
    p = rng.dirichlet(np.ones(n) * rng.choice([0.1, 1, 10]))
    J = np.diag(p) - np.outer(p, p)
    w1 = max(w1, np.linalg.eigvalsh(J)[-1])
    u, v = rng.standard_normal((2, n))
    D2 = p * ((u - p @ u) * (v - p @ v) - (p @ (u * v) - (p @ u) * (p @ v)))
    w2 = max(w2, np.linalg.norm(D2) / np.linalg.norm(u) / np.linalg.norm(v))
# adversarial on D^2
def negD2(x, n):
    p = np.exp(x[:n] - x[:n].max())
    p /= p.sum()
    u, v = x[n:2 * n], x[2 * n:]
    D2 = p * ((u - p @ u) * (v - p @ v) - (p @ (u * v) - (p @ u) * (p @ v)))
    return -np.linalg.norm(D2) / np.linalg.norm(u) / np.linalg.norm(v)
for n in (2, 3, 5):
    for _ in range(20):
        w2 = max(w2, -optimize.minimize(negD2, rng.standard_normal(3 * n) * 2, args=(n,), method="Nelder-Mead",
                                        options=dict(maxiter=4000)).fun)
check("(2.5) ||D softmax||_op <= 1/2", w1 <= 0.5 + 1e-12, f"sup {w1:.6f} (1/2 attained at p = (1/2, 1/2))")
check("(2.5) ||D^2 softmax[u,v]|| <= |u||v| (random + adversarial)", w2 <= 1 + 1e-9, f"sup {w2:.4f}")
x = np.linspace(0, 1, 7)
fd = np.max(np.abs(np.exp(x) / np.exp(x).sum()))
# ||P||_op <= sqrt(T) for causal row-stochastic P, attained by attending to the first key
T = 6
P = np.zeros((T, T))
P[:, 0] = 1
check("(2.5) ||P||_op <= sqrt(T) (attained when every query attends to key 0)", abs(np.linalg.norm(P, 2) - math.sqrt(T)) < 1e-12,
      f"{np.linalg.norm(P, 2):.4f} = sqrt(6)")


# ---- (2.6)-(2.8): L^p of O, DO, D^2O and h over Z, finite differences in C at common Z
def lp(x, p):
    return np.mean(x ** p) ** (1 / p)


worstU = {}
for (B, T, d, c0, eps, sc) in ((1, 3, 2, 0.3, 0.1, 0.5), (2, 2, 1, 0.2, 0.05, 1.0), (1, 4, 2, 1.0, 1e-3, 0.1)):
    M = B * T
    tau = 1 / d
    N = 100_000
    Zq, Zk, Zv = rng.standard_normal((3, N, M, d))
    for trial in range(4):
        C = rand_C(M, c0, sc)
        U, W = sym_unit(rng, M), sym_unit(rng, M)
        if trial == 0:                                           # a diagonal direction: hits the normaliser term
            U = np.diag(rng.standard_normal(M))
            U /= np.linalg.norm(U)
        h = 1e-4
        O = lambda Cx: attn_out(Cx, Zq, Zk, Zv, eps, B, T)[0]
        O0 = O(C)
        Op, Om = O(C + h * U), O(C - h * U)
        DO = (Op - Om) / (2 * h)
        D2O = (O(C + h * U + h * W) - O(C + h * U - h * W) - O(C - h * U + h * W) + O(C - h * U - h * W)) / (4 * h * h)
        hh = lambda X: np.einsum("nmc,nkc->nmk", X, X) / d
        H0 = hh(O0)
        DH = (hh(Op) - hh(Om)) / (2 * h)
        D2H = (hh(O(C + h * U + h * W)) - hh(O(C + h * U - h * W)) - hh(O(C - h * U + h * W)) + hh(O(C - h * U - h * W))) / (4 * h * h)
        nrm = lambda X: np.linalg.norm(X, axis=(1, 2))
        for p in (2, 4):
            Us, Gs = U_consts(p, M, T, d, c0, eps, tau), G_consts(p, M, T, d, c0, eps, tau)
            for lab, val, bd in (("O", nrm(O0), Us[0]), ("DO", nrm(DO), Us[1]), ("D2O", nrm(D2O), Us[2]),
                                 ("h", nrm(H0), Gs[0]), ("Dh", nrm(DH), Gs[1]), ("D2h", nrm(D2H), Gs[2])):
                key = f"{lab} p={p}"
                worstU[key] = max(worstU.get(key, 0), lp(val, p) / bd)
for key, r in worstU.items():
    check(f"(2.7)/(2.8) ||{key.split()[0]}||_L{key.split('=')[1]} <= its bound (3 settings x 4 C, U, W; MC 1e5)", r <= 1,
          f"max ratio {r:.2e}")
# the sample map is unbounded (no uniform M0): its sample sup grows with the number of draws
M, B, T, d, c0, eps = 3, 1, 3, 2, 0.3, 0.1
C = rand_C(M, c0, 0.5)
mx = [np.linalg.norm(attn_out(C, *rng.standard_normal((3, N, M, d)), eps, B, T)[0], axis=(1, 2)).max() for N in (10**3, 10**5)]
check("(2.7) context: sup_Z ||O|| is unbounded (sample max grows with draws), so P119's uniform M0 fails", mx[1] > 1.15 * mx[0],
      f"max ||O||: {mx[0]:.2f} (1e3 draws), {mx[1]:.2f} (1e5)")

# ---- (2.9)/(2.10): value integration
B, T, d, eps = 2, 3, 2, 0.05
M = B * T
C = rand_C(M, 0.2, 0.6)
Zq, Zk = rng.standard_normal((2, M, d))
NV = 400_000
Zv = rng.standard_normal((NV, M, d))
O, P = attn_out(C, np.broadcast_to(Zq, Zv.shape), np.broadcast_to(Zk, Zv.shape), Zv, eps, B, T)
emp = np.einsum("nmc,nkc->mk", O, O) / d / NV
pred = P[0] @ R_of(C, eps) @ P[0].T
err = np.abs(emp - pred).max()
se = (np.einsum("nmc,nkc->nmk", O, O) / d).std(0).max() / math.sqrt(NV)
check("(2.9) E_V[OO^T/d | Q,K] = P R(C) P^T (B=2, T=3, d=2)", err < 5 * se, f"max err {err:.2e} (se {se:.1e})")
bad = np.abs(emp - P[0] @ C @ P[0].T).max()
check("(2.9) control: P C P^T (unnormalised)", bad > 20 * se, f"err {bad:.2e}")
mxe = 0
for _ in range(2000):
    C = rand_C(M, 0.01, rng.choice([0.1, 3]))
    _, P = attn_out(C, *rng.standard_normal((3, 1, M, d)), eps, B, T)
    X = P[0] @ R_of(C, eps) @ P[0].T
    mxe = max(mxe, np.abs(X).max())
check("(2.10) |[P R P^T]_ij| <= 1, so ||PRP^T||_F <= M", mxe <= 1, f"max entry {mxe:.4f}")

# ---- output RMS constants
d, eps = 4, 0.3
r1 = r2 = 0
Rf = lambda o: o / np.sqrt(eps + o @ o / d)
for _ in range(4000):
    o = rng.standard_normal(d) * rng.choice([0.01, 0.5, 3])
    u, v = rng.standard_normal((2, d))
    h = 1e-5
    J = np.stack([(Rf(o + h * e) - Rf(o - h * e)) / (2 * h) for e in np.eye(d)], 1)
    r1 = max(r1, np.linalg.norm(J, 2) * math.sqrt(eps))
    h2 = 1e-4
    D2 = (Rf(o + h2 * u + h2 * v) - Rf(o + h2 * u - h2 * v) - Rf(o - h2 * u + h2 * v) + Rf(o - h2 * u - h2 * v)) / (4 * h2 * h2)
    r2 = max(r2, np.linalg.norm(D2) / np.linalg.norm(u) / np.linalg.norm(v) / (6 / math.sqrt(d) / eps))
check("§2.3 output RMS: ||D R_eps||_op <= eps^-1/2", r1 <= 1 + 1e-6, f"max ratio {r1:.4f}")
check("§2.3 output RMS: ||D^2 R_eps[u,v]|| <= 6/(sqrt(d) eps) |u||v|", r2 <= 1, f"max ratio {r2:.4f}")
summary()
