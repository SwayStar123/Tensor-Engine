"""(2.5), (2.9), (2.10), (2.11)-(2.12), Th 5 (4.1)-(4.2), Th 6 (4.3)-(4.5), (4.6), (4.7)."""
import numpy as np
from scipy import integrate, special, stats
from common import check, summary, psi, L

rng = np.random.default_rng(2)

# (2.5) bounds on L_eps
worst_lo, worst_hi = np.inf, np.inf
for eps in [1e-3, 0.1, 1, 10]:
    for v in [1e-6, 1e-2, 1, 1e2, 1e4]:
        val = L(v, eps)
        lo, hi = 1 / (eps + 2 * np.sqrt(2 * v / np.pi)), min(1 / eps, np.sqrt(2 / (np.pi * v)))
        worst_lo, worst_hi = min(worst_lo, val / lo), min(worst_hi, hi / val)
check("(2.5) lower/upper bounds on L_eps", worst_lo >= 1 - 1e-9 and worst_hi >= 1 - 1e-9,
      f"min L/lower={worst_lo:.4f}, min upper/L={worst_hi:.4f}")
# L = K(e)/sqrt(v), K(e)=int 2e/(x+e)^2 phi
e, v = 0.7, 2.3
Kf = integrate.quad(lambda x: 2 * e / (x + e) ** 2 * stats.norm.pdf(x), 0, np.inf)[0]
check("L_eps(v)=K(eps/sqrt v)/sqrt v", abs(L(v, e * np.sqrt(v)) - Kf / np.sqrt(v)) < 1e-10, f"{L(v, e*np.sqrt(v)):.10f} vs {Kf/np.sqrt(v):.10f}")
# cusp (sec 9.2): L = 1/eps - 2 eps^-2 sqrt(2v/pi) + O(v)
eps = 1.0
r = [(L(v, eps) - (1 / eps - 2 / eps ** 2 * np.sqrt(2 * v / np.pi))) / v for v in [1e-4, 1e-5, 1e-6]]
check("L_eps cusp expansion (9.2 remark)", max(abs(x) for x in r) < 10, f"(L - two terms)/v = {r}")


# (2.9) SGD specialisation and (2.10) sign moments
def C_rand():
    A = rng.normal(size=(2, 2))
    return A @ A.T


worst = 0
for _ in range(20):
    C = C_rand()
    Eab = rng.normal(size=(2, 2))
    Saa = rng.normal()
    K = 7
    M0 = C[0, 1]
    M2 = C[0, 1] * C + np.outer(C[:, 0], C[:, 1]) + np.outer(C[:, 1], C[:, 0])
    Cp = np.linalg.pinv(C)
    full = ((1 - 1 / K) * Saa - np.trace(Cp @ Eab)) * M0 + np.trace(Cp @ Eab @ Cp @ M2)
    spec = (1 - 1 / K) * Saa * C[0, 1] + Eab[0, 1] + Eab[1, 0]
    worst = max(worst, abs(full - spec))
check("(2.9) SGD specialisation of (2.7)", worst < 1e-10, f"max diff {worst:.1e}")
# M2 for psi=id via MC
C = C_rand()
U = rng.multivariate_normal([0, 0], C, size=2_000_000)
emp = (U[:, :, None] * U[:, None, :] * (U[:, 0] * U[:, 1])[:, None, None]).mean(0)
M2 = C[0, 1] * C + np.outer(C[:, 0], C[:, 1]) + np.outer(C[:, 1], C[:, 0])
check("(2.9) Wick M2 by MC", np.abs(emp - M2).max() < 0.03 * np.abs(M2).max() + 0.02, f"max diff {np.abs(emp - M2).max():.3f} scale {np.abs(M2).max():.2f}")
for rho in [-0.95, -0.3, 0.0, 0.5, 0.99]:
    c11, c22 = 1.7, 0.4
    C = np.array([[c11, rho * np.sqrt(c11 * c22)], [rho * np.sqrt(c11 * c22), c22]])
    s, th = np.sqrt(1 - rho ** 2), np.arcsin(rho)
    pred = [2 / np.pi * th, c11 * 2 / np.pi * (th + rho * s), c22 * 2 / np.pi * (th + rho * s), np.sqrt(c11 * c22) * 2 / np.pi * (s + rho * th)]
    U = rng.multivariate_normal([0, 0], C, size=2_000_000)
    sg = np.sign(U[:, 0]) * np.sign(U[:, 1])
    vals = [sg, sg * U[:, 0] ** 2, sg * U[:, 1] ** 2, sg * U[:, 0] * U[:, 1]]
    z = [(x.mean() - p) / (x.std() / np.sqrt(x.size)) for x, p in zip(vals, pred)]
    check(f"(2.10) sign moments rho={rho}", max(map(abs, z)) < 4, "z=" + ", ".join(f"{x:.2f}" for x in z))

# (2.11)-(2.12) tails: exact tail mass of M0 / M2 entries outside [-L,L]^2 in Z coordinates
for Lc in [2.0, 3.0, 4.0]:
    Z = rng.normal(size=(4_000_000, 2))
    C = C_rand()
    lam, Q = np.linalg.eigh(C)
    U = Z @ (Q * np.sqrt(lam)).T
    out = (np.abs(Z) > Lc).any(1)
    t0 = 1 - (1 - 2 * stats.norm.sf(Lc)) ** 2      # exact P(outside) bounds the |psi psi|<=1 tail
    t2 = max(np.abs(U[:, i] * U[:, j] * out).mean() for i in range(2) for j in range(2))
    b0 = 4 * stats.norm.sf(Lc)
    b2 = lam.max() * (4 * Lc * stats.norm.pdf(Lc) + 8 * stats.norm.sf(Lc))
    check(f"(2.11)/(2.12) tail bounds L={Lc}", t0 <= b0 and t2 <= b2, f"M0 tail {t0:.2e} <= {b0:.2e}; M2 tail {t2:.2e} <= {b2:.2e}")


# Th 5 Laplace representation
def w_eps(t, eps):
    if eps == 0:
        return np.sqrt(2) / (np.pi * np.sqrt(t))
    f = integrate.quad(lambda u: np.exp(-u) * u * u / (u * u + 2 * eps * eps * t), 0, np.inf, epsabs=1e-13)[0]
    return np.sqrt(2) / (np.pi * np.sqrt(t)) * f


def laplace(v, eps):
    # t = z^2 removes the endpoint singularity
    return integrate.quad(lambda z: 2 * z * w_eps(z * z, eps) * np.exp(-z * z * v), 0, np.inf, epsabs=1e-12, limit=400)[0]


for eps in [0.0, 0.3, 2.0]:
    for v in [0.05, 1.0, 9.0]:
        a, b = laplace(v, eps), L(v, eps)
        check(f"Th5 (4.1) Laplace eps={eps} v={v}", abs(a - b) < 1e-7 * max(1, b), f"{a:.10f} vs {b:.10f}")
for eps in [0.3, 2.0]:
    tot = integrate.quad(lambda z: 2 * z * w_eps(z * z, eps), 0, np.inf, limit=400)[0]
    check(f"Th5 int w = 1/eps (eps={eps})", abs(tot - 1 / eps) < 1e-6, f"{tot:.8f} vs {1/eps:.8f}")
    ratios = [w_eps(t, eps) / (np.sqrt(2) / np.pi * min(t ** -0.5, eps ** -2 * t ** -1.5)) for t in np.logspace(-4, 4, 30)]
    check(f"Th5 (4.2) bound eps={eps}", max(ratios) <= 1 + 1e-9, f"max w/bound={max(ratios):.4f}")


# Th 6 determinant integral
def th6(Q, A, Bm, eps, delta=0.0, T=np.inf):
    Qh = np.real(np.linalg.cholesky(Q + 1e-15 * np.eye(len(Q)))) if np.all(np.linalg.eigvalsh(Q) > 0) else None
    lamQ, VQ = np.linalg.eigh(Q)
    Qs = VQ @ np.diag(np.sqrt(np.clip(lamQ, 0, None))) @ VQ.T
    M = Qs @ A @ Qs
    N = Qs @ (Bm + Bm.T) / 2 @ Qs
    lam, V = np.linalg.eigh(M)
    Nd = np.diag(V.T @ N @ V)
    f = lambda t: w_eps(t, eps) * np.prod(1 + 2 * t * lam) ** -0.5 * np.sum(Nd / (1 + 2 * t * lam))
    zlo, zhi = np.sqrt(delta), np.sqrt(T) if np.isfinite(T) else np.inf
    return integrate.quad(lambda z: 2 * z * f(z * z), zlo, zhi, limit=400, epsabs=1e-12)[0], np.abs(np.linalg.eigvalsh(N)).sum()


for trial, r in enumerate([3, 6]):
    X0 = rng.normal(size=(r, r))
    Q = X0 @ X0.T / r
    A0 = rng.normal(size=(r, 2))
    A = A0 @ A0.T              # rank-2 PSD (singular when r>2)
    Bm = rng.normal(size=(r, r))
    for eps in [0.0, 0.5]:
        exact, Nstar = th6(Q, A, Bm, eps)
        X = rng.multivariate_normal(np.zeros(r), Q, size=400_000)
        Cx = np.einsum("di,ij,dj->d", X, Bm, X)
        Vx = np.einsum("di,ij,dj->d", X, A, X)
        if eps == 0:
            val = Cx * np.sqrt(2 / np.pi / Vx)
        else:
            Zp = np.abs(rng.normal(size=(Vx.size, 8)))     # extra Gaussian: unbiased for L_eps(V)
            val = Cx * (eps / (eps + np.sqrt(Vx)[:, None] * Zp) ** 2).mean(1)
        z = (val.mean() - exact) / (val.std() / np.sqrt(val.size))
        check(f"Th6 (4.3) r={r} rank(A)=2 eps={eps}", abs(z) < 4, f"integral {exact:.6f} MC {val.mean():.6f} z={z:.2f}")
        if eps > 0:
            for delta, T in [(1e-3, 1e2), (1e-2, 10.0)]:
                trunc, _ = th6(Q, A, Bm, eps, delta, T)
                bound = 2 * np.sqrt(2) / np.pi * Nstar * (np.sqrt(delta) + 1 / (eps ** 2 * np.sqrt(T)))
                check(f"(4.4) truncation delta={delta} T={T}", abs(trunc - exact) <= bound, f"err {abs(trunc-exact):.2e} <= {bound:.2e} (ratio {abs(trunc-exact)/bound:.3f})")
# (4.5) u-truncation: compare w with u cut at U
eps, Uc = 0.5, 6.0
X0 = rng.normal(size=(4, 4))
Q = X0 @ X0.T / 4
A = np.eye(4)
Bm = np.diag([1.0, -2.0, 0.5, 1.0])
exact, Nstar = th6(Q, A, Bm, eps)
lam = np.linalg.eigvalsh(Q)       # A=I => M=Q; N=Q^1/2 B Q^1/2
def w_cut(t):
    f = integrate.quad(lambda u: np.exp(-u) * u * u / (u * u + 2 * eps * eps * t), 0, Uc, epsabs=1e-13)[0]
    return np.sqrt(2) / (np.pi * np.sqrt(t)) * f
lamQ, VQ = np.linalg.eigh(Q)
Qs = VQ @ np.diag(np.sqrt(lamQ)) @ VQ.T
M = Qs @ A @ Qs
N = Qs @ Bm @ Qs
lm, Vm = np.linalg.eigh(M)
Nd = np.diag(Vm.T @ N @ Vm)
cut = integrate.quad(lambda z: 2 * z * w_cut(z * z) * np.prod(1 + 2 * z * z * lm) ** -0.5 * np.sum(Nd / (1 + 2 * z * z * lm)), 0, np.inf, limit=400)[0]
b45 = Nstar / eps * (Uc + 1) * np.exp(-Uc)
check("(4.5) u-truncation bound", abs(cut - exact) <= b45, f"err {abs(cut-exact):.2e} <= {b45:.2e}")
# (4.6) sign integrability with C^2 <= V W: take C = x^T B x, V = x^T A x, W chosen = C^2/V bound check pointwise for B = A^{1/2} F A^{1/2}
X = rng.normal(size=(200000, 3))
A = np.diag([1.0, 0, 0])   # rank one
Bm = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]])  # C = x1 x2 => C^2 = V * x2^2, W = x2^2
lhs = np.abs(X[:, 0] * X[:, 1]) * np.sqrt(2 / np.pi) / np.abs(X[:, 0])
check("(4.6) sign integrability bound (rank-one A)", lhs.mean() <= np.sqrt(2 / np.pi) * 1.0 + 1e-9, f"E|C L0(V)| = {lhs.mean():.4f} <= {np.sqrt(2/np.pi):.4f}")
# (4.7) product extension, eps=delta=0 (sign), small r, MC
r = 3
X0 = rng.normal(size=(r, r)); Q = X0 @ X0.T / r
A1 = np.diag([1.0, 0.5, 0.2]); C1 = np.diag([0.1, 1.0, 0.7])
B1 = rng.normal(size=(r, r)); B1 = B1 + B1.T; D1 = rng.normal(size=(r, r)); D1 = D1 + D1.T
lamQ, VQ = np.linalg.eigh(Q); Qs = VQ @ np.diag(np.sqrt(lamQ)) @ VQ.T
MA, MC_, NB, ND = Qs @ A1 @ Qs, Qs @ C1 @ Qs, Qs @ B1 @ Qs, Qs @ D1 @ Qs
def integrand(t, s):
    P = np.linalg.inv(np.eye(r) + 2 * t * MA + 2 * s * MC_)
    return w_eps(t, 0) * w_eps(s, 0) * np.sqrt(np.linalg.det(P)) * (np.trace(NB @ P) * np.trace(ND @ P) + 2 * np.trace(NB @ P @ ND @ P))
val47 = integrate.dblquad(lambda zs, zt: 4 * zt * zs * integrand(zt * zt, zs * zs), 0, 60, 0, 60, epsabs=1e-6)[0]
X = rng.multivariate_normal(np.zeros(r), Q, size=2_000_000)
q = lambda M_: np.einsum("di,ij,dj->d", X, M_, X)
val = q(B1) * q(D1) * np.sqrt(2 / np.pi / q(A1)) * np.sqrt(2 / np.pi / q(C1))
z = (val.mean() - val47) / (val.std() / np.sqrt(val.size))
check("(4.7) product extension (sign, truncated at t,s<=3600)", abs(z) < 4, f"integral {val47:.5f} MC {val.mean():.5f} z={z:.2f}")
summary()
