"""Answer section 2 and (14): (17)/(18) polynomial divergence (one quintic step, exact by finite differences), (19) vs the
P121 referee's Daleckii-Krein NS5 divergence, (14) radial variance, (26) E||G||^-2 | X, (20)-(22) the V_Delta bound and its
tightness at engine-like laws (replica estimators (28), so no noise bias), (24) the polynomial-approximation route: the
sup errors eps0, eps1 of Chebyshev interpolants of h(x) = p(sqrt x)/sqrt x on [0, 1] by degree."""
import math
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy import integrate
import ns

rng = np.random.default_rng(1243)
FAILS = 0


def check(name, ok, msg):
    global FAILS
    FAILS += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)


print("== (17)/(18) one quintic step: h(x) = a + b x + c x^2, F = G h(G^T G / t) / sqrt t")
a, b, c = ns.A, ns.B, ns.C
coef = [a, b, c]


def F1(g):
    t = np.sum(g * g)
    B = g.T @ g / t
    return g @ (a * np.eye(g.shape[1]) + b * B + c * B @ B) / math.sqrt(t)


def D18(g):
    m, n = g.shape
    t = np.sum(g * g)
    T = g.T @ g / t
    out = np.zeros((n, n))
    for k, ak in enumerate(coef):
        term = (m + k) * np.linalg.matrix_power(T, k) - (2 * k + 1) * np.linalg.matrix_power(T, k + 1)
        for j in range(1, k + 1):
            term += np.trace(np.linalg.matrix_power(T, j)) * np.linalg.matrix_power(T, k - j)
        out += ak * term
    return out / math.sqrt(t)


for m, n in [(5, 3), (3, 5), (4, 4)]:
    g = rng.standard_normal((m, n))
    fd = ns.divergence_fd(g, fn=F1)
    err = np.abs(fd - D18(g)).max() / np.abs(fd).max()
    check(f"(18) {m}x{n}", err < 1e-7, f"rel err {err:.1e}")

print("== (19) eigenvalue form vs Daleckii-Krein (ns.divergence) for NS5, m >= n full rank")


def d19(g):
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=False)
    x = s ** 2 / np.sum(s ** 2)
    r = np.sqrt(x)
    h = ns.p(r) / r
    dp = ns.dp(r)
    sp = r * ns.p(r)
    d = (m - n) * h + (1 - x) * dp
    for i in range(n):
        for j in range(n):
            if j != i:
                d[i] += (sp[i] - sp[j]) / (x[i] - x[j])
    return vt.T @ np.diag(d) @ vt / np.linalg.norm(g)


for m, n in [(6, 4), (12, 8), (8, 8)]:
    g = rng.standard_normal((m, n))
    ref = ns.divergence(g)
    err = np.abs(ref - d19(g)).max() / np.abs(ref).max()
    check(f"(19) {m}x{n}", err < 1e-8, f"rel err {err:.1e}")

print("== (14) and (26), fixed anisotropic R, A")
m, n = 7, 5
r = np.exp(rng.uniform(-1, 1, m))
aa = np.exp(rng.uniform(-1, 1, n))
N = 1_000_000
g2 = ((rng.standard_normal((N, m, n)) ** 2) * r[None, :, None] * aa[None, None, :]).sum((1, 2))
rel = g2.var() / g2.mean() ** 2
pred = 2 * (r ** 2).sum() * (aa ** 2).sum() / (r.sum() * aa.sum()) ** 2
check("(14)", abs(rel / pred - 1) < 0.01, f"MC {rel:.5f} vs {pred:.5f}")
lam = np.outer(r, aa).ravel()
q26 = integrate.quad(lambda u: np.exp(-0.5 * np.log1p(2 * u * lam).sum()), 0, np.inf)[0]
mc = (1 / g2).mean()
se = (1 / g2).std() / math.sqrt(N)
check("(26)", abs(mc - q26) < 4 * se, f"MC {mc:.6f} +- {se:.6f} vs {q26:.6f}")

print("== (20)-(22): V_Delta|X vs tr(Q^2 C_D) (replicas: V = E||H1-H2||^2/2, tr(Q^2 C_D) = E tr(Q^2 (D1-D2)^2)/2)")


def block(B, T, rho_in, rho_across):
    e = (1 - rho_in) * np.eye(T) + rho_in * np.ones((T, T))
    f = rho_across * np.ones((T, T))
    return np.kron(np.eye(B), e - f) + np.kron(np.ones((B, B)), f)


def divergences(G):
    m, n = G.shape[1:]
    u, s, vt = np.linalg.svd(G, full_matrices=False)
    cf = ns.divergence_coeffs(s, m, n)
    return np.einsum("bki,bk,bkj->bij", vt, cf, vt)


laws = [("flat 8^3", 8, 8, np.eye(8), np.eye(8)), ("flat 16^3", 16, 16, np.eye(16), np.eye(16)),
        ("16x8x32 flat", 16, 8, np.eye(32), np.eye(32)),
        ("block 16x16, K=32", 16, 16, block(4, 8, 0.6, 0.3), block(4, 8, 0.4, 0.2)),
        ("block 32x32, K=64 rho .95", 32, 32, block(8, 8, 0.95, 0.5), block(8, 8, 0.9, 0.5))]
for name, m, n, Gam, S in laws:
    K = Gam.shape[0]
    sh = np.linalg.cholesky(S)
    Mh = np.linalg.cholesky(Gam)            # M = Gamma
    V, Bd, comm, widths, lo = [], [], [], [], []
    for _ in range(30):
        x = rng.standard_normal((n, K)) @ sh.T
        A = x @ Gam @ x.T
        Q = x @ Gam @ x.T                   # Q = X M X^T with M = Gamma
        Ah = np.linalg.cholesky(A)
        NG = 400
        G = rng.standard_normal((NG, m, n)) @ Ah.T[None]
        D = divergences(G)
        D1, D2 = D[: NG // 2], D[NG // 2:]
        E = D1 - D2
        xm = x @ Mh
        H = np.einsum("ai,bij,jc->bac", xm.T, E, xm)
        V.append(0.5 * np.einsum("bij,bji->b", H, H).mean())
        Bd.append(0.5 * np.einsum("ij,bjk,bki->b", Q @ Q, E, E).mean())
        ev = np.linalg.eigvalsh(Q)
        lo.append(ev.min() ** 2 * 0.5 * np.einsum("bij,bji->b", E, E).mean())
        widths.append((ev.max() / ev.min()) ** 2)
    V, Bd, lo = np.mean(V), np.mean(Bd), np.mean(lo)
    check(f"(20)/(22) {name}", lo <= V * 1.02 and V <= Bd * 1.02,
          f"V_Delta {V:.4g}; (20) bound {Bd:.4g} (x{Bd / V:.2f}); (22) lower {lo:.3g}; (22) width "
          f"lambda_max^2/lambda_min^2 median {np.median(widths):.3g}")

print("== (24) Chebyshev interpolants of h on [0, 1]: eps0, eps1 by degree; relative error proxy (m eps0 + 2 eps1) / (m h(1/n))")
xs = np.concatenate([np.geomspace(1e-12, 1e-2, 200000), np.linspace(1e-2, 1, 200000)])


def h(x):
    r = np.sqrt(x)
    return np.where(x > 0, ns.p(r) / np.where(r > 0, r, 1), ns.dp(np.zeros(1))[0])


def dh(x):
    r = np.sqrt(x)
    return (ns.dp(r) * r - ns.p(r)) / (2 * r ** 3)


hx, dhx = h(xs), dh(xs)
print(f"  sup |h| = {np.abs(hx).max():.4g}, sup |h'| = {np.abs(dhx).max():.4g} (h'(0+) = {dhx[0]:.4g})")
for deg in [50, 200, 300, 400, 500, 600, 800, 1562]:
    coefs = cheb.chebinterpolate(lambda y: h((y + 1) / 2), deg)
    e0 = np.abs(cheb.chebval(2 * xs - 1, coefs) - hx).max()
    e1 = np.abs(2 * cheb.chebval(2 * xs - 1, cheb.chebder(coefs)) - dhx).max()
    for mm, nn in [(1024, 1024), (4096, 4096)]:
        rel = (mm * e0 + 2 * e1) / (mm * float(h(np.array([1.0 / nn]))[0]))
        print(f"  degree {deg}: eps0 {e0:.3g}, eps1 {e1:.3g}; (24) relative to m h(1/n) at {mm}^2: {rel:.3g}")
print(f"FAILS: {FAILS}")
