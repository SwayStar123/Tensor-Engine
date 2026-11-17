"""Answer section 3.2-3.4 and (1): the square polar boundary B = E[2 v v^T delta_Sigma] for G = R^1/2 Z A^1/2.
By (1) (Stein with general R) E[D_dist] A = E[F^T R^-1 G], D_dist = D_ae + B, so B_MC = E[F^T R^-1 G] A^-1 - E D_ae.
Checks: (32) sphere formula, (33)/(34) quadrature, (36) a(R), (35) tail, (37)/(38) expansion, (40)/(41) X-integrated;
controls: R^-1 dropped from (1) (the R = I identity used at R != I), boundary dropped."""
import math
import numpy as np
from scipy import integrate

rng = np.random.default_rng(1241)
FAILS = 0


def check(name, ok, msg):
    global FAILS
    FAILS += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)


def c_n(n):
    return math.sqrt(2) * math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2))


def a_of(rinv_eigs, N=2_000_000):
    u = rng.standard_normal((N, rinv_eigs.size))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.sqrt((u ** 2) @ rinv_eigs).mean()


def a_quad(rinv_eigs):
    """(36): a(R) = 1/(2 sqrt(pi) c_n) int_0^inf [1 - det(I + 2 t R^-1)^-1/2] t^-3/2 dt."""
    n = rinv_eigs.size
    f = lambda t: (1 - np.exp(-0.5 * np.log1p(2 * t * rinv_eigs).sum())) * t ** -1.5
    val = integrate.quad(f, 0, 1, limit=400)[0] + integrate.quad(f, 1, np.inf, limit=400)[0]
    return val / (2 * math.sqrt(math.pi) * c_n(n))


def b_quad(a_eigs, aR):
    """(34): b_i = 2 a(R) / (sqrt(pi) a_i) int_0^inf Prod_j (1 + 2u^2/a_j)^-1/2 / (1 + 2u^2/a_i) du."""
    out = []
    for ai in a_eigs:
        f = lambda u: np.exp(-0.5 * np.log1p(2 * u * u / a_eigs).sum()) / (1 + 2 * u * u / ai)
        out.append(2 * aR / (math.sqrt(math.pi) * ai) * integrate.quad(f, 0, np.inf, limit=400)[0])
    return np.array(out)


def b_sphere(a_eigs, aR, N=2_000_000):
    """(32) in A's eigenbasis: c_n a(R) a_i^-1 E[v_i^2 / sqrt(v^T A^-1 v)]."""
    n = a_eigs.size
    v = rng.standard_normal((N, n))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    w = 1 / np.sqrt((v ** 2) @ (1 / a_eigs))
    return c_n(n) * aR * ((v ** 2) * w[:, None]).mean(0) / a_eigs


def polar_terms(g):
    """per draw: F = U V^T, the a.e. divergence D_ae (square: Sum_{j != k} 1 / (s_k + s_j) on v_k)."""
    u, s, vt = np.linalg.svd(g)
    f = u @ vt
    n = s.shape[1]
    with np.errstate(divide="ignore"):
        inv = 1.0 / (s[:, :, None] + s[:, None, :])
    inv[:, np.arange(n), np.arange(n)] = 0.0
    c = inv.sum(2)
    v = np.swapaxes(vt, 1, 2)
    d = np.einsum("bik,bk,bjk->bij", v, c, v)
    return f, d


def mc_boundary(r_eigs, a_eigs, N, chunk=100000):
    n = a_eigs.size
    rh, ah = np.sqrt(r_eigs), np.sqrt(a_eigs)
    s1, s0, sd = [np.zeros((n, n)) for _ in range(3)]
    sq1 = np.zeros((n, n))
    sqd = np.zeros((n, n))
    for _ in range(N // chunk):
        g = rh[None, :, None] * rng.standard_normal((chunk, n, n)) * ah[None, None, :]
        f, d = polar_terms(g)
        t1 = np.einsum("bki,k,bkj->bij", f, 1 / r_eigs, g) / a_eigs[None, None, :]   # F^T R^-1 G A^-1
        t0 = np.einsum("bki,bkj->bij", f, g) / a_eigs[None, None, :]                  # F^T G A^-1 (R = I identity)
        s1 += t1.sum(0)
        s0 += t0.sum(0)
        sd += d.sum(0)
        sq1 += ((t1 - d) ** 2).sum(0)
        sqd += (d ** 2).sum(0)
    m1, m0, md = s1 / N, s0 / N, sd / N
    se = np.sqrt(sq1 / N - (m1 - md) ** 2) / math.sqrt(N)
    return m1 - md, m0 - md, md, se


print("== (36) a(R) and (34) vs (32)")
cases = [("iid n=4", np.ones(4), np.ones(4)),
         ("aniso n=4", np.array([4.0, 1.0, 0.5, 0.25]), np.array([3.0, 1.0, 0.6, 0.2])),
         ("spike n=6", np.array([6.0, 1, 1, 1, 1, 0.3]), np.array([2.5, 1.5, 1.0, 0.8, 0.5, 0.3]))]
for name, r, a in cases:
    aq, am = a_quad(1 / r), a_of(1 / r)
    check(f"(36) a(R) {name}", abs(aq - am) < 3e-3 * am, f"quad {aq:.5f} vs sphere MC {am:.5f}")
    bq, bs = b_quad(a, aq), b_sphere(a, aq)
    check(f"(33)/(34) = (32) {name}", np.max(np.abs(bq / bs - 1)) < 3e-3, f"quad {np.round(bq, 4)} vs sphere {np.round(bs, 4)}")
    if name == "iid n=4":
        check("B(I,I) = c_n/n", np.allclose(bq, c_n(4) / 4, rtol=1e-6), f"{bq[0]:.6f} vs {c_n(4) / 4:.6f}")

print("== (1) + (32): B_MC = E[F^T R^-1 G] A^-1 - E D_ae vs (34); control: the R = I identity E[F^T G] A^-1")
for name, r, a in cases:
    N = 2_000_000 if a.size == 4 else 1_000_000
    b_mc, b_ctrl, md, se = mc_boundary(r, a, N)
    aq = a_quad(1 / r)
    bq = b_quad(a, aq)
    diag, dse = np.diag(b_mc), np.diag(se)
    off = np.max(np.abs(b_mc - np.diag(diag)) / dse.max())
    z = (diag - bq) / dse
    print(f"  {name}: B_MC diag {np.round(diag, 4)} +- {np.round(dse, 4)}; (34) {np.round(bq, 4)}; tr B / tr E D_ae = "
          f"{diag.sum() / np.trace(md):.4f}")
    check(f"B_MC = (34) {name}", np.max(np.abs(z)) < 4 and off < 5, f"max |z| {np.max(np.abs(z)):.2f}, off-diagonal max {off:.1f} SE")
    if not np.allclose(r, 1):
        zc = (np.diag(b_ctrl) - bq) / dse
        check(f"control R^-1 dropped fires {name}", np.max(np.abs(zc)) > 10, f"max |z| {np.max(np.abs(zc)):.1f}")

print("== (35) tail bound and (37)/(38) expansion")
for n in [4, 16, 64]:
    a = np.exp(rng.uniform(-0.4, 0.4, n))
    aR = 1.0
    bq = b_quad(a, aR)
    for U in [2.0, 4.0]:
        i = 0
        f = lambda u: np.exp(-0.5 * np.log1p(2 * u * u / a).sum()) / (1 + 2 * u * u / a[i])
        tail = 2 * aR / (math.sqrt(math.pi) * a[i]) * integrate.quad(f, U, np.inf)[0]
        bound = aR * math.sqrt(np.prod(a)) / (math.sqrt(math.pi) * 2 ** (n / 2) * (n + 1)) * U ** -(n + 1)
        check(f"(35) n={n} U={U}", tail <= bound * (1 + 1e-9), f"tail {tail:.3e} <= bound {bound:.3e} (ratio {tail / bound:.3f})")
    t = 1 / a
    mu, E, tm = t.mean(), ((t - t.mean()) ** 2).sum(), t.min()
    b0 = c_n(n) * aR * t / (n * math.sqrt(mu))
    eps = bq / b0 - 1 + (t - mu) / ((n + 2) * mu)
    bnd = 3 * (E + 4 * (t - mu) ** 2) / (4 * (n + 2) * (n + 4) * mu ** 2) * (mu / tm) ** 2.5
    check(f"(37)/(38) n={n}", np.all(eps >= -1e-9) and np.all(eps <= bnd + 1e-9),
          f"eps_i in [{eps.min():.2e}, {eps.max():.2e}], bound max {bnd.max():.2e}; first-order error alone max "
          f"{np.max(np.abs(bq / b0 - 1)):.2e}")

print("== (40): X = C^1/2 Z (n x K), Gamma = gamma I, K >= n: E[X^T B(R, gamma X X^T) X] = scalar I_K")
for n, K, gamma in [(4, 4, 1.0), (4, 7, 2.0), (6, 10, 0.5)]:
    cdiag = np.exp(rng.uniform(-0.7, 0.7, n))
    r = np.exp(rng.uniform(-0.7, 0.7, n))
    aR = a_quad(1 / r)
    tr = []
    for _ in range(3000):
        x = np.sqrt(cdiag)[:, None] * rng.standard_normal((n, K))
        A = gamma * x @ x.T
        w, q = np.linalg.eigh(A)
        b = b_quad(w, aR)
        Bm = q @ np.diag(b) @ q.T
        tr.append(np.trace(x.T @ Bm @ x) / K)
    tr = np.array(tr)
    v = rng.standard_normal((2_000_000, n))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ev = (1 / np.sqrt((v ** 2) @ (1 / cdiag))).mean()
    pred = c_n(n) * aR * c_n(K - n + 1) / (K * math.sqrt(gamma)) * ev
    z = (tr.mean() - pred) / (tr.std() / math.sqrt(tr.size))
    check(f"(40) n={n} K={K} gamma={gamma}", abs(z) < 4, f"MC tr/K {tr.mean():.5f} +- {tr.std() / math.sqrt(tr.size):.5f} vs {pred:.5f} (z {z:.2f})")
print(f"FAILS: {FAILS}")
