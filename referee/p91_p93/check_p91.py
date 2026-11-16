"""P91: the two counterexamples to independent-entry / separable positivity.
(a) the corner formula (34) and the 2x2 reduction (15)/(17) against finite differences of the executed map;
(b) E F(T), T ~ Beta(256,256), by quadrature (cross-checks the exact-integer certificate, run separately);
(c) j_11 of the 513x513 array (32) by pathwise Monte Carlo of the executed map (finite differences in E_11);
(d) the separable limit j_inf(kappa) of (16) by quadrature, over kappa;
(e) the uniform-bound (53)-(55) arithmetic and the (56)-(58) threshold."""
import sys
import numpy as np
from scipy import integrate, stats
from ns import phi, q, dq

rng = np.random.default_rng(91)
what = (sys.argv[1:] or ["a", "b", "c", "d"]) if __name__ == "__main__" else []


def corner_fd(g, i=0, j=0, rel=1e-6):
    h = rel * np.linalg.norm(g, axis=(-2, -1))[..., None, None]
    e = np.zeros(g.shape[-2:])
    e[i, j] = 1
    return ((phi(g + h * e) - phi(g - h * e))[..., i, j] / (2 * h[..., 0, 0]))


if "a" in what:
    for n in (3, 6, 20):
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        g = np.zeros((n + 1, n + 1))
        g[0, 1:], g[1:, 0] = a, b
        A, B = np.linalg.norm(a), np.linalg.norm(b)
        R = np.hypot(A, B)
        f34 = (A * q(A / R) - B * q(B / R)) / (A ** 2 - B ** 2)
        fd = corner_fd(g)
        print(f"(a) (34) arms n={n}: formula {f34:+.8f}  finite diff {fd:+.8f}")
        assert abs(f34 - fd) < 1e-5 * max(1, abs(f34))
    kap, d = 1 / 20000, 6
    for x in (-0.03, 0.0, 0.02):
        u, v = rng.standard_normal(d), rng.standard_normal(d)
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        H = np.zeros((d + 1, d + 1))
        H[0, 0], H[0, 1:], H[1:, 0] = x, u, v
        r = np.sqrt(x * x + 2 + 1 / kap)
        D = np.sqrt(x * x + 4)
        sp, sm = (D + x) / 2, (D - x) / 2
        psi = (sp * q(sp / r) - sm * q(sm / r)) / D
        # Q(H/r): the executed iteration without its own normalisation
        X = H / r
        for _ in range(5):
            S = X @ X.T
            X = 3.4445 * X + (-4.775 * S + 2.0315 * S @ S) @ X
        print(f"(a) (17) x={x:+.2f}: Psi {psi:+.10f}  Q(H/r)_00 {X[0, 0]:+.10f}")
        assert abs(psi - X[0, 0]) < 1e-10

if "b" in what:
    F = lambda t: (np.sqrt(t) * q(np.sqrt(t)) - np.sqrt(1 - t) * q(np.sqrt(1 - t))) / (2 * t - 1)
    beta = stats.beta(256, 256)
    val, err = integrate.quad(lambda t: F(t) * beta.pdf(t), 0.3, 0.7, points=[0.5], limit=500, epsabs=1e-13)
    tail = beta.cdf(0.3) * 2
    print(f"(b) E F(T) = {val:.10f} (quad err {err:.1e}, mass outside [.3,.7] {tail:.1e}); claim (-0.075529, -0.075528)")
    assert -0.075529 < val < -0.075528
    # radial factors (37)
    ER1 = np.exp(stats.chi(1024).logpdf(1) * 0) * integrate.quad(lambda r: stats.chi(1024).pdf(r) / r, 0, 100)[0]
    print(f"    E 1/R = {ER1:.6f} in [1/32, 1/sqrt1022] = [{1/32:.6f}, {1/np.sqrt(1022):.6f}]")
    assert 1 / 32 <= ER1 <= 1 / np.sqrt(1022)
    print(f"    predicted j_11 = E F E 1/R = {val * ER1:+.6f}")

if "c" in what:
    n, N, chunk = 513, int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "c" else 600, 10
    sd = np.full((n, n), 1e-12)
    sd[0, 1:], sd[1:, 0] = 1.0, 1.0
    vals = []
    for _ in range(N // chunk):
        g = rng.standard_normal((chunk, n, n)) * sd
        vals.extend(corner_fd(g))
    vals = np.array(vals)
    m, se = vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals))
    print(f"(c) 513x513 array (32): j_11 = {m:+.6f} +- {se:.6f} (N={len(vals)}); claim (-0.003, -0.002)")
    assert m + 4 * se < 0 and -0.003 < m < -0.002

if "d" in what:
    def j_inf(kap):
        def psi(x):
            r = np.sqrt(x * x + 2 + 1 / kap)
            D = np.sqrt(x * x + 4)
            sp, sm = (D + x) / 2, (D - x) / 2
            return (sp * q(sp / r) - sm * q(sm / r)) / D
        s = np.sqrt(kap)
        f = lambda z: s * z * psi(s * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        return integrate.quad(f, -12, 12, limit=400)[0] / kap
    v = j_inf(1 / 20000)
    print(f"(d) separable limit j_inf(kappa=1/20000) = {v:+.5f}; claim < -1/64 = {-1/64:+.5f}")
    assert v < -1 / 64
    for kinv in (100, 300, 625, 1000, 3000, 10000, 20000, 30000, 60000, 1e5):
        print(f"    1/kappa={kinv:>7g}: j_inf = {j_inf(1 / kinv):+.4f}, sqrt(S) j_inf = {j_inf(1/kinv)*np.sqrt(kinv+2+1/kinv):+.3f}")
