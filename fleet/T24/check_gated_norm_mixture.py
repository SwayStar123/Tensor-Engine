"""F200-T24: the first step through an RMS norm of a gated mix of correlated streams (docs/todo.md O35 a, d).

Rule checked (REPORT.md): given the streams' Gram G = X X^T / d, every first-step quantity of
y = v / sqrt(m + e), v = sum_j a_j X_j, m = a^T G a, a_j = phi(alpha z_j + b_j) + delta, z ~ N(0, I_n), is
E_z of a rational function of a(z) over powers of (m + e): an n-dimensional Gauss-Hermite integral.

Checks: finite differences of the backward; Monte Carlo of the executed forward / backward / finite step with an
honest gate projection W; quadrature convergence; P480's at-mean gap; the copies closed form; two uses sharing W
(Mehler series). Negative controls: the at-mean reading and a Gram without its off-diagonal must fail the same
Monte Carlo band, and anti-aligned streams must be refused.  numpy only; `python check_gated_norm_mixture.py`.
"""
import itertools
import math
import sys

import numpy as np

SIGMA_PASS = 5.0     # a pass: every entry within 5 standard errors (about 100 entries: familywise < 1e-4)
SIGMA_FAIL = 10.0    # a negative control: some entry beyond 10


def sigmoid(u):
    return 1 / (1 + np.exp(-u))


def grid(n, k):
    """Tensor Gauss-Hermite nodes (k^n, n) and weights of N(0, I_n)."""
    x, w = np.polynomial.hermite_e.hermegauss(k)
    w = w / w.sum()
    z = np.array(list(itertools.product(x, repeat=n)))
    return z, np.prod(np.array(list(itertools.product(w, repeat=n))), axis=1)


class Gate:
    """a = phi(alpha z + b) + delta, phi the sigmoid."""

    def __init__(self, alpha, b, delta):
        self.alpha, self.b, self.delta = alpha, np.asarray(b, float), delta

    def a(self, z):
        return sigmoid(self.alpha * z + self.b) + self.delta

    def slope(self, z):                       # phi' at the gate's argument
        s = sigmoid(self.alpha * z + self.b)
        return s * (1 - s)

    def box(self):
        return self.delta, 1 + self.delta


def positive_on_box(G, gate):
    """A sufficient certificate that m = a^T G a > 0 on the gates' range: G positive definite, or entrywise >= 0 with
    a positive diagonal and gates bounded below by a positive number. Otherwise the rule refuses."""
    low, _ = gate.box()
    lam = np.linalg.eigvalsh(G)[0]
    if lam > 1e-12 * np.trace(G):
        return True
    return bool(low > 0 and (G >= 0).all() and (np.diag(G) > 0).all())


def kernel(G, a, e):
    """K(a) = X P^2 X^T / (d (m + e)) per node, with m, t: K_jk = (G_jk - (2 - t)(Ga)_j (Ga)_k / (m + e)) / (m + e)."""
    Ga = a @ G
    m = np.einsum("ij,ij->i", Ga, a)
    q = m + e
    t = m / q
    K = (G[None] - ((2 - t) / q)[:, None, None] * Ga[:, :, None] * Ga[:, None, :]) / q[:, None, None]
    return K, m, q, t


def rule(G, e, d, gate, k, step=None):
    """The first-step moments by quadrature. ``step``: (D, H, var, mu) with D = dX dX^T / d, H = X dX^T / d, the gate
    argument's change eta_j = mu(z)_j + N(0, var) independent over j."""
    z, w = grid(len(G), k)
    a = gate.a(z)
    K, m, q, t = kernel(G, a, e)
    out = {"t": w @ t,
           "BX": np.einsum("i,ij,ik->jk", w * (1 - t * (2 - t) / d) / q, a, a),   # E <dX_j, dX_k> / d
           "BA": np.einsum("i,ijk->jk", w, K)}                                    # E da_j da_k / d
    if step is not None:
        D, H, var, mu = step
        s = gate.slope(z)
        qv = s * mu(z)
        sq = np.einsum("ij,jk,ik->i", qv, G, qv) + 2 * np.einsum("ij,jk,ik->i", qv, H, a) \
            + np.einsum("ij,jk,ik->i", a, D, a)
        rad = np.einsum("ij,jk,ik->i", a, G, qv) + np.einsum("ij,jk,ik->i", a, H, a)
        noise = var * np.einsum("ij,ijj->i", s ** 2, K)
        out["dy2"] = w @ ((sq - (2 - t) * rad ** 2 / q) / q + noise)              # E |dy|^2 / d
    return out


def at_mean(G, e, d, gate, k):
    """The reading the engine has today: 1 / (m + e) at E m, the gates' second moments beside it."""
    z, w = grid(len(G), k)
    a = gate.a(z)
    A2 = np.einsum("i,ij,ik->jk", w, a, a)
    m = (A2 * G).sum()
    q, t = m + e, m / (m + e)
    Ga2 = G @ A2 @ G
    return {"BX": A2 * (1 - t * (2 - t) / d) / q, "BA": (G - (2 - t) * Ga2 / q) / q}


def forward(X, a, e):
    v = a @ X
    m = (v ** 2).mean(-1)
    return v / np.sqrt(m + e)[..., None]


def finite_difference(X, a, g, e, h=1e-6):
    """max relative error of dX_j = a_j dv, da_j = <X_j, dv> against central differences of L = <g, y>."""
    n, d = X.shape
    v = a @ X
    q = (v ** 2).mean() + e
    y = v / math.sqrt(q)
    dv = (g - y * (y @ g) / d) / math.sqrt(q)
    num_a = np.array([(g @ forward(X, a + h * np.eye(n)[j], e) - g @ forward(X, a - h * np.eye(n)[j], e)) / (2 * h)
                      for j in range(n)])
    j, c = 1, 3
    E = np.zeros_like(X)
    E[j, c] = h
    num_x = (g @ forward(X + E, a, e) - g @ forward(X - E, a, e)) / (2 * h)
    return max(np.abs(num_a - X @ dv).max() / np.abs(X @ dv).max(), abs(num_x - a[j] * dv[c]) / abs(a[j] * dv[c]))


def rms_norm(x):
    return x / np.sqrt((x ** 2).mean())


def monte_carlo(X, e, gate, rng, trials, step=None, chunk=10000):
    """The executed gate (W drawn per trial, z = W rms_norm(vec X)), mix, norm and backward of a unit cotangent; with
    ``step`` = (dX, dalpha, db, h) also |y(theta + h dtheta) - y|^2 / (d h^2) for a fresh dW ~ W."""
    n, d = X.shape
    r = rms_norm(X.ravel())
    sums = {}

    def add(name, value):
        s = sums.setdefault(name, [0, 0, 0])
        s[0] += value.sum(0)
        s[1] += (value ** 2).sum(0)
        s[2] += len(value)
    for _ in range(trials // chunk):
        W = rng.standard_normal((chunk, n, n * d)) / math.sqrt(n * d)
        z = W @ r
        a = gate.a(z)
        g = rng.standard_normal((chunk, d))
        v = a @ X
        q = (v ** 2).mean(-1) + e
        y = v / np.sqrt(q)[:, None]
        dv = (g - y * np.einsum("ij,ij->i", y, g)[:, None] / d) / np.sqrt(q)[:, None]
        da = dv @ X.T
        add("t", (y ** 2).mean(-1))
        add("BX", a[:, :, None] * a[:, None, :] * (dv ** 2).mean(-1)[:, None, None])
        add("BA", da[:, :, None] * da[:, None, :] / d)
        if step is not None:
            dX, dalpha, db, h = step
            U = rng.standard_normal((chunk, n, n * d)) / math.sqrt(n * d)
            moved = Gate(gate.alpha + h * dalpha, gate.b + h * db, gate.delta)
            a1 = moved.a((W + h * U) @ rms_norm((X + h * dX).ravel()))
            add("dy2", ((forward(X + h * dX, a1, e) - y) ** 2).mean(-1) / h ** 2)
    return {k: (s[0] / s[2], np.sqrt((s[1] / s[2] - (s[0] / s[2]) ** 2) / s[2])) for k, s in sums.items()}


def worst(pred, mc, keys):
    """The largest |prediction - Monte Carlo mean| in standard errors over ``keys``."""
    return max(float(np.max(np.abs(np.asarray(pred[k]) - mc[k][0]) / mc[k][1])) for k in keys)


def hermite_coefficients(f, k, order):
    """c_kappa = E f(z) he_kappa(z) (orthonormal Hermite), kappa in {0..order}^n, of f on the k^n grid (last axes)."""
    x, w = np.polynomial.hermite_e.hermegauss(k)
    w = w / w.sum()
    He = np.array([np.polynomial.hermite_e.hermeval(x, [0] * i + [1]) / math.sqrt(math.factorial(i))
                   for i in range(order + 1)]) * w
    n = f.ndim
    for axis in range(n):
        f = np.moveaxis(np.tensordot(He, f, axes=(1, axis)), 0, axis)
    return f


def two_use(G1, G2, e, gate, k, order, rho):
    """M_jk = E w_j(z) w'_k(z'), w = a / sqrt(m + e), for z, z' of correlation rho per coordinate (Mehler)."""
    n = len(G1)
    z, _ = grid(n, k)

    def coefficients(G):
        a = gate.a(z)
        _, _, q, _ = kernel(G, a, e)
        return [hermite_coefficients((a[:, j] / np.sqrt(q)).reshape((k,) * n), k, order) for j in range(n)]
    degree = np.indices((order + 1,) * n).sum(0)
    c1, c2 = coefficients(G1), coefficients(G2)
    return np.array([[(rho ** degree * c1[j] * c2[l]).sum() for l in range(n)] for j in range(n)])


def two_use_monte_carlo(X1, X2, e, gate, rng, trials, chunk=10000):
    n, d = X1.shape
    r1, r2 = rms_norm(X1.ravel()), rms_norm(X2.ravel())
    total, square, count = 0.0, 0.0, 0
    for _ in range(trials // chunk):
        W = rng.standard_normal((chunk, n, n * d)) / math.sqrt(n * d)
        value = np.einsum("ij,ij->i", forward(X1, gate.a(W @ r1), e), forward(X2, gate.a(W @ r2), e)) / d
        total, square, count = total + value.sum(), square + (value ** 2).sum(), count + chunk
    mean = total / count
    return mean, math.sqrt((square / count - mean ** 2) / count), float(r1 @ r2) / (n * d)


def main():
    rng = np.random.default_rng(24)
    n, d = 4, 64
    failures = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            failures.append(name)

    # --- stress case: O(1) gate slope, biases, unequal correlated streams, a visible eps ---------------------------
    base = rng.standard_normal((n, d))
    L = np.array([[1.0, 0, 0, 0], [0.9, 0.6, 0, 0], [0.4, 0.5, 1.2, 0], [-0.3, 0.8, 0.2, 0.7]])
    X = L @ base
    G = X @ X.T / d
    gate = Gate(1.5, [0.5, -0.5, 0.0, 1.0], 1e-6)
    e = 0.05

    fd = finite_difference(X, gate.a(rng.standard_normal(n)), rng.standard_normal(d), e)
    check("backward formula vs finite differences", fd < 1e-6, f"max relative error {fd:.2e}")
    check("positivity certificate (stress)", positive_on_box(G, gate), f"lambda_min G = {np.linalg.eigvalsh(G)[0]:.3g}")

    dX = rng.standard_normal((n, d)) * 0.7
    dalpha, db, h = 0.8, np.array([0.3, -0.2, 0.5, 0.1]), 1e-5
    r = rms_norm(X.ravel())
    dr = (dX.ravel() - r * (r @ dX.ravel()) / (n * d)) / math.sqrt((X ** 2).mean())
    var = gate.alpha ** 2 * (1 + dr @ dr / (n * d))          # alpha (dW r + W dr): independent of z, N(0, var)
    step = (dX @ dX.T / d, X @ dX.T / d, var, lambda z: dalpha * z + db)

    mc = monte_carlo(X, e, gate, rng, 400000, (dX, dalpha, db, h))
    keys = ("t", "BX", "BA", "dy2")
    coarse, fine = rule(G, e, d, gate, 24, step), rule(G, e, d, gate, 32, step)
    # each quantity's quadrature change over its Monte Carlo standard error, both on the quantity's scale; the stress
    # case's poles sit near the real axis (m + e small where gates close), so convergence is slow
    conv = max(float(np.max(np.abs(coarse[k] - fine[k])) / np.max(mc[k][1])) for k in keys)
    check("quadrature converged below a tenth of each Monte Carlo standard error (stress, K = 24 vs 32)", conv < 0.1,
          f"largest change {conv:.1e} standard errors")
    z = worst(fine, mc, keys)
    check("rule vs executed Monte Carlo (init backward + one step)", z < SIGMA_PASS, f"worst {z:.2f} standard errors")

    # --- negative controls on the same Monte Carlo -------------------------------------------------------------
    z = worst(at_mean(G, e, d, gate, 24), mc, ("BX", "BA"))
    check("NEGATIVE CONTROL at-mean reading is rejected", z > SIGMA_FAIL, f"worst {z:.1f} standard errors")
    z = worst(rule(np.diag(np.diag(G)), e, d, gate, 24, step), mc, keys)
    check("NEGATIVE CONTROL Gram without its off-diagonal is rejected", z > SIGMA_FAIL, f"worst {z:.1f} standard errors")
    G_anti = np.outer([1, -1, 1, 1], [1, -1, 1, 1]).astype(float)
    k8, k16 = rule(G_anti, 0.0, d, gate, 8)["BX"], rule(G_anti, 0.0, d, gate, 16)["BX"]
    check("NEGATIVE CONTROL anti-aligned streams are refused", not positive_on_box(G_anti, gate),
          f"certificate fails; quadrature diverges (K 8 -> 16 changes BX by x{float(np.max(k16 / k8)):.3g})")

    # --- two uses sharing the gate projection -------------------------------------------------------------------
    X2 = (L[::-1] * 0.8) @ (0.6 * base + 0.8 * rng.standard_normal((n, d)))
    mean, se, rho = two_use_monte_carlo(X, X2, e, gate, rng, 400000)
    M = two_use(G, X2 @ X2.T / d, e, gate, 16, 10, rho)
    pred = float((M * (X @ X2.T / d)).sum())
    independent = float((two_use(G, X2 @ X2.T / d, e, gate, 16, 10, 0.0) * (X @ X2.T / d)).sum())
    check("two uses, Mehler series vs Monte Carlo (E <y, y'> / d)", abs(pred - mean) < SIGMA_PASS * se,
          f"rule {pred:.6f}, MC {mean:.6f} +- {se:.1e}, gate correlation {rho:.3f}")
    check("NEGATIVE CONTROL independent gates across uses are rejected", abs(independent - mean) > SIGMA_FAIL * se,
          f"{abs(independent - mean) / se:.1f} standard errors")

    # --- the DeepSeek operating point: alpha 0.01, delta 1e-6, eps 2.2e-16 ----------------------------------------
    ds = Gate(0.01, np.zeros(n), 1e-6)
    eps = 2.2e-16
    x = rng.standard_normal(d)
    for kappa in (0.0, 0.05):
        Xk = x + kappa * np.linalg.norm(x) * rms_norm(rng.standard_normal((n, d))) / math.sqrt(d)
        Gk = Xk @ Xk.T / d
        a8, a12 = rule(Gk, eps, d, ds, 8), rule(Gk, eps, d, ds, 12)
        conv = float(np.max(np.abs(a8["BX"] / a12["BX"] - 1)))
        gap = float(np.max(np.abs(at_mean(Gk, eps, d, ds, 12)["BX"] / a12["BX"] - 1)))
        check(f"DeepSeek point kappa = {kappa}: converged, certificate holds",
              conv < 1e-12 and positive_on_box(Gk, ds), f"K 8 vs 12 {conv:.1e}; at-mean relative gap on BX {gap:.2e}")
        if kappa == 0.0:
            s = Gk[0, 0]
            c2 = (ds.alpha * 0.25 / (0.5 + ds.delta)) ** 2
            closed = (1 + c2 * (1 - 1 / n)) / n ** 2 * (1 - 1 / d) / s       # E (a_j / S)^2 (1 - 1/d) / rms(x)^2
            err = abs(a12["BX"][0, 0] / closed - 1)
            check("copies closed form E (a_j/S)^2 = (1 + c^2 (1 - 1/n)) / n^2 + O(alpha^4)", err < 10 * c2 ** 2,
                  f"relative error {err:.1e} (c^2 = {c2:.2e})")
            check("copies: gate gradient vanishes (da = O(eps))", float(np.abs(a12["BA"]).max()) < 1e-12,
                  f"max |E da_j da_k| / d = {float(np.abs(a12['BA']).max()):.1e}")
    worst_gap = 0.0
    for alpha in np.linspace(0.0, 0.05, 11):
        gate5 = Gate(alpha, np.zeros(n), 1e-6)
        Gc = np.full((n, n), 1.0)
        worst_gap = max(worst_gap, float(np.max(np.abs(at_mean(Gc, eps, d, gate5, 12)["BX"]
                                                        / rule(Gc, eps, d, gate5, 12)["BX"] - 1))))
    check("P480's at-mean gap at copies, alpha <= 0.05, reproduced (2.9e-7 to its two digits)",
          abs(worst_gap - 2.9e-7) < 0.05e-7, f"largest relative gap {worst_gap:.3e}")

    print("\n" + (f"FAILED: {failures}" if failures else "ALL CHECKS PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
