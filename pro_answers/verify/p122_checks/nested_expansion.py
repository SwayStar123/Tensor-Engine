"""P122 §5 on a nested scalar toy where E F(X_J^V) is computable exactly (nested Gauss quadrature, no sampling):
X_{j+1} = mu(X_j) + sigma(X_j) xibar_V, xibar_V the mean of V iid centred noises (Gaussian: N(0, 1/V); centred
exponential: Gamma(V, 1)/V - 1, so T3 != 0). Checks the recursion (5.5) for v0 (1/V) and w0 (1/V^2), the certified
remainders (5.6)/(5.7) with (5.3), Richardson (5.10)-(5.13), #291's `_particle` bound, and the counterexample (5.1)."""
import math
import numpy as np
import sympy as sp
from scipy import special
from common import check, summary

rng = np.random.default_rng(5122)
J = 3
x0 = 0.2
y = sp.Symbol("y")
mu_e = sp.Rational(3, 10) + sp.Rational(4, 5) * sp.tanh(y)
sg_e = sp.Rational(3, 5) + sp.Rational(1, 4) * sp.sin(2 * y)
F_e = sp.sin(sp.Rational(3, 2) * y) + sp.Rational(1, 5) * y ** 2
mu_f, sg_f = sp.lambdify(y, mu_e, "numpy"), sp.lambdify(y, sg_e, "numpy")
F_f = sp.lambdify(y, F_e, "numpy")
NOISES = {"gaussian": dict(k3=0.0), "exponential": dict(k3=2.0)}


def nodes(noise, V, n=80):
    """quadrature for xibar_V."""
    if noise == "gaussian":
        z, w = np.polynomial.hermite_e.hermegauss(n)
        return z / math.sqrt(V), w / w.sum()
    k = np.arange(n)                                                # Golub-Welsch for Gamma(V, 1) (no overflow)
    Jm = np.diag(2 * k + V) + np.diag(np.sqrt((k[1:]) * (k[1:] + V - 1)), 1) + np.diag(np.sqrt((k[1:]) * (k[1:] + V - 1)), -1)
    g, Q = np.linalg.eigh(Jm)
    return g / V - 1, Q[0] ** 2


def exact(noise, V):
    z, w = nodes(noise, V)

    def u(j, xx):
        if j == J:
            return F_f(xx)
        nxt = mu_f(xx)[..., None] + sg_f(xx)[..., None] * z
        return (u(j + 1, nxt) * w).sum(-1)
    return float(u(0, np.array(x0)))


def coefficients(k3):
    """(5.5): u_j, v_j, w_j as sympy expressions in y; A phi = phi''(mu) s^2 / 2, B phi = phi'''(mu) s^3 k3/6 + phi''''(mu) s^4 / 8."""
    sub = lambda e: e.subs(y, mu_e)
    A = lambda e: sub(sp.diff(e, y, 2)) * sg_e ** 2 / 2
    B = lambda e: sub(sp.diff(e, y, 3)) * sg_e ** 3 * k3 / 6 + sub(sp.diff(e, y, 4)) * sg_e ** 4 / 8
    u, v, w = [None] * (J + 1), [None] * (J + 1), [None] * (J + 1)
    u[J], v[J], w[J] = F_e, sp.Integer(0), sp.Integer(0)
    for j in range(J - 1, -1, -1):
        u[j] = sub(u[j + 1])
        v[j] = sub(v[j + 1]) + A(u[j + 1])
        w[j] = sub(w[j + 1]) + A(v[j + 1]) + B(u[j + 1])
    return u, v, w


GRID = np.linspace(-25, 25, 20001)


def sup_d(e, r):
    f = sp.lambdify(y, sp.diff(e, y, r), "numpy")
    return float(np.max(np.abs(np.broadcast_to(f(GRID), GRID.shape))))


def moments(noise):
    """m_r = sup_x (E|sigma(x) xi|^r)^(1/r) = sigma_max ||xi||_r (one particle)."""
    smax = 0.85
    if noise == "gaussian":
        nr = lambda r: (2 ** (r / 2) * special.gamma((r + 1) / 2) / math.sqrt(math.pi)) ** (1 / r)
    else:
        xl, wl = special.roots_laguerre(200)
        nr = lambda r: ((np.abs(xl - 1) ** r * wl).sum()) ** (1 / r)
    return {r: smax * nr(r) for r in range(2, 7)}


for noise, par in NOISES.items():
    u, v, w = coefficients(par["k3"])
    u0, v0, w0 = (float(sp.lambdify(y, e[0])(x0)) for e in (u, v, w))
    m = moments(noise)
    R1 = lambda e: m[2] ** 2 / 2 * sup_d(e, 2)
    R2 = lambda e: m[3] ** 3 / 6 * sup_d(e, 3) + m[4] ** 4 / 8 * sup_d(e, 4)
    R3 = lambda e: ((m[4] ** 4 + 3 * m[2] ** 4) / 24 * sup_d(e, 4) + m[5] ** 5 / 12 * sup_d(e, 5)
                    + m[6] ** 6 / 48 * sup_d(e, 6))
    B2 = sum(R2(u[j + 1]) + R1(v[j + 1]) for j in range(J))
    B3 = sum(R3(u[j + 1]) + R2(v[j + 1]) + R1(w[j + 1]) for j in range(J))
    print(f"[{noise}] u0 = F(x_J) = {u0:.12f}, v0 = {v0:.8f}, w0 = {w0:.8f}; B2 = {B2:.4g}, B3 = {B3:.4g}")
    VS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256]
    E = {V: exact(noise, V) for V in VS}
    ok2 = ok3 = True
    for V in VS:
        r2, r3 = E[V] - u0 - v0 / V, E[V] - u0 - v0 / V - w0 / V ** 2
        ok2 &= abs(r2) <= B2 / V ** 2
        ok3 &= abs(r3) <= B3 / V ** 3
        if V in (1, 4, 16, 64, 256):
            print(f"   V = {V:3d}: exact bias {E[V] - u0:+.4e}; V^2 (E - u0 - v0/V) = {V * V * r2:+.6f} (-> w0 {w0:+.6f}); "
                  f"V^3 (E - u0 - v0/V - w0/V^2) = {V ** 3 * r3:+.5f}")
    lim = 256 ** 2 * (E[256] - u0 - v0 / 256)
    check(f"(5.5) [{noise}] recursion's w0 = lim V^2 (E F(X^V) - u0 - v0/V) (exact quadrature, V = 256)",
          abs(lim - w0) < 2e-2 * max(1, abs(w0)), f"{lim:.6f} vs {w0:.6f}")
    lim1 = 256 * (E[256] - u0)
    check(f"(5.5) [{noise}] recursion's v0 = lim V (E F(X^V) - u0)", abs(lim1 - v0 - w0 / 256) < 1e-3, f"{lim1:.6f} vs {v0 + w0 / 256:.6f}")
    check(f"(5.6) [{noise}] |E F(X^V) - u0 - v0/V| <= B2/V^2 for V = 1..256", ok2, f"B2 = {B2:.3g}")
    check(f"(5.7) [{noise}] |E F(X^V) - u0 - v0/V - w0/V^2| <= B3/V^3 for V = 1..256", ok3, f"B3 = {B3:.3g}")
    # control: the T3 term dropped from B (only matters for the skewed noise)
    if par["k3"]:
        u_, v_, wbad = coefficients(0.0)
        wb = float(sp.lambdify(y, wbad[0])(x0))
        lim2 = 2 * lim - 128 ** 2 * (E[128] - u0 - v0 / 128)          # removes the V^-3 term from the limit
        check(f"control [{noise}]: w0 without the T3 term misses the V^-2 coefficient", abs(lim2 - wb) > 10 * abs(lim2 - w0),
              f"without T3 {wb:.6f}, with {w0:.6f}, extrapolated limit {lim2:.6f}")
    # Richardson (5.10)-(5.12) and the shipped `_particle` bound
    worst = [0, 0, 0]
    r291 = []
    for V in (2, 4, 8, 16, 32, 64, 128):
        r2c = 2 * E[2 * V] - E[V] - u0
        r3c = E[V // 2] / 3 - 2 * E[V] + 8 / 3 * E[2 * V] - u0 if V >= 2 else None
        worst[0] = max(worst[0], abs(r2c) / (1.5 * B2 / V ** 2))
        worst[1] = max(worst[1], abs(r3c) / (5 * B3 / V ** 3))
        d0, d1 = E[V // 2] - E[V], E[V] - E[2 * V]
        est, curve = d1 - (d0 - 2 * d1) / 3, abs(d0 - 2 * d1) / 6
        worst[2] = max(worst[2], abs(E[2 * V] - u0 - est) / curve)
        r291.append(f"{V}: {abs(E[2 * V] - u0 - est) / curve:.2f}")
        if V in (2, 8, 32):
            print(f"   V = {V:3d}: Y_2V bias {E[2 * V] - u0:+.3e}; R2 {r2c:+.3e} (bound {1.5 * B2 / V ** 2:.2e}); "
                  f"R3 {r3c:+.3e} (bound {5 * B3 / V ** 3:.2e}); #291 |true - estimate| {abs(E[2 * V] - u0 - est):.2e} vs |c2| term {curve:.2e}")
    check(f"(5.10) [{noise}] |bias R2| <= 3 B2 / (2 V^2), V = 2..128", worst[0] <= 1, f"max ratio {worst[0]:.2e}")
    check(f"(5.12) [{noise}] |bias R3| <= 5 B3 / V^3, V = 2..128", worst[1] <= 1, f"max ratio {worst[1]:.2e}")
    print(f"   #291 `_particle` stated remainder |r(2V)| <= |c2|/(4V^2): ratio |true 2V error - estimated bias| / |c2| term "
          f"by V: {', '.join(r291)}  (> 1 = the Stated bound fails)")
    sl = [math.log(abs(E[V // 2] / 3 - 2 * E[V] + 8 / 3 * E[2 * V] - u0)) for V in (32, 64)]
    check(f"(5.11) [{noise}] R3 bias decays like V^-3 (V = 32 -> 64)", abs((sl[1] - sl[0]) / math.log(2) + 3) < 0.25,
          f"slope {(sl[1] - sl[0]) / math.log(2):.2f}")

# Richardson weights, bias and variance constants (5.10)-(5.13)
w3 = np.array([1 / 3, -2, 8 / 3])
Vf = np.array([0.5, 1, 2])
check("(5.11) weights: sum 1, kill 1/V and 1/V^2", np.allclose([w3.sum(), (w3 / Vf).sum(), (w3 / Vf ** 2).sum()], [1, 0, 0]),
      "ok")
check("(5.12) constants 5 (= sum |w_i| (V/V_i)^3) and 4 (^2); (5.10) 3/2", abs((np.abs(w3) / Vf ** 3).sum() - 5) < 1e-12 and
      abs((np.abs(w3) / Vf ** 2).sum() - 4) < 1e-12 and abs(2 / 4 + 1 - 1.5) < 1e-12, "5, 4, 3/2")
check("(5.13) variance constants 3 and 70/9; work 3V and 3.5V", abs((w3 ** 2 / Vf).sum() - 70 / 9) < 1e-12 and
      abs(4 / 2 + 1 - 3) < 1e-12, f"{(w3 ** 2 / Vf).sum():.6f}")

# counterexample (5.1): smooth population maps, conditional covariance |x| -> V^-3/2
for V in (16, 256, 4096):
    N = 4_000_000
    X1 = rng.standard_normal(N) / math.sqrt(V)
    X2 = np.sqrt(np.abs(X1)) * rng.standard_normal(N) / math.sqrt(V)
    m, se = (X2 ** 2).mean() * V ** 1.5, (X2 ** 2).std() * V ** 1.5 / math.sqrt(N)
    X2s = np.abs(X1) * rng.standard_normal(N) / math.sqrt(V)          # control: Sigma(x) = x^2 (smooth) -> V^-2
    ms = (X2s ** 2).mean() * V ** 2
    check(f"(5.1) V = {V}: V^3/2 E F(X_2) = sqrt(2/pi); control Sigma = x^2 gives V^2 E F = 1", abs(m - math.sqrt(2 / math.pi)) < 4 * se
          and abs(ms - 1) < 0.01, f"{m:.4f} ± {se:.4f} vs {math.sqrt(2 / math.pi):.4f}; control {ms:.4f}")
summary()
