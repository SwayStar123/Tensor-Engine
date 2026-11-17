"""Answer §2 (eqs. (4)-(9), (13)) against PR #297's `equivalents.singular_law` (checkout path argv[1]) and executed Monte
Carlo eigenvalues: an independent solver of the four-scalar system (5) (Newton continuation from the branch (6)), the
zero atom (7), the flat cubic (9), the bounded use-spike outlier (13) and its threshold. Also Frobenius fluctuations (1)-(2)
and the degree-2 Wick moment (17)-(18)."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tensor_engine.equivalents import Profile, Separable, singular_law, _density   # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def solve(z, r, c, lam, k):
    """(a, b, u, w) of (5) at complex z on the branch (6), by continuation in Im z."""
    al, be, l1 = r.size / k, c.size / k, lam.sum() / k
    path = z.real + 1j * np.geomspace(max(10.0, 10 * abs(z.real)), z.imag, 80)
    zz = path[0]
    w = al * be * l1 / zz
    v = np.array([w / al, w / be, w / l1, w], dtype=complex)
    for zz in path:
        for _ in range(60):
            a, b, u, w = v
            f = np.array([(r * a / (1 - r * a)).sum() / k - w, (c * b / (1 - c * b)).sum() / k - w,
                          (lam * u / (1 - lam * u)).sum() / k - w, zz * a * b * u - w * w])
            j = np.array([[(r / (1 - r * a) ** 2).sum() / k, 0, 0, -1], [0, (c / (1 - c * b) ** 2).sum() / k, 0, -1],
                          [0, 0, (lam / (1 - lam * u) ** 2).sum() / k, -1], [zz * b * u, zz * a * u, zz * a * b, -2 * w]])
            step = np.linalg.solve(j, f)
            v = v - step
            if np.abs(step).max() < 1e-14 * np.abs(v).max():
                break
    return v


def density_k(x, r, c, lam, k, eta=1e-9):
    """K-space density of the nonzero eigenvalues of H H^T (H = G0 / K) at x > 0: -Im g / pi, g = (1 + w) / z."""
    out = []
    for xi in x:
        z = xi + 1j * eta * max(xi, 1e-3)
        w = solve(z, r, c, lam, k)[3]
        out.append(-((1 + w) / z).imag / np.pi)
    return np.array(out)


def sample_eigs(r, c, lam, k, reps, rng):
    m, n = r.size, c.size
    ev = []
    for _ in range(reps):
        g = np.sqrt(r)[:, None] * rng.standard_normal((m, k)) * np.sqrt(lam) @ rng.standard_normal((k, n)) * np.sqrt(c)
        ev.append(np.linalg.svd(g / k, compute_uv=False) ** 2)
    return np.concatenate(ev)


rng = np.random.default_rng(3)
CASES = {
    "flat 60,60,60": (np.ones(60), np.ones(60), np.ones(60)),
    "profiles 40,80,120 (K > m)": (np.repeat([0.5, 3.0], [32, 8]) / np.repeat([0.5, 3.0], [32, 8]).mean(),
                                   np.repeat([0.2, 1.8], [40, 40]), np.repeat([0.3, 2.4], [90, 30])),
    "profiles 90,50,30 (K < n < m)": (np.repeat([0.6, 1.4], [45, 45]), np.repeat([0.25, 4.0], [40, 10]) / 1.0,
                                      np.repeat([0.5, 1.5], [15, 15])),
}
for name, (r, c, lam) in CASES.items():
    c = c / c.mean()
    m, n, k = r.size, c.size, lam.size
    d = min(m, n, k)
    l1 = lam.sum()
    scale = m * n * l1 / k ** 2                        # x_H = x_engine * scale
    law = singular_law(Separable(Profile.of(r), Profile.of(c), Profile.of(lam)))
    # mass and first moment of the four-scalar density on a fine grid
    ev = sample_eigs(r, c, lam, k, 400, rng)
    top = ev.max() * 1.05
    # cubic spacing at a hard edge (x^(-2/3), d = K); with a zero atom the support starts away from 0, which the grid
    # must not touch (the atom's eta-Lorentzian)
    grid = top * (np.linspace(1e-4, 1.0, 3000) ** 3 if d == k else np.linspace(1e-6, 1.0, 4000))
    rho = density_k(grid, r, c, lam, k)
    edge = rho[0] * grid[0] * 3 if d == k else 0.0     # the x^(-2/3) piece below grid[0] (no zero atom to smear there)
    mass = k * (np.trapezoid(rho, grid) + edge)
    first = k * np.trapezoid(rho * grid, grid)
    check(f"[{name}] (7) nonzero mass K mu_K = d = {d}", abs(mass - d) < 0.01 * d, f"{mass:.4f}")
    check(f"[{name}] first moment = E tr HH^T = m n L1 / K^2", abs(first - scale) < 0.01 * scale,
          f"{first:.5f} vs {scale:.5f}")
    # pointwise against PR #297's density
    nz = ev[ev > 1e-10 * top]                             # nonzero eigenvalues
    xs = np.quantile(nz, [0.1, 0.3, 0.5, 0.7, 0.9])
    eng = _density(law.law, xs / scale) / scale       # engine density of nonzero eigenvalues per unit x_H, total mass d
    ours = k * density_k(xs, r, c, lam, k)
    check(f"[{name}] four-scalar density == PR #297 `_density` (rel 1e-6)", np.allclose(eng, ours, rtol=1e-6),
          f"max rel {np.max(np.abs(eng / ours - 1)):.2e}")
    # against Monte Carlo CDF at quantiles
    cdf = np.array([(k * np.trapezoid(rho[grid <= q], grid[grid <= q]) + k * edge) / d for q in xs])
    emp = np.array([np.mean(nz <= q) for q in xs])
    check(f"[{name}] CDF at MC quantiles within 0.02", np.abs(cdf - emp).max() < 0.02, f"{np.round(cdf - emp, 4)}")

# flat cubic (9): z w = (1 + w)(alpha + w)(beta + w)
for (m, n, k) in [(60, 60, 60), (30, 90, 45)]:
    al, be = m / k, n / k
    z = 1.3 + 0.2j
    a, b, u, w = solve(z, np.ones(m), np.ones(n), np.ones(k), k)
    res = abs(z * w - (1 + w) * (al + w) * (be + w)) / abs(z * w)
    check(f"(9) cubic residual at {m},{n},{k}", res < 1e-10, f"{res:.1e}")

# (13) use spike: flat alpha = beta = 1, one use eigenvalue theta
for theta in (2.0, 6.0):
    k = m = n = 400
    lam = np.ones(k)
    lam[0] = theta
    tops = [np.linalg.svd(rng.standard_normal((m, k)) * np.sqrt(lam) @ rng.standard_normal((k, n)) / k,
                          compute_uv=False)[0] ** 2 for _ in range(20)]
    pred = theta ** 3 / (theta - 1) ** 2 if theta > 3 else 27 / 4
    check(f"(13) top eigenvalue at theta={theta}: {'outlier' if theta > 3 else 'bulk edge 27/4'} {pred:.4f}",
          abs(np.mean(tops) - pred) < 0.05 * pred, f"MC {np.mean(tops):.4f} ± {np.std(tops) / np.sqrt(20):.4f}")
    if theta > 3:
        law = singular_law(Separable(Profile.of(np.ones(m)), Profile.of(np.ones(n)), Profile.of(lam)))
        x = law.nodes * m * n * lam.sum() / k ** 2
        bump = law.weights[x > 27 / 4 * 1.05]
        print(f"   PR #297 equivalent: mass above the bulk {bump.sum():.4f} (one outlier: 1), its mean location "
              f"{(bump @ x[x > 27 / 4 * 1.05]) / max(bump.sum(), 1e-300):.4f} vs MC {np.mean(tops):.4f}")

# (1)-(2) Frobenius fluctuation and (17)-(18) degree-2 Wick moment, profiles
r, c, lam = np.array([0.3, 0.3, 1.0, 2.4]), np.array([1.5, 0.5, 1.0]), np.array([2.0, 0.5, 0.5])
m, n, k = 4, 3, 3
R1, R2, C1, C2, L1, L2 = r.sum(), (r ** 2).sum(), c.sum(), (c ** 2).sum(), lam.sum(), (lam ** 2).sum()
reps = 400_000
z1 = rng.standard_normal((reps, m, k))
z2 = rng.standard_normal((reps, n, k))
g = (np.sqrt(r)[:, None] * z1 * np.sqrt(lam)) @ np.swapaxes(np.sqrt(c)[:, None] * z2, 1, 2)
T = (g ** 2).sum((1, 2))
var = 2 * (R2 * C1 ** 2 + R1 ** 2 * C2) * L2 + 2 * R2 * C2 * (L1 ** 2 + L2)
se_var = np.std((T - T.mean()) ** 2) / np.sqrt(reps)
check("(1) Var ||G0||_F^2", abs(T.var() - var) < 4 * se_var, f"MC {T.var():.3f} ± {se_var:.3f} vs {var:.3f}")
wrong = 2 * (R2 * C1 ** 2 + R1 ** 2 * C2) * L2 + 2 * R2 * C2 * L1 ** 2
check("(1) control (drop the L2 in the last term) fails", abs(T.var() - wrong) > 4 * se_var, f"{wrong:.3f}")
w2 = np.einsum("bij,bkj,bkl,bil->b", g, g, g, g) / k ** 4
pred = (R1 ** 2 * C1 ** 2 * L2 + R1 ** 2 * C2 * L1 ** 2 + R2 * C1 ** 2 * L1 ** 2 + R2 * C1 ** 2 * L2 + R1 ** 2 * C2 * L2
        + R2 * C2 * L1 ** 2 + 3 * R2 * C2 * L2) / k ** 4
free = (R1 ** 2 * C1 ** 2 * L2 + R1 ** 2 * C2 * L1 ** 2 + R2 * C1 ** 2 * L1 ** 2) / k ** 4
se = w2.std() / np.sqrt(reps)
check("(17) E tr W^2 exact", abs(w2.mean() - pred) < 4 * se, f"MC {w2.mean():.5f} ± {se:.5f} vs {pred:.5f}")
check("(17) control: the free (tree) part alone fails", abs(w2.mean() - free) > 4 * se, f"{free:.5f}")
N = 6
g = rng.standard_normal((reps, N, N)) @ rng.standard_normal((reps, N, N))
w2 = np.einsum("bij,bkj,bkl,bil->b", g, g, g, g) / N ** 4
check("(18) flat m=n=K=6: E tr W^2 = 3N + 3 + 3/N", abs(w2.mean() - (3 * N + 3 + 3 / N)) < 4 * w2.std() / np.sqrt(reps),
      f"{w2.mean():.4f} vs {3 * N + 3 + 3 / N:.4f}")
print("FAILS:", fails)
