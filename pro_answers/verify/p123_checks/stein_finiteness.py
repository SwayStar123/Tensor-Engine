"""When is the Stein ratio of expectations K E tr H^2 / (E tr H)^2 finite? For s -> s^p (p <= 0; polar p = 0) the
divergence carries (m - r) s^(p-1) terms, so tr H^2 ~ s_min^(2(p-1)) and the tail index of tr H^2 is nu / (2(1-p)),
nu = min(a - r + 1, b - r + 1) (answer (5.1)'s exponent): infinite iff 2(1 - p) >= nu. NS5 (bounded r D): finite iff
d_Delta > 2 (answer (2.3)-(2.6)). Executed divergences on the flat product law, Gamma = S = M = I."""
import numpy as np

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def hill(v, k=400):
    s = np.sort(v)[::-1]
    return 1.0 / np.mean(np.log(s[:k] / s[k]))


def power_div(g, p):
    """D of F = U diag(s^p) V^T, m >= n full rank (unnormalised): (m - n) s_j^(p-1) + sum_{i != j} divided terms."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=False)
    dj = np.empty(n)
    for j in range(n):
        tot = (m - n) * s[j] ** (p - 1) + p * s[j] ** (p - 1)
        for i in range(n):
            if i != j:
                tot += (s[i] ** (p + 1) - s[j] ** (p + 1)) / (s[i] ** 2 - s[j] ** 2)
        dj[j] = tot
    return vt.T @ np.diag(dj) @ vt


rng = np.random.default_rng(71)
for (m, n, k, p, reps) in [(5, 4, 40, 0.0, 150_000), (6, 4, 40, 0.0, 150_000), (8, 4, 40, 0.0, 100_000),
                           (8, 4, 40, -0.5, 100_000), (10, 4, 40, -1.0, 100_000)]:
    r = min(m, n, k)
    a, b = sorted([m, n, k])[1:]
    nu = min(a - r + 1, b - r + 1)
    vals = np.empty(reps)
    for i in range(reps):
        x, dl = rng.standard_normal((n, k)), rng.standard_normal((m, k))
        h = x.T @ power_div(dl @ x.T, p) @ x
        vals[i] = np.trace(h @ h)
    pred = nu / (2 * (1 - p))
    hh = hill(vals)
    check(f"s^{p} at {m},{n},{k}: tail index of tr H^2 = nu/(2(1-p)) = {pred:.2f} (RoE {'infinite' if pred <= 1 else 'finite'})",
          abs(hh - pred) < 0.25 * pred, f"Hill {hh:.3f}; running mean at 1e4/5e4/all: {vals[:10000].mean():.4g} "
          f"{vals[:50000].mean():.4g} {vals.mean():.4g}")
print("FAILS:", fails)
