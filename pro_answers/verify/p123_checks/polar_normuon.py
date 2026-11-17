"""Answer §4: polar divergence (4.1) and the square rank-loss boundary term (Stein with the a.e. divergence fails for a
square polar map), first-step Shampoo = polar (4.2), and NorMuon's nonsymmetric divergence (4.3)-(4.4) with its size on
typical draws."""
import math
import numpy as np
import ns

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def polar(g):
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    return u @ vt


def polar_div(g):
    """(4.1): D = V diag(D_j) V^T for m >= n; right-null directions sum 1/s for m < n."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    r = min(m, n)
    dj = np.zeros(n)
    for j in range(r):
        dj[j] = (m - r) / s[j] + sum(1 / (s[i] + s[j]) for i in range(r) if i != j)
    dj[r:] = (1 / s[:r]).sum()
    return vt.T @ np.diag(dj) @ vt


rng = np.random.default_rng(41)
for (m, n) in [(5, 3), (3, 5), (4, 4), (6, 6)]:
    g = rng.standard_normal((m, n))
    err = np.abs(polar_div(g) - ns.divergence_fd(g, h=1e-6, fn=polar)).max()
    check(f"(4.1) polar divergence vs finite differences at {m}x{n}", err < 1e-5, f"max abs err {err:.1e}")

# Stein: E <G, F(G)> = E sum_ij dF_ij/dG_ij for G iid N(0,1) iff F is weakly differentiable. Polar: square has a jump.
print("Stein identity E||G||_* = E tr D_ae for iid Gaussian G (polar):")
for (m, n, reps) in [(1, 1, 2_000_000), (2, 2, 400_000), (3, 3, 300_000), (4, 4, 200_000), (8, 8, 50_000),
                     (16, 16, 20_000), (3, 2, 300_000), (5, 4, 200_000), (9, 8, 50_000)]:
    g = rng.standard_normal((reps, m, n))
    s = np.linalg.svd(g, compute_uv=False)
    nuc = s.sum(1)
    r = min(m, n)
    # tr D = sum_j [(m-n)/s_j + sum_{i != j} 1/(s_i+s_j)] for m >= n (symmetric in m, n)
    trd = abs(m - n) * (1 / s).sum(1) + (1 / (s[:, :, None] + s[:, None, :])).sum((1, 2)) - (1 / (2 * s)).sum(1)
    diff = nuc - trd
    se = diff.std() / math.sqrt(reps)
    square = m == n
    rel = diff.mean() / nuc.mean()
    check(f"square polar has a Stein boundary term at {m}x{n}" if square else f"rectangular polar: no boundary term at {m}x{n}",
          (abs(diff.mean()) > 6 * se) if square else (abs(diff.mean()) < 4 * se),
          f"E||G||_* = {nuc.mean():.5f}, E tr D_ae = {trd.mean():.5f}, gap {diff.mean():+.5f} ± {se:.5f} "
          f"({100 * rel:+.2f}% of the gain)")

# (4.2) first-step two-sided Shampoo (exponents 1/4) is polar exactly
for (m, n) in [(5, 3), (4, 4)]:
    g = rng.standard_normal((m, n))
    lw, lv = np.linalg.eigh(g @ g.T)
    rw, rv = np.linalg.eigh(g.T @ g)
    lp = lv @ np.diag(np.where(lw > 1e-10, np.abs(lw), np.inf) ** -0.25) @ lv.T
    rp = rv @ np.diag(np.where(rw > 1e-10, np.abs(rw), np.inf) ** -0.25) @ rv.T
    sh = lp @ g @ rp
    check(f"(4.2) (GG^T)^-1/4 G (G^TG)^-1/4 = UV^T at {m}x{n}", np.abs(sh - polar(g)).max() < 1e-8,
          f"||U||_F^2 = {np.sum(sh ** 2):.6f} = rank {min(m, n)}")


# ---------- NorMuon: F = RowNormalize(NS5(G/||G||)) ----------
def normuon(g):
    o = ns.ns_matrix(g, eps=0.0)
    return o / np.linalg.norm(o, axis=1, keepdims=True)


g = np.array([[2.0, 1.0], [0.4, 3.0]])
d = ns.divergence_fd(g, h=1e-6, fn=normuon)
d2 = ns.divergence_fd(g, h=1e-5, fn=normuon)
check("(4.3) NorMuon D_12 - D_21 in (-0.004848, -0.004847) at G = [[2,1],[2/5,3]]",
      -0.004848 < d[0, 1] - d[1, 0] < -0.004847, f"FD (h=1e-6) {d[0, 1] - d[1, 0]:.7f}, (h=1e-5) {d2[0, 1] - d2[1, 0]:.7f}; "
      f"D = {np.round(d, 5).tolist()}")
for (m, n, k, reps) in [(4, 4, 4, 300), (8, 8, 8, 100), (16, 16, 16, 30), (16, 8, 32, 30)]:
    asym, ratios, below1 = [], [], 0
    for _ in range(reps):
        x, dl = rng.standard_normal((n, k)), rng.standard_normal((m, k))
        gg = dl @ x.T
        dd = ns.divergence_fd(gg, h=1e-6, fn=normuon)
        sk, sy = (dd - dd.T) / 2, (dd + dd.T) / 2
        asym.append(np.linalg.norm(sk) / np.linalg.norm(sy))
        H = x.T @ dd @ x
        ratios.append((np.linalg.norm((H + H.T) / 2) ** 2 - np.linalg.norm((H - H.T) / 2) ** 2) / np.linalg.norm(H) ** 2)
        below1 += k * np.trace(H @ H) < np.trace(H) ** 2
    print(f"   NorMuon {m},{n},{k}: ||skew D||/||sym D|| median {np.median(asym):.2e} max {np.max(asym):.2e}; "
          f"tr(H^2)/||H||_F^2 min {np.min(ratios):.6f}; draws with K tr H^2 < (tr H)^2: {below1}/{reps}", flush=True)

print("FAILS:", fails)
