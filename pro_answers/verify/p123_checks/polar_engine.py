"""The square polar map's Stein boundary term in the engine's gradient law (G = Delta X^T, flat, m = n <= K): the
distributional divergence is D_ae + 2 v_n v_n^T delta(s_n) (the polar factor flips u_n v_n^T as det G changes sign).
By Stein given X (rows of G ~ N(0, A), A = X X^T): E[D | X] = A^-1 E[G^T F | X] exactly (weak derivative). Compare
E X^T D_ae X (what `equivalents.divergence` targets) with E X^T A^-1 G^T F X, and the mean-only coherence ratio of each;
rectangular m = n + 1 is the control (no boundary term)."""
import math
import numpy as np

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


rng = np.random.default_rng(51)
# iid square: the gap E||G||_* - E tr D_ae equals the density of s_min at 0 (two-sided signed density x 2)
for n, reps in ((2, 400_000), (4, 200_000), (8, 60_000)):
    g = rng.standard_normal((reps, n, n))
    s = np.linalg.svd(g, compute_uv=False)
    trd = (1 / (s[:, :, None] + s[:, None, :])).sum((1, 2)) - (1 / (2 * s)).sum(1)
    gap = s.sum(1) - trd
    eps = 0.02 / math.sqrt(n)
    dens = (s[:, -1] < eps).mean() / eps
    se_d = math.sqrt((s[:, -1] < eps).sum()) / reps / eps
    check(f"iid {n}x{n}: gap = density of s_min at 0 (surface term 2 v v^T delta)",
          abs(gap.mean() - dens) < 4 * math.hypot(gap.std() / math.sqrt(reps), se_d),
          f"gap {gap.mean():.4f} ± {gap.std() / math.sqrt(reps):.4f}, f_smin(0) ~ {dens:.4f} ± {se_d:.4f}, sqrt(n) {math.sqrt(n):.3f}")


def polar_parts(g):
    u, s, vt = np.linalg.svd(g, full_matrices=True)
    m, n = g.shape
    r = min(m, n)
    dj = np.zeros(n)
    for j in range(r):
        dj[j] = (m - r) / s[j] + sum(1 / (s[i] + s[j]) for i in range(r) if i != j)
    dj[r:] = (1 / s[:r]).sum()
    return vt.T @ np.diag(dj) @ vt, u[:, :r] @ vt[:r]


for (m, n, k, reps) in [(8, 8, 8, 40000), (16, 16, 16, 15000), (8, 8, 32, 20000), (9, 8, 8, 40000), (17, 16, 16, 15000)]:
    ae, tru, ae_s, tru_s = np.zeros((k, k)), np.zeros((k, k)), [], []
    for _ in range(reps):
        x, dl = rng.standard_normal((n, k)), rng.standard_normal((m, k))
        g = dl @ x.T
        d, f = polar_parts(g)
        a = x @ x.T
        h1 = x.T @ d @ x
        h2 = x.T @ np.linalg.solve(a, g.T @ f) @ x
        ae += h1
        tru += h2
        ae_s.append(np.trace(h1))
        tru_s.append(np.trace(h2))
    ae, tru = ae / reps, tru / reps
    se = math.hypot(np.std(ae_s), np.std(tru_s)) / math.sqrt(reps)
    gap = np.trace(tru) - np.trace(ae)
    ratio = lambda s_: k * np.trace(s_ @ s_) / np.trace(s_) ** 2
    square = m == n
    check(("square: boundary term present" if square else "rectangular control: none") + f" at {m},{n},{k}",
          (gap > 6 * se) if square else abs(gap) < 4 * se,
          f"tr E X^T D_ae X = {np.trace(ae):.4f}, Stein-exact {np.trace(tru):.4f}, gap {gap:+.4f} ± {se:.4f} "
          f"({100 * gap / np.trace(tru):+.2f}%); mean-only ratio a.e. {ratio(ae):.4f} vs exact {ratio(tru):.4f}")
print("FAILS:", fails)
