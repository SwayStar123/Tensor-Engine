"""Correction (2): square G (n x n, i.i.d. N(0,1), R = A = I), F_p(G) = U S^p V^T.
Stein gives E[D] = E[F^T G], so E tr D_Stein = E Sum s^(p+1) (finite for p > -2).
The a.e. divergence tr D_ae = Sum_k [p s_k^(p-1) + Sum_{j!=k} (s_k^(p+1) - s_j^(p+1)) / (s_k^2 - s_j^2)].
gap(eps) = E tr F^T G - E[tr D_ae with its singular term p s_min^(p-1) cut at s_min > eps] (polar: no singular term,
so gap = E tr F^T G - E tr D_ae at every eps).
 * finite jump 2 v v^T delta (P123 referee / prompt):   gap(eps) -> c_n (constant)
 * answer (31), finite part:                            gap(eps) = c_n eps^p + o(1)  (diverges for p < 0)
c_n = sqrt2 Gamma((n+1)/2) / Gamma(n/2) = density of s_min at 0 (answer (32)).
Part 2: the numerator. Regularised maps F_e = U f_e(S) V^T, f_e(s) = s / sqrt(s^2 + e^2) * (s^2 + e^2)^(p/2):
eps * E tr D_e^2 for polar -> (3 pi / 8) E delta_Sigma = 3 pi c_n / 16 (answer (42) with Q = I); for p < 0 E tr D_e^2 ~ e^(2p - 1)."""
import math
import numpy as np

rng = np.random.default_rng(124)
FAILS = 0


def check(name, ok, msg):
    global FAILS
    FAILS += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg)


def c_n(n):
    return math.sqrt(2) * math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2))


def draws(n, total, chunk=200000):
    left = total
    while left > 0:
        k = min(chunk, left)
        left -= k
        if n == 1:
            yield np.abs(rng.standard_normal((k, 1)))
        else:
            yield np.linalg.svd(rng.standard_normal((k, n, n)), compute_uv=False)


def ae_terms(s, p):
    """per-draw tr D_ae split: singular part p s_min^(p-1), the rest."""
    n = s.shape[1]
    sk, sj = s[:, :, None], s[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (sk ** (p + 1) - sj ** (p + 1)) / (sk ** 2 - sj ** 2)
    dd[:, np.arange(n), np.arange(n)] = 0.0
    regular = dd.sum((1, 2)) + p * (s[:, :-1] ** (p - 1)).sum(1)
    return p * s[:, -1] ** (p - 1), regular


EPS = [0.2, 0.1, 0.05, 0.025]
print("== part 1: E tr F^T G - E[tr D_ae, singular term cut at s_min > eps] vs c_n eps^p (finite part) and c_n (finite jump)")
for n, N in [(1, 4_000_000), (2, 4_000_000), (4, 2_000_000), (8, 800_000)]:
    for p in [0.0, -0.25, -0.5]:
        stein, acc = [], {e: [] for e in EPS}
        for s in draws(n, N):
            stein.append((s ** (p + 1)).sum(1))
            sing, reg = ae_terms(s, p)
            for e in EPS:
                acc[e].append(reg + np.where(s[:, -1] > e, sing, 0.0))
        stein = np.concatenate(stein)
        cn = c_n(n)
        rows = []
        for e in EPS:
            diff = stein - np.concatenate(acc[e])
            gap, se = diff.mean(), diff.std() / math.sqrt(N)
            rows.append((e, gap, se))
            print(f"  n={n} p={p:+.2f} eps={e:<6} gap={gap:9.4f} +- {se:.4f}   c_n eps^p={cn * e ** p:9.4f}   "
                  f"gap - c_n eps^p={gap - cn * e ** p:+.4f}   gap/c_n={gap / cn:.4f}")
        e, gap, se = rows[-1]
        # finite part: residual gap - c_n eps^p small (O(eps^(p+1)) ~ a few % of c_n) at the smallest eps
        resid = gap - cn * e ** p
        check(f"finite-part n={n} p={p}", abs(resid) < 0.05 * cn + 4 * se,
              f"gap - c_n eps^p = {resid:+.4f} (c_n = {cn:.4f}) at eps = {e}")
        if p < 0:
            # control: the finite-jump model predicts gap = c_n at every eps
            z = (gap - cn) / se
            check(f"jump-model control fires n={n} p={p}", abs(z) > 20,
                  f"gap {gap:.4f} vs c_n {cn:.4f}: z = {z:.1f}; growth gap(eps)/gap(4 eps) = "
                  f"{rows[-1][1] / rows[1][1]:.3f} (eps^p ratio {(EPS[-1] / EPS[1]) ** p:.3f})")
        else:
            z = (gap - cn) / se
            check(f"polar jump mass n={n}", abs(gap - cn) < 0.03 * cn + 4 * se, f"gap {gap:.4f} vs c_n {cn:.4f} (z = {z:.1f})")

print("== part 1b: the a.e. divergence alone (no truncation) has no finite mean for p < 0: its singular part")
for n in [2, 4]:
    for p in [-0.25, -0.5]:
        means = []
        for e in [1e-1, 1e-2, 1e-3]:
            v = []
            for s in draws(n, 1_000_000):
                sing, _ = ae_terms(s, p)
                v.append(np.where(s[:, -1] > e, sing, 0.0))
            means.append(np.concatenate(v).mean())
        print(f"  n={n} p={p}: E[p s_min^(p-1) 1{{s_min>eps}}] at eps = 1e-1, 1e-2, 1e-3: "
              + ", ".join(f"{m:.3f}" for m in means))
        check(f"a.e. mean diverges n={n} p={p}", means[2] < means[1] < means[0] and means[2] < 3 * means[0],
              "decreasing without bound (~ -c_n eps^p)")

print("== part 2: numerator. regularised f_e(s) = s (s^2 + e^2)^((p-1)/2): e^(1-2p) E tr D_e^2")


def reg_divergence_sq(s, p, e):
    f = s * (s ** 2 + e ** 2) ** ((p - 1) / 2)
    df = (s ** 2 + e ** 2) ** ((p - 1) / 2) + (p - 1) * s ** 2 * (s ** 2 + e ** 2) ** ((p - 3) / 2)
    n = s.shape[1]
    sk, sj = s[:, :, None], s[:, None, :]
    fk, fj = f[:, :, None], f[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (sk * fk - sj * fj) / (sk ** 2 - sj ** 2)
    dd[:, np.arange(n), np.arange(n)] = 0.0
    c = df + dd.sum(2)
    return (c ** 2).sum(1)


for n, N in [(1, 4_000_000), (2, 2_000_000), (4, 1_000_000)]:
    for p in [0.0, -0.5]:
        vals = []
        for e in [0.04, 0.02, 0.01]:
            acc = [reg_divergence_sq(s, p, e) for s in draws(n, N)]
            x = np.concatenate(acc)
            vals.append((e, x.mean() * e ** (1 - 2 * p), x.std() / math.sqrt(N) * e ** (1 - 2 * p)))
        line = ", ".join(f"e={e}: {v:.4f}+-{se:.4f}" for e, v, se in vals)
        if p == 0.0:
            pred = 3 * math.pi * c_n(n) / 16
            print(f"  n={n} polar: e E tr D_e^2: {line}   (3 pi/16) c_n = {pred:.4f}")
            rich = 2 * vals[-1][1] - vals[-2][1]
            se = math.hypot(2 * vals[-1][2], vals[-2][2])
            check(f"(42) polar n={n}", abs(rich - pred) < 0.03 * pred + 4 * se,
                  f"Richardson e -> 0: {rich:.4f} +- {se:.4f} vs {pred:.4f}")
        else:
            print(f"  n={n} p={p}: e^(1-2p) E tr D_e^2: {line}  (stable => E tr D_e^2 ~ e^(2p-1), diverges)")
            check(f"numerator rate n={n} p={p}", abs(vals[-1][1] / vals[0][1] - 1) < 0.25, "scaled values stable")
print(f"FAILS: {FAILS}")
