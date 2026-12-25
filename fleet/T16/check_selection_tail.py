"""F200-T16 check: which constants of `assumptions.LIMITING_MEMBER_TAIL` the router's logit law at init determines.

numpy only: `python fleet/T16/check_selection_tail.py`. Exits non-zero on a failed check.
A  The per-step count's law under i.i.d. logits is Binomial(P, k/N) for any continuous logit law (no constant moves).
B  Given (delta, eta) the least c is computed: Chernoff's 2/delta^2, the KL rate, and the exact binomial inversion.
C  A frozen router's exposure imbalance Var p_e = |H_e|_F^2 / (2 d) is computed from the Gaussian logit law.
D  Negative control: Laplace logits change that constant (the Gaussian one misses, the Laplace one fits).
"""
import math
import sys

import numpy as np

DELTA, ETA = 0.5, 0.01      # `assumptions.TAIL_SHORTFALL`, `TAIL_CHANCE`
rng = np.random.default_rng(0)
failed = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        failed.append(name)


def binom_below(P, p, m):
    """P(Binomial(P, p) < m), exact."""
    js = np.arange(0, min(int(math.ceil(m)), P + 1))
    logs = [math.lgamma(P + 1) - math.lgamma(j + 1) - math.lgamma(P - j + 1) + j * math.log(p)
            + (P - j) * math.log1p(-p) for j in js]
    return float(np.exp(logs).sum())


def selected(logits, k):
    """Top-k indicator over the last axis."""
    top = np.argpartition(-logits, k - 1, axis=-1)[..., :k]
    out = np.zeros(logits.shape, dtype=bool)
    np.put_along_axis(out, top, True, axis=-1)
    return out


# ----- A: the count law is distribution-free under exchangeable logits ---------------------------------------------
N, k, P, T = 8, 2, 96, 20000
c = P * k / N
exact = binom_below(P, k / N, (1 - DELTA) * c)
draws = {"gaussian": rng.standard_normal, "laplace": lambda s: rng.laplace(size=s),
         "cauchy": rng.standard_cauchy}
for law, draw in draws.items():
    counts = selected(draw((T, P, N)), k).sum(axis=1)
    rate = (counts < (1 - DELTA) * c).mean()
    se = math.sqrt(exact / (T * N))
    check(f"A count tail, {law} logits", abs(rate - exact) < 4 * se,
          f"P(count < (1-delta)c) = {rate:.3e}, Binomial({P}, {k}/{N}) = {exact:.3e} (se {se:.1e})")

# ----- B: the least c at (delta, eta): stated Chernoff gain, KL gain, exact ---------------------------------------
N, k, T = 8, 1, 1000        # tests/test_routing.py's tied router at top 1
union = math.log(N * T / ETA)
chernoff = 2 / DELTA ** 2
kl = 1 / (DELTA + (1 - DELTA) * math.log(1 - DELTA))
P = k
while N * T * binom_below(P, k / N, (1 - DELTA) * P * k / N) > ETA or any(
        N * T * binom_below(Q, k / N, (1 - DELTA) * Q * k / N) > ETA for Q in range(P, P + 4 * N)):
    P += 1
least = P * k / N
print(f"      B gains at delta = {DELTA}: Chernoff {chernoff:.3f}, KL {kl:.3f}; least c at N T / eta = "
      f"{N * T / ETA:.0e}: Chernoff {chernoff * union:.1f}, KL {kl * union:.1f}, exact binomial {least:.1f}")
check("B ordering", least <= kl * union <= chernoff * union, "exact <= KL bound <= stated Chernoff bound")
check("B KL is a bound", all(binom_below(Q, k / N, (1 - DELTA) * Q * k / N) <= math.exp(-Q * k / N / kl)
                             for Q in range(8, 2000, 8)), "P(count < (1-delta)c) <= exp(-c / gain_KL) on a grid")


# ----- C / D: a frozen router's exposure imbalance, the constant the logit law does set ---------------------------
def score_matrix(draw, score, N, k, n=4_000_000):
    """H_e = E[1{e in top k} S(s)] for member e = 0, by Monte Carlo integration over i.i.d. logits; ``score(s)``
    returns the (n, N, N) matrix whose pairing with a covariance / scale perturbation gives the first-order change."""
    H = np.zeros((N, N))
    for _ in range(n // 200_000):
        s = draw((200_000, N))
        f = selected(s, k)[:, 0]
        H += score(s[f]).sum(axis=0)
    return H / n


def gaussian_score(s):      # Price / Stein: d E f / d Sigma = E[f (g g^T - I)] / 2
    return s[:, :, None] * s[:, None, :] - np.eye(s.shape[1])


def laplace_scale_score(s):     # d E f / d ln sigma_a = E[f (|s_a| - 1)], diagonal only
    return np.eye(s.shape[1]) * (np.abs(s) - 1)[:, None, :]


def imbalance(logits_given_router, N, k, routers=3000, positions=4000):
    """Var over routers of member 0's selection probability, the positions' binomial noise removed."""
    p = np.array([selected(logits_given_router(positions), k)[:, 0].mean() for _ in range(routers)])
    noise = (k / N) * (1 - k / N) / positions
    return p.var() - noise, p.var() * math.sqrt(2 / routers)


N, d = 8, 64
for k in (1, 2):
    H = score_matrix(rng.standard_normal, gaussian_score, N, k)
    full = (H ** 2).sum() / (2 * d)             # W W^T - I: diagonal variance 2/d, off-diagonal 1/d
    scale_only = (np.diag(H) ** 2).sum() / (2 * d)

    def linear_router(n):
        W = rng.standard_normal((N, d)) / math.sqrt(d)
        return rng.standard_normal((n, d)) @ W.T

    measured, se = imbalance(linear_router, N, k)
    kappa = N / k * math.sqrt(full * d)
    check(f"C Gaussian router, k = {k}", abs(measured - full) < 0.1 * full + 3 * se,
          f"Var p_e = {measured:.3e} (se {se:.1e}), computed |H|^2/(2d) = {full:.3e}; "
          f"relative exposure sd = {kappa:.3f} / sqrt(d)")

    def laplace_scales(n):
        sigma = np.sqrt(rng.chisquare(d, N) / d)
        return rng.laplace(size=(n, N)) * sigma

    measured, se = imbalance(laplace_scales, N, k)
    L = score_matrix(lambda s: rng.laplace(size=s), laplace_scale_score, N, k)
    own = (np.diag(L) ** 2).sum() / (2 * d)
    check(f"D control fits its own law, k = {k}", abs(measured - own) < 0.1 * own + 3 * se,
          f"Laplace logits: Var p_e = {measured:.3e} (se {se:.1e}), Laplace-computed {own:.3e}")
    check(f"D control refutes the Gaussian constant, k = {k}", abs(measured - scale_only) > 0.2 * scale_only + 3 * se,
          f"Gaussian-computed (same scale law) {scale_only:.3e} vs measured {measured:.3e}")

print("FAILED: " + ", ".join(failed) if failed else "all checks passed")
sys.exit(bool(failed))
