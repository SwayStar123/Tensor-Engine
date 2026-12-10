"""Referee misc checks for T4a. (a) Example 5.1: sqrt(n) P_n|D|^2 vs 4 phi(0)|xi| (mean 4 phi(0) sqrt(2/pi) = 1.2732),
and the mean of D'_i given theta (2Phi(theta c) - 1, the answer writes 2(2Phi - 1)). (b) Cor B.3's centring shift
f1_lim(eps) - f1_lim(0) for small eps in §6's model: O(eps) (odd cancellation), so sqrt(n) eps_n -> 0 suffices for the
mean. (c) (P1) for SiLU: P(|rho| < s) ~ s (B = 1) and ~ s^2 (B = 2), so |rho|^{-1} has moments only below B.
Seeds fixed."""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(11)
# (a)
for n in [10_000, 100_000]:
    vals, dmean = [], []
    for r in range(400):
        a, u = rng.standard_normal(n), rng.standard_normal(n)
        th = u.mean()
        D2 = (np.sign(a + th) - np.sign(a)) ** 2
        vals.append(np.sqrt(n) * D2.mean())
        b = rng.standard_normal(n)
        dmean.append(((np.sign(b + th * 0.7) - np.sign(b)).mean(), 2 * norm.cdf(th * 0.7) - 1))
    dmean = np.array(dmean)
    print(f"(a) n={n}: E sqrt(n)P_n|D|^2 = {np.mean(vals):.4f} (se {np.std(vals) / 20:.4f}; theory 1.2732); "
          f"D' mean / (2Phi(theta c)-1) regression slope = "
          f"{np.polyfit(dmean[:, 1], dmean[:, 0], 1)[0]:.3f} (answer's formula implies 2)")
# (b)
from if_quad import F, TH0
f0 = F(TH0, 0.0)
for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]:
    d = F(TH0, eps) - f0
    print(f"(b) eps={eps:.0e}: f1_lim(eps) - f1_lim(0) = {d:+.3e}, ratio to eps = {d / eps:+.4f}")
# (c)
silu_p = lambda h: 1 / (1 + np.exp(-h)) * (1 + h * (1 - 1 / (1 + np.exp(-h))))
h = rng.standard_normal((2_000_000, 2)) @ np.linalg.cholesky(np.array([[1, .5], [.5, 1]])).T
r1 = np.abs(silu_p(h[:, 0]))
r2 = np.hypot(silu_p(h[:, 0]), 0.5 * silu_p(h[:, 1]))
for s in [1e-1, 1e-2, 1e-3]:
    print(f"(c) s={s:.0e}: P(|rho|<s) B=1 {np.mean(r1 < s):.2e}, B=2 {np.mean(r2 < s):.2e}")
