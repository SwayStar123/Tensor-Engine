"""Follow-up to the single borderline KS p (4.3, |q_s|^2): 40 independent 4e5-sample comparisons, p-value uniformity."""
import math
import numpy as np
from scipy import stats
from common import check, summary
rho = 0.62; Qtt, Qss = 1.7, 0.6; c = math.sqrt(1 - rho ** 2)
Lc = np.linalg.cholesky(np.array([[Qtt, rho * math.sqrt(Qtt * Qss)], [rho * math.sqrt(Qtt * Qss), Qss]]))
P = {"|q_t|^2": [], "q_t.q_s": [], "|q_s|^2": []}
for sd in range(40):
    r = np.random.default_rng(5000 + sd); n = 400000
    L = np.sqrt(r.chisquare(8, n)); U = r.standard_normal(n); V = r.chisquare(7, n)
    m = {"|q_t|^2": Qtt * L ** 2, "q_t.q_s": math.sqrt(Qtt * Qss) * (rho * L ** 2 + c * L * U), "|q_s|^2": Qss * ((rho * L + c * U) ** 2 + (1 - rho ** 2) * V)}
    Z = r.standard_normal((n, 8, 2)) @ Lc.T
    d = {"|q_t|^2": (Z[:, :, 0] ** 2).sum(1), "q_t.q_s": (Z[:, :, 0] * Z[:, :, 1]).sum(1), "|q_s|^2": (Z[:, :, 1] ** 2).sum(1)}
    for k in P:
        P[k].append(stats.ks_2samp(m[k], d[k]).pvalue)
for k, ps in P.items():
    u = stats.kstest(ps, "uniform")
    check(f"4.3 KS p-values for {k} uniform over 40 seeds", u.pvalue > 1e-3, f"min p {min(ps):.4f}, #p<0.01: {sum(p<0.01 for p in ps)}, uniformity KS p={u.pvalue:.3f}")
summary()
