"""Counterexample pair: the per-token table beta_v (hence every power sum b_k = sum p^k beta) does not determine the
estimand. Two target laws on the same Zipf(1.1) unigram, V = 64, with identical beta_v for every v:
 A: q(.|v) = th delta_{sigma(v)} + (1-th)/V, sigma a permutation (distinct successors: cross-token collisions ~ 1/V)
 B: q(.|v) = th delta_{y0}       + (1-th)/V  (one shared successor: K_uv = th^2 + ... for all pairs)
Evaluated by the table form (Sig = C (K - 1/V) C + C (1 - beta)), c = P p, and by brute Monte Carlo."""
import math, numpy as np
from lap import ratio_tokens
V, th = 64, 0.3
p = np.arange(1, V + 1.0) ** -1.1; p /= p.sum()
rng = np.random.default_rng(0)
sig = rng.permutation(V)
qA = np.full((V, V), (1 - th) / V); qA[np.arange(V), sig] += th
qB = np.full((V, V), (1 - th) / V); qB[:, 7] += th
for P in (1024, 65536):
    for name, q in (("A", qA), ("B", qB)):
        K = q @ q.T; beta = np.diag(K).copy(); c = P * p
        val = ratio_tokens(c[:, None] * (K - 1 / V) * c[None, :] + np.diag(c * (1 - beta)), c) / P
        cdf = np.cumsum(q, 1); r = []
        for b in range(300):
            x = rng.choice(V, P, p=p); y = (rng.random(P)[:, None] > cdf[x]).sum(1)
            N = np.zeros((V, V)); np.add.at(N, (x, y), 1); cc = N.sum(1)
            g = rng.standard_normal((16, V)); D = (g - g.mean(1, keepdims=True)) @ N.T
            r.append(((D * D * cc).sum(1) / (D * D).sum(1)).mean() / P)
        g_ = beta - 1 / V
        roe = (p ** 3 * g_).sum() / (p ** 2 * g_).sum()
        print(f"P={P} law {name}: beta_0 {beta[0]:.5f} b1 {p@beta:.5f}  table 1/P_eff {val:.5f} (P_eff {1/val:.2f})  MC {np.mean(r):.5f} +- {np.std(r, ddof=1)/math.sqrt(300):.5f}  large-P roe from b_k: P_eff {1/roe:.2f}")
