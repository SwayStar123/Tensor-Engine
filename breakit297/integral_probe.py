"""equivalents._integral ignores quad_vec's error estimate: probe gaussian_root / tilted against closed forms at extreme counts."""
import math
import numpy as np
from scipy.special import gammaln
from tensor_engine.equivalents import Profile, gaussian_root, tilted

for k in (1, 2, 10, 1e3, 1e5, 1e7, 1e9):
    exact = math.sqrt(2) * math.exp(gammaln((k + 1) / 2) - gammaln(k / 2))
    got = gaussian_root(Profile(np.ones(1), np.full(1, float(k))))
    # E[1 / Q] for Q ~ chi2_k is 1 / (k - 2) for k > 2
    inv = tilted(Profile(np.ones(1), np.full(1, float(k))), 1.0)[0] if k > 2 else float("nan")
    print(f"K={k:g}: E sqrt(chi2) rel err {got / exact - 1:+.2e}; E 1/chi2 rel err {inv * (k - 2) - 1 if k > 2 else float('nan'):+.2e}")
# spread profile: one heavy class plus 1e6 tiny ones
p = Profile(np.array([1e-9, 1.0]), np.array([1e6, 1.0]))
print("mixed profile E sqrt:", gaussian_root(p))
rng = np.random.default_rng(0)
mc = np.mean(np.sqrt(1e-9 * rng.chisquare(1e6, 200000) + rng.standard_normal(200000) ** 2))
print("MC:", mc)
