"""Referee: pair-level crossing for a SiLU hidden-to-hidden matrix, B = 2, chi = (-1, -1): kappa(w, w') =
<rho(w), sigma(w')> = -silu'(h1) silu(h1') - silu'(h2) silu(h2'), all h iid N(0,1). (Col) fails (ref_col.py), but the
pair probability P(|kappa| <= t)/t may still be bounded, i.e. (K-a') may hold. Monte Carlo, 1e8 pairs."""
import numpy as np
sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
d1 = lambda x: sig(x) * (1 + x * (1 - sig(x)))
ts = np.array([1e-1, 1e-2, 1e-3, 1e-4])
cnt = np.zeros(len(ts))
rng = np.random.default_rng(17)
N = 0
for _ in range(10):
    h = rng.standard_normal((4, 10_000_000))
    k = np.abs(d1(h[0]) * silu(h[2]) + d1(h[1]) * silu(h[3]))
    cnt += [(k <= t).sum() for t in ts]
    N += h.shape[1]
for t, c in zip(ts, cnt):
    print(f"t={t:.0e}: P/t = {c / N / t:.4f} (count {int(c)})")
