"""Referee: (Col) of Prop 4.2 for SiLU forward columns, B = 2, direction u = (1,-1)/sqrt2. h1, h2 iid N(0,1)
(pre-activations of two samples at a hidden layer, decorrelated). Under (Col), P(|<u, sigma>| <= t)/t is bounded;
for SiLU it grows like log(1/t) (critical point (g*, g*) on the zero set). Monte Carlo, 1e8 pairs, plus the
predicted log slope 4 p_delta(0) p_m(g*)/|silu''(g*)| (midpoint m ~ N(0,1/2), delta = h1-h2 ~ N(0,2))."""
import numpy as np
from scipy import optimize, stats
sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
d1 = lambda x: sig(x) * (1 + x * (1 - sig(x)))
g = optimize.brentq(d1, -2, -1)
d2g = (d1(g + 1e-6) - d1(g - 1e-6)) / 2e-6
pred = 4 * stats.norm.pdf(0, scale=np.sqrt(2)) * stats.norm.pdf(g, scale=np.sqrt(0.5)) / abs(d2g)
ts = np.array([1e-1, 1e-2, 1e-3, 1e-4])
cnt = np.zeros(len(ts))
rng = np.random.default_rng(5)
N = 0
for _ in range(10):
    h = rng.standard_normal((2, 10_000_000))
    d = np.abs(silu(h[0]) - silu(h[1])) / np.sqrt(2)
    cnt += [(d <= t).sum() for t in ts]
    N += h.shape[1]
P = cnt / N
for t, p, c in zip(ts, P, cnt):
    print(f"t={t:.0e}: P/t = {p / t:.4f} (count {int(c)})")
print("increase of P/t per ln(10):", np.round(np.diff(P / ts) / np.log(10), 4), " predicted log slope (u-scaled):", round(pred * np.sqrt(2), 4))
