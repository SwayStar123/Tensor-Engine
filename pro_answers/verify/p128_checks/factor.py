"""Section 7.1 / 12.2: what conditioning on the key and gate factors buys. Deeper-block law C = 0.5 I + 0.5 J (one
factor per channel). The conditional estimator (exact transfer inside, factors outside) has per-sample variance
Var_h(E[f | h]); plain MC has Var(f). Nested MC: M outer factor draws (8 key channels, beta, decay: 10 for GDN), N inner
heads (queries, values, residual noise, conv taps). With the engine's conv the inner transfer is no longer exact."""
import numpy as np
from common import D, P, W, check, summary, silu, sigmoid, decay_map, l2, conv, scan, rms

rng = np.random.default_rng(28010)
T, M, N = 32, 300, 4000
rho = 0.5


def corr_paths(m, ch, h=None):
    h = rng.standard_normal((m, 1, ch)) if h is None else np.broadcast_to(h, (m, 1, ch))
    return np.sqrt(rho) * h + np.sqrt(1 - rho) * rng.standard_normal((m, T, ch))


for taps in ("none", "random"):
    tp = lambda m, ch: None if taps == "none" else rng.standard_normal((m, ch, W)) / 2
    stats = []
    for _ in range(M):
        hk, hb, ha = rng.standard_normal((1, 1, D)), rng.standard_normal((1, 1, 1)), rng.standard_normal((1, 1, 1))
        k = l2(silu(conv(corr_paths(N, D, hk), tp(N, D))))
        q = l2(silu(conv(corr_paths(N, D), tp(N, D))))
        v = silu(conv(corr_paths(N, P), tp(N, P)))
        beta = sigmoid(corr_paths(N, 1, hb)[..., 0])
        alpha = decay_map(corr_paths(N, 1, ha)[..., 0])
        o = scan(q, k, v, beta, alpha)
        y = rms(o)
        f = np.stack([(o[:, -1] ** 2).mean(-1), (o[:, -1] * o[:, 0]).mean(-1), (y[:, -1] * y[:, -2]).mean(-1)], 1)
        stats.append((f.mean(0), f.var(0)))
    means = np.array([s[0] for s in stats])
    within = np.array([s[1] for s in stats]).mean(0)
    between = means.var(0) - within / N
    total = between + within
    for i, name in enumerate(("o_31.o_31/p", "o_31.o_0/p", "y_31.y_30/p")):
        print(f"taps={taps} {name}: mean {means[:, i].mean():.5f}, Var total {total[i]:.3e}, Var_h E[f|h] {between[i]:.3e}"
              f" ({between[i] / total[i]:.1%} of total: variance reduction x{total[i] / max(between[i], 1e-300):.1f})")
    check(f"taps={taps}: factor conditioning leaves a fraction of the variance (reported)", True,
          ", ".join(f"{between[i] / total[i]:.1%}" for i in range(3)))
summary()
