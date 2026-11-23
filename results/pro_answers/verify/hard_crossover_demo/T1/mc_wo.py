"""MC of the declared wo law: values N(0, I) of dimension n/heads shared by `heads` query heads, causal attention
weights softmax of iid N(0, 1) logits, white cotangents; sign step; A^2 measured directly.  -> P_eff_direct.
Compared with peff.wo (ratio of expectations) and the Laplace quadrature on the realised kernel."""
import math, sys
import numpy as np
import peff

def run(S, B, n, heads, seed, m=256, rows_laplace=True):
    rng = np.random.default_rng(seed)
    dv = n // heads
    Y = np.empty((B * S, n))
    Ks = []
    mask = np.tril(np.ones((S, S), dtype=bool))
    for b in range(B):
        v = rng.standard_normal((S, dv))
        Kb = np.zeros((S, S))
        for h in range(heads):
            g = rng.standard_normal((S, S))
            a = np.where(mask, np.exp(g), 0.0)
            a /= a.sum(1, keepdims=True)
            Y[b * S:(b + 1) * S, h * dv:(h + 1) * dv] = a @ v
            Kb += a @ a.T / heads
        Ks.append(Kb)
    D = rng.standard_normal((B * S, m))
    U = np.sign(D.T @ Y)
    a2 = ((U @ Y.T) ** 2).mean()
    s = (Y ** 2).mean()
    direct = (2 / math.pi) * (n - 1) / (a2 / (n * s) - 1)
    lam = np.concatenate([np.linalg.eigvalsh(K) for K in Ks])
    exact = sum(np.trace(K) for K in Ks) / peff.expected_ratio_spectrum(lam)
    roe = sum(np.trace(K) for K in Ks) ** 2 / sum((K ** 2).sum() for K in Ks)
    return direct, exact, roe

if __name__ == "__main__":
    S = 1024
    u = np.full(50304, 1 / 50304)
    for B in (1, 4):
        for n, heads in ((64, 1), (256, 4), (1024, 4), (1024, 16)):
            out = np.array([run(S, B, n, heads, seed) for seed in range(6)])
            mean, se = out.mean(0), out.std(0, ddof=1) / math.sqrt(len(out))
            print(f"S={S} B={B} n={n} heads={heads}: direct {mean[0]:.2f} +- {se[0]:.2f} | Laplace on realised kernel {mean[1]:.2f} +- {se[1]:.2f} | "
                  f"realised (trK)^2/trK^2 {mean[2]:.2f} | peff.wo roe {peff.wo(u, B, S, patterns=heads).p_eff:.2f}", flush=True)
