"""Sol (6): exact response to a prescribed mean history, fed the replica-mean history of actual Adam on H=1.
Compares with measured E[U_s], with the fixed-signal F at the current mean, and with a 'frozen-history' control."""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(4)


def resp_history(rhist, p, q):
    """rhist[k] = standardized mean k steps in the past (k=0 current); finite bias-corrected weights."""
    s = len(rhist)
    k = np.arange(s)
    a = (1 - p) * p ** k / (1 - p ** s)
    b = (1 - q) * q ** k / (1 - q ** s)

    def f(t):
        den = 1 + 2 * t * b
        return np.exp(-0.5 * np.sum(np.log(den)) - np.sum(t * b * rhist ** 2 / den)) * np.sum(a * rhist / den) / np.sqrt(np.pi * t)
    return integrate.quad(lambda u: f(np.exp(u)) * np.exp(u), -40, 40, limit=400)[0]


for p, q, x0, sig, eta in [(0.9, 0.999, 3.0, 1.0, 0.01), (0.9, 0.99, 3.0, 1.0, 0.02)]:
    reps = 20000
    x = np.full(reps, x0)
    m = np.zeros(reps)
    v = np.zeros(reps)
    mus = []
    for s in range(1, 301):
        mu = x.copy()
        mus.append(mu.mean() / sig)
        g = mu + sig * rng.standard_normal(reps)
        m = p * m + (1 - p) * g
        v = q * v + (1 - q) * g * g
        U = (m / (1 - p ** s)) / np.sqrt(v / (1 - q ** s))
        if s in (30, 100, 300):
            hist = np.array(mus[::-1])
            print(f"p={p} q={q} s={s}: E[U]={U.mean():.4f}  Sol(6) with mean history={resp_history(hist, p, q):.4f}"
                  f"  fixed-signal F(current)={resp_history(np.full(s, hist[0]), p, q):.4f}")
        x = x - eta * U
