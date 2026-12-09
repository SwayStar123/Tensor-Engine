"""Thm 3.1 illustration: Theta_n(u) = (1/n) sum_i (W y(u))_i^4 with y(u) = sign(u . x_i), x_i iid N(0, I_2),
W iid N(0, 1/n). Limit F(u) = 3 for every u. Sweeps ALL sign patterns realised by u on the circle (2n of them)
and reports sup_u |Theta_n(u) - 3|; contrast: one adversarial sign vector d = sign(W[0, :]) (not a pattern)."""
import numpy as np

rng = np.random.default_rng(0)
for n in [500, 2000, 8000]:
    x = rng.standard_normal((n, 2))
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    ang = np.mod(np.arctan2(x[:, 1], x[:, 0]) + np.pi / 2, 2 * np.pi)   # u . x_i changes sign at ang_i and ang_i + pi
    events = np.concatenate([np.stack([ang, np.arange(n)], 1), np.stack([np.mod(ang + np.pi, 2 * np.pi), np.arange(n)], 1)])
    events = events[np.argsort(events[:, 0])]
    u0 = np.array([1.0, 0.0])
    y = np.sign(x @ u0)
    z = W @ y
    sup = abs(np.mean(z ** 4) - 3)
    for _, j in events:                    # sweep the circle: each crossing flips one coordinate
        j = int(j)
        z -= 2 * y[j] * W[:, j]
        y[j] = -y[j]
        sup = max(sup, abs(np.mean(z ** 4) - 3))
    d = np.sign(W[0, :])
    adv = np.mean((W @ d) ** 4)
    print(f"n={n:5d}  sup over all {2 * n} patterns |Theta_n - 3| = {sup:.3f}   adversarial sign vector: mean z^4 = {adv:.1f}")
