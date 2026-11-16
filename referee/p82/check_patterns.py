"""Target 1 by its degenerate limits: an independent-entry law whose variances are 1 on a support pattern P and
delta -> 0 off it tends to G_P (iid N(0,1) on P, 0 elsewhere), and J -> E D Phi(G_P), diagonal in the E_ij basis by sign
flips. Every pattern on 2x2, 2x3 and 3x3 with |P| >= 2 (up to row / column permutations and transposition) is
read at eps0 in {0, 1e-3, 0.5} (eps = eps0 sqrt|P|), pathwise, plus each pattern with random variances on P
(log10 uniform on [-3, 0]). A significantly negative entry (z < -5) is an independent-entry counterexample at small
delta (a Kronecker one if P is a product set). |P| = 1 is the rank-one ray (log-divergent, positive)."""
import itertools
import numpy as np
from ns import phi

rng = np.random.default_rng(9)


def canonical(mask):
    m, n = mask.shape
    forms = []
    for r in itertools.permutations(range(m)):
        for c in itertools.permutations(range(n)):
            x = mask[np.ix_(r, c)]
            forms.append(tuple(x.ravel()))
            if m == n:
                forms.append(tuple(x.T.ravel()))
    return min(forms)


def entries(V, eps0, N):
    m, n = V.shape
    eps = eps0 * np.sqrt(V.sum())
    g = rng.standard_normal((N, m, n)) * np.sqrt(V)
    h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    out = np.empty((N, m, n))
    for i in range(m):
        for j in range(n):
            e = np.zeros((m, n))
            e[i, j] = 1
            out[:, i, j] = (phi(g + h * e, eps)[:, i, j] - phi(g - h * e, eps)[:, i, j]) / (2 * h[:, 0, 0])
    out *= np.sqrt(V.sum())
    return out.mean(0), out.std(0) / np.sqrt(N)


least = []
for m, n in ((2, 2), (2, 3), (3, 3)):
    seen = set()
    for bits in itertools.product((0, 1), repeat=m * n):
        mask = np.array(bits).reshape(m, n)
        if mask.sum() < 2 or (key := canonical(mask)) in seen:
            continue
        seen.add(key)
        product = np.array_equal(mask, np.outer(mask.any(1), mask.any(0)))
        for weights in ("unit", "random"):
            V = mask * (10 ** rng.uniform(-3, 0, mask.shape) if weights == "random" else 1.0)
            for eps0 in (0.0, 1e-3, 0.5):
                mean, se = entries(V, eps0, 100_000)
                z = mean / se
                k = np.unravel_index(z.argmin(), z.shape)
                least.append((z[k], mean[k], se[k], (m, n), mask, weights, eps0, product))
    worst = min((x for x in least if x[3] == (m, n)), key=lambda x: x[0])
    print(f"{m}x{n}: {len(seen)} patterns; least z = {worst[0]:+.1f} (j*rms {worst[1]:+.3f} +- {worst[2]:.3f}) "
          f"pattern {worst[4].tolist()} {worst[5]} eps0={worst[6]}", flush=True)
neg = [x for x in least if x[0] < -5]
print(f"significantly negative (z < -5): {len(neg)}")
for z, mu, se, shape, mask, weights, eps0, product in sorted(neg, key=lambda x: x[0])[:12]:
    print(f"  z={z:+.1f} j*rms={mu:+.3f} {shape} {mask.tolist()} {weights} eps0={eps0} product-set={product}")
