"""Is Sol's autonomous two-cycle (x=+-a) attracting for p>0? Start on it (no bias correction) with a 1e-9 kick."""
import numpy as np
for p, q in [(0.9, 0.999), (0.5, 0.9)]:
    h, eps = 1.0, 1e-3
    ec = 2 * eps * (1 + p) / ((1 - p) * h)
    for f in [1.1, 2.0, 5.0]:
        eta = f * ec
        a = eta * (1 - p) / (2 * (1 + p)) - eps / h
        x, m, v = a * (1 + 1e-9), -(1 - p) * h * a / (1 + p), h * h * a * a
        xs = []
        for s in range(400000):
            g = h * x
            m = p * m + (1 - p) * g
            v = q * v + (1 - q) * g * g
            x = x - eta * m / (np.sqrt(v) + eps)
            if s < 4 or s >= 400000 - 4:
                xs.append(x)
        print(f"p={p} q={q} eta/eta_c={f}: a={a:.4e}  first iterates={np.round(np.array(xs[:4])/a,6)}  last/a={np.round(np.array(xs[4:])/a,4)}")
