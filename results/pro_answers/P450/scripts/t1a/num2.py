import numpy as np
def run(n, seed):
    g = np.random.default_rng(seed)
    h, d, s = g.standard_normal((3, n))
    r = (h > 0) * d
    y = np.sign(r)[:, None] * 0 + 0  # placeholder
    y = np.empty(n)
    for i in range(0, n, 1000):
        y[i:i+1000] = (np.sign(r[i:i+1000, None] * s[None, :]) * s[None, :]).mean(1)
    return np.mean(y * d), np.mean(np.sign(y) * d)
for n in [500, 2000, 8000]:
    res = np.array([run(n, k) for k in range(20)])
    print(n, res.mean(0).round(4), res.std(0).round(4))
print('targets', 1/np.pi, 0.5*np.sqrt(2/np.pi))
