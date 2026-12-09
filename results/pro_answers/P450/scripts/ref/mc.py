import numpy as np
def run(n, seed):
    g = np.random.default_rng(seed)
    r, s1, s2 = g.standard_normal((3, n))
    y = np.empty(n)
    for i in range(0, n, 2000):
        y[i:i+2000] = (np.sign(r[i:i+2000, None] + s1[None, :]) * s2[None, :]).mean(1)
    yp = y + (np.abs(r) > 1) * r
    return np.mean(np.sign(y)*r), np.mean(np.sign(yp)*np.cos(r))
for n, S in [(1000, 200), (4000, 100), (16000, 30)]:
    res = np.array([run(n, s) for s in range(S)])
    print(n, S, 'mean', res.mean(0).round(3), 'sd', res.std(0).round(3))
