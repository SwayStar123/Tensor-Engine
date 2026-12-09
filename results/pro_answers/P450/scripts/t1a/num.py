import numpy as np, sys
def run(n, seed):
    g = np.random.default_rng(seed)
    r, s1, s2 = g.standard_normal((3, n))
    # class (iv): y_a = (1/n) sum_b sign(r_a + s1_b) s2_b, F == 0
    y = np.empty(n)
    for i in range(0, n, 1000):
        y[i:i+1000] = (np.sign(r[i:i+1000, None] + s1[None, :]) * s2[None, :]).mean(1)
    th4 = np.mean(np.sign(y) * r)
    # class (iii): y' = y + 1[|r|>1] r ; atom of F(R) at 0 with mass P(|R|<=1)
    yp = y + (np.abs(r) > 1) * r
    th3 = np.mean(np.sign(yp) * np.cos(r))
    # Theorem A check, B = 2 bilinear Adam/sign kernel: y_a = (1/n) sum_b sign(r1_a s1_b + r2_a s2_b) s1_b ; limit of mean(y r1) = 1/2
    r1, r2, t1, t2 = g.standard_normal((4, n))
    z = np.empty(n)
    for i in range(0, n, 1000):
        z[i:i+1000] = (np.sign(r1[i:i+1000, None] * t1[None, :] + r2[i:i+1000, None] * t2[None, :]) * t1[None, :]).mean(1)
    thA = np.mean(z * r1)
    return th4, th3, thA
for n in [500, 2000, 8000]:
    res = np.array([run(n, s) for s in range(20)])
    print(n, 'mean', res.mean(0).round(4), 'sd', res.std(0).round(4))
