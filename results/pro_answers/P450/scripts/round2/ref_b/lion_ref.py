"""Prop 6.4 re-check: P(c_n > 0) at eta = eta* + lam/sqrt(n), more reps, fresh seeds; exact-law sampling of the
scalars (f0 = mean(R x), m_n = mean|x|) and direct execution at n = 1e4."""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
b1, b2, y = 0.9, 0.99, 1.0
pdf = lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
Ea = quad(lambda z: abs(np.tanh(z)) * pdf(z), -12, 12)[0]
E2 = quad(lambda z: np.tanh(z) ** 2 * pdf(z), -12, 12)[0]
es = y * (1 - b1 * b2) / ((1 - b1) * Ea)
s = np.sqrt((1 - b1 * b2) ** 2 * E2 + (1 - b1) ** 2 * es ** 2 * (E2 - Ea ** 2))
print('E|x| %.5f Ex2 %.5f eta* %.4f s %.4f  Phi(lam=1) %.4f' % (Ea, E2, es, s, norm.cdf((1 - b1) * Ea / s)))
rng = np.random.default_rng(99)


def run(n, lam):
    x = np.tanh(rng.standard_normal(n))
    R = rng.standard_normal(n)
    eta = es + lam / np.sqrt(n)
    f0 = R @ x / n
    chi0 = f0 - y
    R1 = R - eta * np.sign((1 - b1) * chi0 * x)   # Lion step 0
    m = (1 - b2) * chi0 * x
    chi1 = R1 @ x / n - y
    c = b1 * m + (1 - b1) * chi1 * x                 # Lion step-1 argument = c_n x
    return (c @ x) / (x @ x)


for n, reps in [(1000, 20000), (10000, 8000), (100000, 3000)]:
    for lam in [0.0, 1.0]:
        cs = np.array([run(n, lam) for _ in range(reps)])
        print('n=%6d lam=%.0f reps=%d  P(c>0)=%.4f (se %.4f)  sd sqrt(n) c=%.4f' % (
            n, lam, reps, (cs > 0).mean(), np.sqrt(0.25 / reps), np.sqrt(n) * cs.std()), flush=True)
