"""Goal 2(c): Lion's trained-step cancellation (Ex 6.2 type). Frozen features x = tanh(U), readout R ~ N(0,1),
f = <R, x>/n, target y = 1, B = 1. Step-2 Lion argument c_n x_i with c_n = chi0 (1 - b1 b2) + (1 - b1) eta m_n,
m_n = mean|x| (chi0 < 0). At eta* = y(1 - b1 b2)/((1 - b1) E|x|) the limit c vanishes; Theorem 1/3: sqrt(n) c_n ->
N(0, s^2), s^2 = (1-b1 b2)^2 E x^2 + (1-b1)^2 eta*^2 Var|x|, so P(c_n > 0) -> 1/2, and at eta* + lam/sqrt(n):
P(c_n > 0) -> Phi(lam (1-b1) E|x| / s)."""
import numpy as np
from scipy.stats import norm

b1, b2, y = 0.9, 0.99, 1.0
z = np.random.default_rng(0).standard_normal(20_000_000)
x = np.tanh(z)
m, ex2, vabs = np.abs(x).mean(), (x ** 2).mean(), np.abs(x).var()
etas = y * (1 - b1 * b2) / ((1 - b1) * m)
s = np.sqrt((1 - b1 * b2) ** 2 * ex2 + (1 - b1) ** 2 * etas ** 2 * vabs)
print('E|x|=%.5f E x^2=%.5f eta*=%.4f s=%.4f' % (m, ex2, etas, s))
rng = np.random.default_rng(1)
for lam in [0.0, 1.0]:
    for n in [10**3, 10**4, 10**5]:
        eta = etas + lam / np.sqrt(n)
        cs, f2 = [], []
        for _ in range(4000 if n < 10**5 else 1500):
            xx = np.tanh(rng.standard_normal(n))
            R = rng.standard_normal(n)
            f0 = R @ xx / n
            chi0 = f0 - y
            R1 = R - eta * np.sign(chi0 * xx)          # Lion step 1 = sign
            f1 = R1 @ xx / n
            chi1 = f1 - y
            c = b1 * (1 - b2) * chi0 + (1 - b1) * chi1    # step-2 Lion argument / x_i
            R2 = R1 - eta * np.sign(c * xx)
            cs.append(np.sqrt(n) * c)
            f2.append(R2 @ xx / n)
        cs, f2 = np.array(cs), np.array(f2)
        print('lam=%.1f n=%6d P(c>0)=%.3f (theory %.3f)  mean sqrt n c=%.3f sd=%.3f (theory 0 / %.3f)  f2 two-point: %s' % (
            lam, n, (cs > 0).mean(), norm.cdf(lam * (1 - b1) * m / s), cs.mean() - lam * (1 - b1) * m, cs.std(), s,
            np.round(np.quantile(f2, [0.1, 0.9]), 3)))
