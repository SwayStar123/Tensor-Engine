"""T3 revision checks (fixed seeds, < 1 min):
(1) E1 Lion closed form; (2) Prop 2.5 Lion first-order cancellation probability under Gaussian labels (formula vs MC);
(3) Lion NA0^FB necessity: LRM, one-hot token repeated, labels 1 and -beta1(1-beta2)/(1-beta1): W_2 = W_0 exactly;
(4) MM under FB, sign descent: exact fixed-t limit m_2(t)/t^2 vs leading order.
"""
import numpy as np
from scipy.stats import multivariate_normal, norm

# (1) E1, Lion (0.9, 0.99), k = 3: q = -sign s1 - sign(c s1 + s2), s' = (s1 - s2)/sqrt2
b1, b2 = 0.9, 0.99
c = b1 * (1 - b2) / (1 - b1)
num = np.sqrt(2 / np.pi) * abs(1 + (c - 1) / np.sqrt(1 + c * c)) / np.sqrt(2)
den = np.sqrt(2 + (4 / np.pi) * np.arcsin(c / np.sqrt(1 + c * c)))
print(f"(1) E1 Lion (0.9,0.99) closed form rho_* = {num / den:.5f}")
rng = np.random.default_rng(0)
s1, s2 = rng.standard_normal((2, 4_000_000))
q = -np.sign(s1) - np.sign(c * s1 + s2)
sp = (s1 - s2) / np.sqrt(2)
print(f"    Monte Carlo (4e6) = {abs(np.mean(q * sp)) / np.sqrt(np.mean(q * q)):.5f}")

# (2) P(opposite label signs, |y2/y1| > c) for iid N(0,1) labels
for bb1, bb2 in [(0.9, 0.99), (0.99, 0.9), (0.999, 0.5)]:
    cc = bb1 * (1 - bb2) / (1 - bb1)
    y1, y2 = rng.standard_normal((2, 4_000_000))
    mc = np.mean((y1 * y2 < 0) & (np.abs(y2 / y1) > cc))
    print(f"(2) Lion ({bb1},{bb2}): b1(2-b2) = {bb1 * (2 - bb2):.3f}, formula {0.5 * (1 - 2 / np.pi * np.arctan(cc)):.4f}, MC {mc:.4f}")

# (3) LRM, explicit W0, one-hot xi = e1 twice, Lion (0.9, 0.99), labels 1, -c
n, t = 2000, 0.1
for seed in range(3):
    r = np.random.default_rng(seed)
    U = r.standard_normal(n)              # x = U e1
    v = r.standard_normal(n)
    W0 = r.standard_normal((n, n)) / np.sqrt(n)
    W, M = W0.copy(), np.zeros((n, n))
    ups = []
    for y in [1.0, -c]:
        chi = v @ (W @ U) / n - y
        g = chi * np.outer(v, U)
        u = np.sign(b1 * M + (1 - b1) * g)
        M = b2 * M + (1 - b2) * g
        W -= (t / n) * u
        ups.append(u)
    print(f"(3) seed {seed}: L_2 limit 0; frac(U2 = -U1) = {np.mean(ups[1] == -ups[0]):.4f}, max|W2 - W0| = {np.abs(W - W0).max():.1e}")

# (4) MM sign descent under FB: xi1 = e1, xi2 = xi* = e2, relu features; H ~ N(0, 1/2 [[1, 1/pi],[1/pi, 1]])
phi0 = 1 / np.sqrt(2 * np.pi)
c12, c2s = 0.5 * phi0, phi0
cov = 0.5 * np.array([[1, 1 / np.pi], [1 / np.pi, 1]])
mvn = multivariate_normal([0, 0], cov)


def p_pos(a):  # P(H1 > 0, H2 > a)
    return 1 - norm.cdf(0, scale=np.sqrt(.5)) - norm.cdf(a, scale=np.sqrt(.5)) + mvn.cdf([0, a])


for b in [1.0, 0.0]:
    lead = c2s * (c12 * norm.pdf(0, scale=np.sqrt(.5)) * 0.5 + 2 * b * phi0 * p_pos(0.0))
    for tt in [0.1, 0.2]:
        m2 = tt * c2s * (0.5 * p_pos(-tt * c12) + (0.5 - 2 * norm.cdf(-tt * b)) * p_pos(tt * c12))
        print(f"(4) b={b} t={tt}: exact m2/t^2 = {m2 / tt**2:.5f}; leading order {lead:.5f}")
