"""F200-C04 referee checks for lemmas L2, L4, L5 (numpy only, exact where possible)."""
import itertools
from math import exp, lgamma

import numpy as np

rng = np.random.default_rng(0)


def K(v, p):
    return (p @ v**2) / (p @ v) ** 2


# L2: random discrete laws (with an atom at 0 half the time) and random f in the class.
worst = -np.inf
for _ in range(20000):
    k = rng.integers(2, 7)
    m = np.sort(rng.exponential(1.0, k) ** rng.uniform(0.3, 3))
    p = rng.dirichlet(np.ones(k))
    f = np.empty(k)
    atom = rng.random() < 0.5
    if atom:
        m[0] = 0.0
    f[0] = rng.exponential(1.0)
    start = 1
    if atom:
        f[1] = f[0] + rng.exponential(1.0)
        start = 2
    for i in range(start, k):
        f[i] = rng.uniform(f[i - 1], f[i - 1] * m[i] / m[i - 1])  # f up, f/m down
    worst = max(worst, K(f, p) - K(m, p))
print(f"L2 max K(f(m))-K(m) over 20000 random cases: {worst:.3e}")
m, p = np.array([1.0, 2.0]), np.array([0.5, 0.5])
print(f"L2 drop 'f nondecreasing' (f=m^-3): K(f)={K(m**-3, p):.4f} > K(m)={K(m, p):.4f}")
print(f"L2 drop 'f/m nonincreasing' (f=m^2): K(f)={K(m**2, p):.4f} > K(m)={K(m, p):.4f}")

# L4: exact enumeration, n=2, e_j = R_j h(S_{j-1}), R_j uniform on the four 90-degree rotations
# (odd under R -> -R, conditionally isotropic: E[e e^T | S] = |e|^2 I / 2).
n, J, c = 2, 5, 0.7
rots = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in np.arange(4) * np.pi / 2]
S0 = np.array([1.3, -0.4])
h = lambda s: np.array([np.tanh(s[0]) + 1.0, np.cos(s[1])])
Ms, Ys = [], []
for path in itertools.product(range(4), repeat=J):
    s, ys = S0, []
    for r in path:
        e = rots[r] @ h(s)
        ys.append(c**2 * (e @ e) / n)
        s = s + c * e
    Ms.append(s @ s / n)
    Ys.append(ys)
Ms, Ys = np.array(Ms), np.array(Ys)
A0 = S0 @ S0 / n
b, beta = Ys.mean(0), np.sqrt((Ys**2).mean(0))
print(f"L4 mean: E M_J={Ms.mean():.12f}  A0+sum b={A0 + b.sum():.12f}")
print(f"L4 L2:   ||M_J||={np.sqrt((Ms**2).mean()):.6f} <= Q0+(1+2/n)sum beta={A0 + (1 + 2 / n) * beta.sum():.6f}"
      f"   (with sum b in place of sum beta: {A0 + (1 + 2 / n) * b.sum():.6f})")
a = 0.5  # e = xi * S0 (unconditionally isotropic for isotropic S0, not conditionally): M0=1, M1=(1+a xi)^2
lhs = np.sqrt(((1 + a) ** 4 + (1 - a) ** 4) / 2)
print(f"L4 isotropy only unconditional: ||M_1||={lhs:.4f} > 1+(1+2/2)a^2={1 + 2 * a * a:.4f}; theta=1 bound {1 + 3 * a * a:.4f}")
print(f"L4 tied draw (e_1=e_2=xi v, |v|^2=n): E M_2=4 vs A0+sum b=2")


# L5: |x+b|^2/s^2 is noncentral chi^2_n(lam=r^2/s^2) = Poisson(lam/2) mixture of chi^2_{n+2K}.
def ratio(n, r, s, c):
    """E[(|x+b|^2+c)^-2] / (|x|^2+c)^-2 for b ~ N(0, s^2 I_n), |x| = r."""
    mu = r * r / (2 * s * s)
    kmax = int(mu + 12 * np.sqrt(mu + 1) + 30)
    logw = -mu + np.arange(kmax) * np.log(mu) - np.array([lgamma(k + 1) for k in range(kmax)])
    w = np.exp(logw)
    if c == 0:
        d = n + 2 * np.arange(kmax)
        val = (w / ((d - 2) * (d - 4))).sum() / s**4
    else:
        t, wt = np.polynomial.laguerre.laggauss(150)  # int_0^inf e^-t g(t) dt
        val = 0.0
        for k in range(kmax):
            sh = n / 2 + k  # chi^2_{2 sh} = 2 Gamma(sh)
            dens = np.exp((sh - 1) * np.log(t) - lgamma(sh))
            val += w[k] * (wt * dens / (2 * s * s * t + c) ** 2).sum()
    return val * (r * r + c) ** 2


grid = [(r, s) for r in (0.3, 1.0, 3.0, 10.0) for s in (0.1, 0.5, 1.0, 3.0) if r * r / (2 * s * s) < 600]
for n in (5, 6, 7, 12):
    for c in (0.0, 0.5):
        rs = {g: ratio(n, *g, c) for g in grid}
        g = max(rs, key=rs.get)
        print(f"L5 n={n:2d} c={c}: max ratio E f(x+b)/f(x) = {rs[g]:.6f} at (r,s)={g}")
mu = 3.0**2 / 2
print(f"L5 n=6 c=0 closed form 1-e^-mu(1+mu) at r=3,s=1: {1 - exp(-mu) * (1 + mu):.6f}  series: {ratio(6, 3.0, 1.0, 0.0):.6f}")
x = np.zeros(5)
x[0] = 3.0
mc = ((np.sum((x + rng.normal(size=(2_000_000, 5))) ** 2, 1)) + 0.5) ** -2
print(f"L5 n=5 c=0.5 r=3 s=1 Monte Carlo ratio: {mc.mean() * 9.5**2:.4f} +- {mc.std() / 2e6**0.5 * 9.5**2:.4f}"
      f"  quadrature: {ratio(5, 3.0, 1.0, 0.5):.4f}")
# anisotropic Gaussian: tr(Sigma Hess f) <= 0 everywhere iff tr(Sigma)/lam_max >= 6
sig = np.array([1.0] + [0.2] * 7)  # n=8, effective rank 2.4
x = np.zeros(8)
x[0] = 3.0
mc = (np.sum((x + 0.3 * np.sqrt(sig) * rng.normal(size=(2_000_000, 8))) ** 2, 1)) ** -2
print(f"L5 anisotropic n=8, tr/lam_max=2.4, c=0: ratio {mc.mean() * 81:.4f} +- {mc.std() / 2e6**0.5 * 81:.4f} (>1)")
