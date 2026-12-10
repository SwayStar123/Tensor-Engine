"""Checks for the T1 revision: relu zero-init constant, S >= L - log V, reverse-rule counterexample, Muon q bound."""
import numpy as np

rng = np.random.default_rng(0)

# Thm 1.2(a), k = 2 exact finite-n formula rho_2 = -mean|y0| / rms(sign y0), relu vs Gaussian features.
n = 10**6
for name, x in [("gauss", rng.standard_normal(n)), ("relu", np.maximum(rng.standard_normal(n), 0.0))]:
    y = x / np.sqrt(np.mean(x**2))
    rho = -np.mean(np.abs(y)) / np.sqrt(np.mean(np.sign(y) ** 2))
    print(f"{name}: rho_2 = {rho:.4f}   (limit -sqrt(2/pi) = {-np.sqrt(2/np.pi):.4f}; old relu claim -1/sqrt(pi) = {-1/np.sqrt(np.pi):.4f})")


def S_and_L(z, lab):
    p = np.exp(z - z.max())
    p /= p.sum()
    return p @ z - z[lab], -np.log(p[lab])


# S >= L - log V for every z (E1 with KL >= 0).
worst = np.inf
for _ in range(20000):
    V = rng.integers(2, 41)
    z = rng.standard_normal(V) * rng.uniform(0.01, 5)
    S, L = S_and_L(z, rng.integers(V))
    worst = min(worst, S - (L - np.log(V)))
print(f"min over 2e4 draws of S - (L - log V) = {worst:.3e}  (>= 0)")

# Without exchangeability the reverse rule fails.
z = np.array([0.259, 0.489, -1.935])
S, L = S_and_L(z, 0)
print(f"z = {z}, label 0: S = {S:+.4f}, L - log V = {L - np.log(3):+.4f}")

# Muon NS quintic: q(u) = a + b u + c u^2 >= global min on R, and p^(K)(s)/s on (0, 1].
a, b, c = 3.4445, -4.7750, 2.0315
print(f"global min_R q = {a - b**2 / (4*c):.4f}, discriminant = {b**2 - 4*a*c:.3f}")
s = np.linspace(1e-6, 1, 200001)
ps = s.copy()
for K in range(1, 6):
    ps = a*ps + b*ps**3 + c*ps**5
    print(f"K = {K}: min_(0,1] p^(K)(s)/s = {np.min(ps/s):.4f} >= 0.6386^K = {0.6386**K:.4f}")
