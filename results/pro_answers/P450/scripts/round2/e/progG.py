"""T1c Program G under sign descent (sign(0) = 0), read at k = 3, decomposed as
S/n = alpha_2 <u, u - ubar>/n + t T0 - t sig1 T1,   T_j = <v_j, u - ubar>/n,
v0 = sign R0, v1 = sign(R1) = sign(R0 + t 1[x>0]), sig1 = sign(chi_1).
W is used once on the frozen x, so u = relu(W x) is sampled exactly in law given x as relu(|x|/sqrt(n) * gaussian).
The perm-avg column averages T1 over 200 random row permutations: it is Monte Carlo noise, not an exactness check
(the exact row-permutation identity is algebra, E_symmetry.md section 2.2). The limit integrand of T1 is neither law-symmetric nor radially null.
"""
import numpy as np
from scipy import integrate, stats

rng = np.random.default_rng(1)


def run(n, t):
    x = np.maximum(rng.normal(size=n), 0.0)                 # relu(U xi), Var(Z^{U xi}) = 1
    u = np.maximum(np.linalg.norm(x) / np.sqrt(n) * rng.normal(size=n), 0.0)   # relu(W x), W ~ N(0, 1/n)
    R0 = rng.normal(size=n)
    alpha, c, R = 0.0, np.zeros(n), R0.copy()
    for step in range(2):                                   # two sign steps -> theta_2
        y = x + alpha * u + c
        chi = R @ y / n - 1.0
        gR, gc, ga = chi * y / n, chi * R / n, chi * (R @ u) / n
        if step == 1:
            sig1 = np.sign(chi)
        R, c, alpha = R - t * np.sign(gR), c - t * np.sign(gc), alpha - t * np.sign(ga)
        if step == 0:
            s1 = np.sign(ga)
    d3y = alpha * u + c
    uc = u - u.mean()
    rho = d3y @ uc / (np.linalg.norm(d3y) * np.linalg.norm(uc))
    T0 = np.sign(R0) @ uc / n
    T1 = np.sign(R0 + t * (x > 0)) @ uc / n
    perm_avg = np.mean([np.sign(R0 + t * (x > 0)) @ (rng.permutation(u) - u.mean()) / n for _ in range(200)])
    return s1, sig1, alpha / t, rho, T0, T1, perm_avg


for t in (0.85, 0.9):
    for n in (10**4, 10**5, 10**6):
        rows = [run(n, t) for _ in range(6)]
        a = np.array([r[2] for r in rows])
        print(f't={t} n={n:>7}: s1={[int(r[0]) for r in rows]} sig1={[int(r[1]) for r in rows]} '
              f'alpha2/t={np.unique(a)}  sqrt(n)|rho3| max={np.sqrt(n) * max(abs(r[3]) for r in rows):.2f}  '
              f'sqrt(n)|T1| max={np.sqrt(n) * max(abs(r[5]) for r in rows):.2f}  '
              f'sqrt(n)|perm-avg T1| max={np.sqrt(n) * max(abs(r[6]) for r in rows):.3f}')

# limit integrand of T1: F = V (relu(G) - m), V = sign(R0 + t 1[h>0]), G ~ N(0, 1/2), independent
t = 0.85
EV = 0.5 * (2 * stats.norm.cdf(t) - 1)
sdG = np.sqrt(0.5)
m = sdG / np.sqrt(2 * np.pi)
c3 = integrate.quad(lambda g: (max(g, 0) - m)**3 * stats.norm.pdf(g, scale=sdG), -10, 10, points=[0])[0]
rad = integrate.quad(lambda g: (max(g, 0) - m) * (g * g / 0.5) * stats.norm.pdf(g, scale=sdG), -10, 10, points=[0])[0]
print(f'E[V]={EV:.5f}  E[F^3]=E[V]*E[(relu G - m)^3]={EV * c3:.5f}  '
      f'E[F R^2] = E[V]*E[(relu G - m) G^2/Var G]={EV * rad:.5f}')
