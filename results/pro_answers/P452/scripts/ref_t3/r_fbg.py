"""Referee check of FB-G (T3 §2.6) and Ex 1.6.

(1) P(E) by quadrature (no Monte Carlo): FB: E = {sign(l1) l2 < t A}, A = 1 + c(1 + G), G = <xi1,xi2>/|xi1| ~ N(0,1),
    sign(l1) l2 ~ N(0,1) independent of G  ->  P(E) = E_G Phi(t A).
    Fixed batch: P(|y| < t A11), A11 = 1 + c(1 + |xi|), |xi| ~ chi_3.
(2) Independent finite-n simulation (own code) at fresh data draws: rho_3 on / off E, alpha_2, rms(c_2)^2 vs 4t^2(Phi(t)-1/2).
"""
import numpy as np
from scipy import integrate, stats

c = np.sqrt(2 / np.pi)
for t in [0.05, 0.2]:
    pfb = integrate.quad(lambda g: stats.norm.pdf(g) * stats.norm.cdf(t * (1 + c * (1 + g))), -np.inf, np.inf)[0]
    pfx = integrate.quad(lambda r: stats.chi.pdf(r, 3) * (2 * stats.norm.cdf(t * (1 + c * (1 + r))) - 1), 0, np.inf)[0]
    print(f"t={t}: FB P(E) = {pfb:.4f}; fixed P(E) = {pfx:.4f}")
for t in [1e-2, 1e-3]:
    pfx = integrate.quad(lambda r: stats.chi.pdf(r, 3) * (2 * stats.norm.cdf(t * (1 + c * (1 + r))) - 1), 0, np.inf)[0]
    print(f"t={t}: fixed P(E)/t = {pfx / t:.4f} (Theta(t): 2 phi(0) E[A11] = {2 * stats.norm.pdf(0) * (1 + c * (1 + stats.chi.mean(3))):.4f})")


def run(n, t, data, seed):
    rng = np.random.default_rng(seed)
    d = len(data[0][0])
    U = rng.standard_normal((n, d))
    w = rng.standard_normal(n)
    R = rng.standard_normal(n)
    u = R + w
    al = 0.0
    cc = np.zeros(n)
    sig = []
    for xi, lab in data:
        y = U @ xi + al * u + cc
        chi = R @ y / n - lab
        R, cc, al = R - t * np.sign(chi * y), cc - t * np.sign(chi * R), al - t * np.sign(chi * (R @ u) / n)
        sig.append(np.sign(chi))
    D = al * u + cc
    a = w - w.mean()
    rho = (D @ a / n) / (np.sqrt(np.mean(D ** 2)) * np.sqrt(np.mean(a ** 2)))
    return rho, sig, al, np.mean(cc ** 2)


rng = np.random.default_rng(2024)
t = 0.2
on, off = [], []
for s in range(60):
    xi1, xi2 = rng.standard_normal(3), rng.standard_normal(3)
    l1, l2 = rng.standard_normal(), rng.standard_normal()
    A = 1 + c * (1 + xi1 @ xi2 / np.linalg.norm(xi1))
    E_pred = np.sign(l1) * l2 < t * A
    rho, sig, al, c2 = run(100_000, t, [(xi1, l1), (xi2, l2)], 500 + s)
    E_obs = sig[0] != sig[1]
    (on if E_obs else off).append((rho, al, c2, E_pred == E_obs))
print(f"t={t}, n=1e5, 60 fresh data draws: P(E) = {len(on) / 60:.3f}; prediction matches observed flip in "
      f"{sum(x[3] for x in on + off)}/60")
print(f"  on E: max|rho_3| = {max(abs(x[0]) for x in on):.4f}, alpha_2 values {set(round(x[1], 9) for x in on)}, "
      f"rms(c2)^2 mean = {np.mean([x[2] for x in on]):.5f} vs 4t^2(Phi(t)-1/2) = {4 * t * t * (stats.norm.cdf(t) - 0.5):.5f}")
print(f"  off E: min|rho_3| = {min(abs(x[0]) for x in off):.4f}")
