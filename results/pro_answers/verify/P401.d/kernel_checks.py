"""numpy checks of the answers' optimizer-kernel and geometric claims, each with a negative control."""
from math import asin, acos, pi, sqrt

import numpy as np
from scipy.optimize import brentq

import ref

rng = np.random.default_rng(0)
BETAS = (0.9, 0.99)


def A(g, betas, eps):
    p, q = ref.adam_weights(betas, len(g))
    return (p @ g) / (sqrt(q @ (g * g)) + eps)


print("## 1. |A| <= C and the Lipschitz constant 2 C / eps (astra (4), sol (2))")
worst_bound = worst_lip = 0.0
for _ in range(200000):
    t = int(rng.integers(1, 9))
    betas = (rng.uniform(0, 0.99), rng.uniform(0.5, 0.9999))
    eps = 10 ** rng.uniform(-3, 1)
    g = rng.standard_normal(t) * 10 ** rng.uniform(-2, 2)
    h = g + rng.standard_normal(t) * 10 ** rng.uniform(-4, 1)
    c = ref.C(betas, t)
    _, q = ref.adam_weights(betas, t)
    worst_bound = max(worst_bound, abs(A(g, betas, eps)) / c)
    worst_lip = max(worst_lip, abs(A(g, betas, eps) - A(h, betas, eps)) / (c / eps * sqrt(q @ (g - h) ** 2)))
print(f"sup |A| / C = {worst_bound:.4f} (claim <= 1); sup |dA| / (C/eps ||dg||_q) = {worst_lip:.4f} (claim <= 2)")
print("the 2 is not attained (sup 1 at g -> 0); negative control (constant 1/2 is violated):", worst_lip > 0.5)

print("\n## 2. two-step Adam, g_2 = -g_1: A_2 = -(1 - b1) / (1 + b1) A_1 for every b2, eps")
for b1, b2, eps in ((0.9, 0.99, 0.5), (0.5, 0.999, 1e-8), (0.99, 0.9, 3.0)):
    g = 0.7
    a1, a2 = A(np.array([g]), (b1, b2), eps), A(np.array([g, -g]), (b1, b2), eps)
    print(f"b1={b1} b2={b2} eps={eps}: A_2/A_1 = {a2 / a1:.12f}, claim {-(1 - b1) / (1 + b1):.12f}; "
          f"equal lr F_2/F_1 = {1 + a2 / a1:.6f} = 2 b1/(1+b1) = {2 * b1 / (1 + b1):.6f}; "
          f"lr ratio (1+b1)/(1-b1): F_2 = {a1 + (1 + b1) / (1 - b1) * a2:.2e}")
g = 0.7
print("negative control (same sign): A_2/A_1 =", A(np.array([g, g]), BETAS, 0.5) / A(np.array([g]), BETAS, 0.5))


def cumulative(k, H, betas=BETAS, eps=0.0):
    g = np.array([1.0] + [-k] * (H - 1))
    return sum(A(g[:j], betas, eps) for j in range(1, H + 1))


print("\n## 3. astra's all-horizon cancellation: slopes +1 then -k, constant lr, sign limit, betas", BETAS)
for H in range(2, 9):
    print(f"H={H}: a_H(0) = {cumulative(0.0, H):+.4f}, a_H(1) = {cumulative(1.0, H):+.4f}")
Hstar = next(H for H in range(2, 50) if cumulative(1.0, H) < 0)
kstar = brentq(lambda k: cumulative(k, Hstar), 0.0, 1.0)
print(f"first H with a_H(1) < 0: {Hstar}; root k* = {kstar:.9f}, a_H(k*) = {cumulative(kstar, Hstar):.2e}")
print("KSTAR", kstar, Hstar)
print("negative control (+1 then +k*): a_H =", [round(cumulative(-kstar, H), 3) for H in range(1, Hstar + 1)],
      "(increasing)")

print("\n## 4. C_t along clocks (sol section 3)")
for name, betas_at in (("fixed (0.9, 0.99)", lambda T: (0.9, 0.99)),
                       ("slow/slow 1 - b_i = (1, 0.1) / T", lambda T: (1 - 1 / T, 1 - 0.1 / T)),
                       ("hybrid b1 = 0.9, 1 - b2 = 1 / T", lambda T: (0.9, 1 - 1 / T))):
    row = []
    for T in (100, 1000, 10000):
        cs = [ref.C(betas_at(T), t) for t in (T // 10, T)]
        row.append(f"T={T}: C_T/10={cs[0]:.2f} C_T={cs[1]:.2f} (C_T/sqrt(T)={cs[1] / sqrt(T):.3f})")
    print(name, "|", "; ".join(row))

print("\n## 5. sol (1): the travel-budget floor, and sol (7) / astra (5): the enclosures")
viol1 = viol7 = viol5 = ctrl1 = ctrl7 = 0
trials = 20000
for _ in range(trials):
    L, n = int(rng.integers(2, 12)), 40
    common = rng.standard_normal(n) * 10 ** rng.uniform(-1.5, 0.5)
    U1 = rng.standard_normal((L, n)) + common
    E = rng.standard_normal((L, n))
    d = 10 ** rng.uniform(-2.5, -0.05)
    U2 = U1 + E * d * np.linalg.norm(U1) / np.linalg.norm(E)

    def rho(U):
        G = U @ U.T
        return (G.sum() / np.trace(G) - 1) / (L - 1)
    r1, r2 = rho(U1), rho(U2)
    p = sqrt((1 + (L - 1) * r1) / L)
    floor = (L * max(p * sqrt(1 - d * d) - d * sqrt(1 - p * p), 0) ** 2 - 1) / (L - 1)
    viol1 += r2 < floor - 1e-12
    ctrl1 += r2 < (L * (p * sqrt(1 - d * d)) ** 2 - 1) / (L - 1) - 1e-12      # control: the rotation term dropped
    viol7 += abs(r2 - r1) > L / (L - 1) * d + 1e-12
    ctrl7 += abs(r2 - r1) > L / (L - 1) * d * d + 1e-12                       # control: e -> e^2
    S, P, e = np.linalg.norm(U1), np.linalg.norm(U1.sum(0)) / sqrt(L), d * np.linalg.norm(U1)
    lo, hi = max(P - e, 0) ** 2 / (S + e) ** 2, min(1.0, (P + e) ** 2 / (S - e) ** 2)
    viol5 += not (L * lo - 1) / (L - 1) - 1e-12 <= r2 <= (L * hi - 1) / (L - 1) + 1e-12
print(f"violations in {trials}: sol (1) {viol1}, sol (7) {viol7}, astra (5) {viol5}; "
      f"controls fire: (1) without the rotation term {ctrl1}, (7) with e^2 {ctrl7}")
F1, kap = 0.0102, 0.5
for L in (8, 64, 4096):
    budget = np.sin(acos(sqrt((1 + (L - 1) * kap * F1) / L)) - acos(sqrt((1 + (L - 1) * F1) / L)))
    print(f"L={L}: travel allowed for kappa = 1/2 at F_1 = 0.0102: d <= {budget:.4f} "
          f"(sqrt(F_1)(1 - sqrt(kappa)) = {sqrt(F1) * (1 - sqrt(kap)):.4f})")

print("\n## 6. the transfer identity (astra (10), sol section 6)")
for rho0, L0, L1 in ((0.3, 4, 64), (0.05, 19, 10 ** 6), (0.05, 4, 16)):
    h = lambda L, r: r + (1 - r) / L
    direct = (sqrt(L1 * (1 + (L1 - 1) * rho0)) / sqrt(L0 * (1 + (L0 - 1) * rho0))) ** -1 / (L0 / L1)
    print(f"rho={rho0} L0={L0} L1={L1}: (c1/c0)/(L0/L1) = {direct:.6f} = sqrt(h0/h1) = "
          f"{sqrt(h(L0, rho0) / h(L1, rho0)):.6f}; L* = {(1 - rho0) / rho0:.1f}")
print("at L0 = L*, L1 -> inf the correction is sqrt(2) (sol): see row 2 above =", round(sqrt(2), 6))
print("different endpoint rho past both crossovers (rho0, rho1) = (0.11, 0.065), L = (400, 6400):",
      round(sqrt((0.11 + 0.89 / 400) / (0.065 + 0.935 / 6400)), 4), "vs sqrt(rho0/rho1) =", round(sqrt(0.11 / 0.065), 4))
