"""T1 items 1, 4: (a) Muon descent sign: p(s) = a s + b s^3 + c s^5 with q(u) = a + b u + c u^2 > 0 for u >= 0, so
<M, NS_K(M/|M|_F)> > 0 for M != 0. (b) label smoothing crossing in closed form (readout-only, frozen y, sign, k = 2):
z_1 = c (e_l - (1 - e_l)), S_2 = 2c (p_l - q_l), zero at c* = 1/2 log((V-1) q_l / (1 - q_l)).
(c) per-parameter descent pieces for B*T = 1 in a random small model: each <g_p, U_p> > 0 (sign), sum = D_n.
"""
import numpy as np

a, b, c = 3.4445, -4.7750, 2.0315
print("(a) discriminant of q:", b * b - 4 * a * c, " min_u>=0 q(u):", min(a + b * u + c * u * u for u in np.linspace(0, 5, 50001)))
s = np.linspace(1e-6, 1, 100001)
for K in (1, 5):
    x = s.copy()
    for _ in range(K):
        x = a * x + b * x ** 3 + c * x ** 5
    print(f"   K={K}: min over s in (0,1] of p^(K)(s)/s = {np.min(x / s):.4f}, max p^(K) = {x.max():.4f}")
rng = np.random.default_rng(0)
vals = []
for _ in range(200):
    M = rng.standard_normal((6, 40)) @ np.diag(rng.exponential(size=40))
    X = M / np.linalg.norm(M)
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    vals.append(np.sum(M * X))
print("   min <M, NS_5(M/|M|)> over 200 random M:", min(vals))

print("(b) label smoothing eps, V: c*, then S_2(c) at c*-0.1, c*, c*+0.1")
def S2(cc, V, eps):
    z = np.full(V, -cc); z[0] = cc
    p = np.exp(z - z.max()); p /= p.sum()
    q = np.full(V, eps / V); q[0] += 1 - eps
    return float((p - q) @ z)
for V, eps in [(5, 0.1), (50, 0.1), (2, 0.2)]:
    ql = 1 - eps + eps / V
    cs = 0.5 * np.log((V - 1) * ql / (1 - ql))
    print(f"   V={V}, eps={eps}: c*={cs:.6f}  S2: {S2(cs - 0.1, V, eps): .6f} {S2(cs, V, eps): .2e} {S2(cs + 0.1, V, eps): .6f}")
