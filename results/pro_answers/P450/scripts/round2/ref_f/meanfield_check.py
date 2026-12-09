"""Referee check of F_rates Thm 1.1 / Cor 1.2 (committee machine, tanh, v = +-1 fixed, full-batch GD, MSE):
e_k = rms_i |u_ik - ubar_ik| (same initial particles), ubar driven by the limit chi-bar (computed from 2e6 particles),
against the bound (R/(1+R)) ... e_k <= n^-1/2 L_F L_l max M (C^k - 1)/(C - 1). Also Ex 4.3's Var Q_w."""
import numpy as np
rng = np.random.default_rng(7)
d, P, eta, k = 2, 3, 0.5, 8
xi = rng.standard_normal((P, d))
xi /= np.linalg.norm(xi, axis=1, keepdims=True)
y = np.array([0.3, -0.2, 0.25])
R, Y = 1.0, 0.3

def chis(u, v):
    f = np.mean(v[:, None] * np.tanh(u @ xi.T), axis=0)
    return f - y

def step(u, v, chi):
    pre = u @ xi.T
    return u - (eta / P) * (v[:, None] * (1 / np.cosh(pre) ** 2) * chi[None, :]) @ xi

# limit chi-bar trajectory from a big particle sample
N = 2_000_000
ub, vb = rng.standard_normal((N, d)), rng.choice([-1.0, 1.0], N)
chibar = []
for t in range(k):
    c = chis(ub, vb)
    chibar.append(c)
    ub = step(ub, vb, c)
X = 1 + Y
LF = eta * max(X * R * R, R)
C = 1 + LF * (1 + R)
for n in [1000, 4000, 16000]:
    es = np.zeros(k + 1)
    reps = 40
    for _ in range(reps):
        u0, v = rng.standard_normal((n, d)), rng.choice([-1.0, 1.0], n)
        u, ubar = u0.copy(), u0.copy()
        for t in range(k):
            es[t] += np.mean(np.sum((u - ubar) ** 2, 1))
            u = step(u, v, chis(u, v))
            ubar = step(ubar, v, chibar[t])
        es[k] += np.mean(np.sum((u - ubar) ** 2, 1))
    es = np.sqrt(es / reps)
    bound = LF * 1 * 1 * (C ** k - 1) / (C - 1) / np.sqrt(n)
    print(f"n={n}: sqrt(n) e_t for t=1..{k}: " + " ".join(f"{np.sqrt(n)*e:.3f}" for e in es[1:]) +
          f" | bound sqrt(n) e_k <= {bound*np.sqrt(n):.2f} (C = {C:.2f})")

# Ex 4.3
n, P = 400, 50
Q = []
for _ in range(4000):
    x = rng.standard_normal((P, n))
    chi = rng.choice([-1.0, 1.0], P)
    Q.append(np.sum(chi[1:] * (x[1:] @ x[0])) / (n * P))
print(f"Ex 4.3: Var Q_w MC {np.var(Q):.3e} vs (P-1)/(P^2 n) = {(P-1)/(P**2*n):.3e}")
