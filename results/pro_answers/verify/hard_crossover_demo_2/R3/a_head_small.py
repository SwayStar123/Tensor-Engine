"""Head rows, exact declared-table form (small-V check). Row y, collision Gram, uniform softmax:
D_u = c_u/V - N_uy with N_uy ~ Poisson(P J_uy), c_u - N_uy ~ Poisson(P (p_u - J_uy)) independent (Poissonised batch),
independent across u, so   E[R_y] = int_0^inf prod_u phi_u(t) sum_u psi_u(t)/phi_u(t) dt,
phi_u = E exp(-t D_u^2), psi_u = E c_u D_u^2 exp(-t D_u^2).  Needs the column J_.y of the joint table.
Check: multinomial Monte Carlo of the uniform-row mean of R_y / P."""
import math, numpy as np
from scipy.stats import poisson
from a_small import law

def row_exact(P, p, Jy, V, nt=220):
    lamN, lamM = P * Jy, P * (p - Jy)
    nmax = int(lamN.max() + 10 * math.sqrt(lamN.max()) + 12); mmax = int(lamM.max() + 10 * math.sqrt(lamM.max()) + 12)
    N, M = np.arange(nmax + 1.0), np.arange(mmax + 1.0)
    w = poisson.pmf(N[None, :, None], lamN[:, None, None]) * poisson.pmf(M[None, None, :], lamM[:, None, None])
    Dv = (M[None, :] / V - N[:, None] * (1 - 1 / V))
    D2 = (Dv ** 2)[None]
    cc = (N[:, None] + M[None, :])[None]
    t = np.exp(np.linspace(math.log(1e-7 / (P * P)), math.log(1e4 * V * V), nt))
    f = np.empty(nt)
    for i, ti in enumerate(t):
        e = w * np.exp(-ti * D2)
        phi = e.sum((1, 2)); psi = (e * cc * D2).sum((1, 2))
        f[i] = np.exp(np.log(phi).sum()) * (psi / phi).sum() * ti
    return float(((f[1:] + f[:-1]) / 2 * np.diff(np.log(t))).sum())

for V, s, theta, P, nb, seed in ((32, 1.1, 0.5, 128, 20000, 1), (32, 1.1, 0.5, 512, 8000, 2)):
    rng = np.random.default_rng(seed)
    p, q = law(V, s, theta, rng)
    J = p[:, None] * q
    exact = np.array([row_exact(P, p, J[:, y], V) for y in range(V)]) / P
    cdf = np.cumsum(q, 1)
    acc = np.zeros(V); acc2 = np.zeros(V)
    for b in range(nb):
        x = rng.choice(V, P, p=p)
        y = (rng.random(P)[:, None] > cdf[x]).sum(1)
        Nm = np.zeros((V, V)); np.add.at(Nm, (x, y), 1)
        c = Nm.sum(1)
        Dm = c[:, None] / V - Nm
        R = (c[:, None] * Dm ** 2).sum(0) / (Dm ** 2).sum(0) / P
        acc += R; acc2 += R * R
    mc = acc / nb; se = np.sqrt((acc2 / nb - mc ** 2) / nb)
    z = (exact - mc) / se
    print(f"V={V} zipf={s} theta={theta} P={P}: uniform-row mean 1/P_eff exact {exact.mean():.5f}  MC {mc.mean():.5f} +- {np.sqrt((se**2).sum())/V:.5f};"
          f"  per-row z: max |z| {np.abs(z).max():.2f}, rms {np.sqrt((z*z).mean()):.2f}")
