"""Stability claims (Sol 15-18 + two-cycle + noisy sign-SGD; Astra 10) and Astra's exact sign-SGD/uniform-noise risk (9)
with its global root prescription, plus the one-step optimum (Astra 8)."""
import numpy as np

rng = np.random.default_rng(2)


def det_adam(h, x0, eta, p, q, eps, S):
    x, m, v = x0, 0.0, 0.0
    tail = []
    for s in range(1, S + 1):
        g = h * x
        m = p * m + (1 - p) * g
        v = q * v + (1 - q) * g * g
        x = x - eta * (m / (1 - p ** s)) / (np.sqrt(v / (1 - q ** s)) + eps)
        if s > S - 200:
            tail.append(x)
    return np.max(np.abs(tail))


print("== deterministic Adam, eps>0: threshold eta_c=2 eps(1+p)/((1-p)h) (Sol 18 / Astra 10) and two-cycle amplitude a ==")
for p, q, h, eps in [(0.9, 0.999, 1.0, 1e-3), (0.0, 0.99, 2.0, 1e-2), (0.5, 0.9, 1.0, 1e-3)]:
    ec = 2 * eps * (1 + p) / ((1 - p) * h)
    for f in [0.9, 0.99, 1.01, 1.1, 2.0, 5.0]:
        eta = f * ec
        amp = det_adam(h, 1e-7, eta, p, q, eps, 60000)
        a = eta * (1 - p) / (2 * (1 + p)) - eps / h
        print(f"   p={p} q={q} h={h} eps={eps} eta/eta_c={f}: late max|x|={amp:.3e}  predicted cycle a={max(a,0):.3e}")

print("== sign-SGD (p=q=eps=0) with Gaussian noise: sup_s E R bounded for large eta (Sol) ==")
h, sig = 1.0, 1.0
for eta in [0.1, 1.0, 10.0]:
    x = np.full(20000, 5.0)
    Rmax = 0
    for s in range(2000):
        x = x - eta * np.sign(h * x + sig * rng.standard_normal(x.size))
        Rmax = max(Rmax, 0.5 * h * np.mean(x * x))
    t = np.log(np.sqrt(3)) / eta
    a0 = max(eta, 2 * sig / h)
    bound = h / t ** 2 * (np.exp(t * 5.0) + np.exp(t * (a0 + eta)) / (1 - np.sqrt(3) / 2))
    print(f"   eta={eta}: sup_s E R (MC) = {Rmax:.4g}   Sol bound = {bound:.4g}")

print("== Astra (9): sign-SGD, uniform noise U[-d,d]: exact risk vs Monte Carlo (2e5 reps) ==")


def mc_sign_uniform(lam, dd, x0, eta, S, reps=200000):
    x = np.tile(x0, (reps, 1))
    for s in range(S):
        x = x - eta * np.sign(lam * x + rng.uniform(-dd, dd, x.shape))
    R = 0.5 * (x * x) @ lam
    return R.mean(), R.std() / np.sqrt(reps)


def astra9(lam, dd, x0, eta, S, N):
    k = lam / dd
    t = 1 - 2 * k * eta
    R = 0.0
    for i in range(len(lam)):
        if N[i]:
            R += 0.5 * lam[i] * (t[i] ** S * x0[i] ** 2 + eta ** 2 * sum(t[i] ** j for j in range(S)))
        else:
            R += 0.5 * lam[i] * (abs(x0[i]) - S * eta) ** 2
    return R


lam = np.array([1.0, 0.5, 2.0])
dd = np.array([4.0, 1.0, 0.5])
x0 = np.array([0.5, 0.2, 3.0])
S = 5
for eta in [0.05, 0.1, 0.2]:
    k = lam / dd
    N = k * (np.abs(x0) + (S - 1) * eta) <= 1
    Dm = np.abs(x0) - (S - 1) * eta >= 1 / k
    assert np.all(N | Dm), (eta, N, Dm)
    m, se = mc_sign_uniform(lam, dd, x0, eta, S)
    print(f"   eta={eta}: noise-set={N}  exact(9)={astra9(lam, dd, x0, eta, S, N):.6f}  MC={m:.6f}±{se:.6f}")

print("== Astra global prescription: exact DP over sign-sums vs MC across regime crossings ==")


def dp_risk(lam, dd, x0, eta, S):
    R = 0.0
    for i in range(len(lam)):
        k = lam[i] / dd[i]
        P = {0: 1.0}
        for s in range(S):
            Q = {}
            for j, pr in P.items():
                f = np.clip(k * (x0[i] - eta * j), -1, 1)
                Q[j + 1] = Q.get(j + 1, 0) + pr * 0.5 * (1 + f)
                Q[j - 1] = Q.get(j - 1, 0) + pr * 0.5 * (1 - f)
            P = Q
        R += 0.5 * lam[i] * sum(pr * (x0[i] - eta * j) ** 2 for j, pr in P.items())
    return R


lam = np.array([1.0, 3.0])
dd = np.array([1.0, 1.0])
x0 = np.array([2.0, 0.3])
S = 8
grid = np.linspace(0.005, 0.8, 400)
dpv = np.array([dp_risk(lam, dd, x0, e, S) for e in grid])
for e in [0.1, 0.25, 0.5]:
    m, se = mc_sign_uniform(lam, dd, x0, e, S)
    print(f"   eta={e}: DP={dp_risk(lam, dd, x0, e, S):.6f}  MC={m:.6f}±{se:.6f}")
print(f"   DP global argmin on fine grid: eta*={grid[np.argmin(dpv)]:.4f}  R*={dpv.min():.5f}")
mcg = np.linspace(0.05, 0.8, 31)
mcv = [mc_sign_uniform(lam, dd, x0, e, S, reps=100000)[0] for e in mcg]
print(f"   MC argmin on coarse grid: eta*={mcg[int(np.argmin(mcv))]:.4f}  R*={min(mcv):.5f}")

print("== Astra (8)/Sol: one-step optimum eta*=[(Hx0)^T E u]_+/E[u^T H u], general H, Gaussian noise ==")
H = np.array([[2.0, 0.7], [0.7, 0.5]])
x0 = np.array([1.0, -0.4])
sig = np.array([1.5, 0.3])
G = H @ x0 + sig * rng.standard_normal((400000, 2))
u = np.sign(G)
pred = max((H @ x0) @ u.mean(0), 0) / np.mean(np.einsum('ri,ij,rj->r', u, H, u))
etas = np.linspace(0.01, 2, 400)
Rg = [np.mean(0.5 * np.einsum('ri,ij,rj->r', x0 - e * u, H, x0 - e * u)) for e in etas]
print(f"   formula eta*={pred:.4f}   grid argmin of MC risk={etas[int(np.argmin(Rg))]:.4f}")
