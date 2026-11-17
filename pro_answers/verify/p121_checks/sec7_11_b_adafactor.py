from sec7_11_common import *
rng = np.random.default_rng(2)


def adafactor(G):
    R = (G ** 2).sum(1)
    C = (G ** 2).sum(0)
    V = np.outer(R, C) / R.sum()
    U = G / np.sqrt(V)
    rms = np.sqrt((U ** 2).mean())
    U = U / max(1.0, rms)
    return U


def formula(G):
    T = (G ** 2).sum()
    P = G ** 2 / T
    pi, qj = P.sum(1), P.sum(0)
    J = (P / np.outer(pi, qj)).sum()
    H = (P / np.sqrt(np.outer(pi, qj))).sum()
    m, n = G.shape
    return np.sqrt(T), J, H, min(np.sqrt(J), np.sqrt(m * n)), np.sqrt(T) * H / max(1, np.sqrt(J / (m * n)))


maxerr = 0
nclip = 0
tot = 0
for it in range(600):
    m, n, K = int(rng.integers(2, 40)), int(rng.integers(2, 40)), int(rng.integers(1, 6))
    r = np.exp(rng.normal(0, 1, m)); c = np.exp(rng.normal(0, 1, n)); lam = np.exp(rng.normal(0, 1, K))
    G, _ = sample_G(rng, 1, r, c, lam)
    G = G[0]
    U = adafactor(G)
    T, J, H, size, gain = formula(G)
    sz = np.linalg.norm(U)
    gn = (G * U).sum()
    maxerr = max(maxerr, abs(sz - size) / size, abs(gn - gain) / gain)
    nclip += (J > m * n * (1 + 1e-12))
    tot += 1
    assert gain <= np.sqrt(m * n * T ** 2) * (1 + 1e-12)
report('(55) size and gain identities vs executed Adafactor (600 draws)', maxerr < 1e-10, f'max rel err={maxerr:.2e}; clipped draws {nclip}/{tot}')
# wrong variant: no clipping inside the formula (control, only meaningful on clipped draws)
errs = []
for it in range(200):
    G = rng.standard_normal((6, 6)) * np.exp(rng.normal(0, 2, (6, 6)))
    U = adafactor(G)
    T, J, H, size, gain = formula(G)
    errs.append(abs(np.linalg.norm(U) - np.sqrt(J)) / np.sqrt(J))
report('CONTROL(fires) unclipped sqrt(J) differs from executed norm on clipped draws', max(errs) > 1e-3, f'max {max(errs):.3f}')
# (55) bound gain <= sqrt(mn T) where T=|G|_F^2: gain/|G|_F <= sqrt(mn)
# (56) rank-one
maxd = 0
for it in range(300):
    m, n = int(rng.integers(2, 60)), int(rng.integers(2, 60))
    a = rng.standard_normal(m); b = rng.standard_normal(n)
    G = np.outer(a, b)
    U = adafactor(G)
    maxd = max(maxd, np.abs(U - np.sign(G)).max())
report('(56) rank-one => U = sign G (no clipping)', maxd < 1e-10, f'max|U-sign|={maxd:.2e}')
# also rank 2 is not sign
G = rng.standard_normal((20, 2)) @ rng.standard_normal((2, 20))
report('CONTROL(fires) rank two is not sign G', np.abs(adafactor(G) - np.sign(G)).max() > 1e-2, f'{np.abs(adafactor(G)-np.sign(G)).max():.3f}')
# (57): E[J|X] quadrature vs MC for small case K=2, m=2,n=3
m, n, K = 2, 3, 2
X = rng.standard_normal((n, K))
Om_row = X @ X.T  # cov of one row (Gamma=I)
# vec G (row-major) cov = I_m kron H
Om = np.kron(np.eye(m), Om_row)
Om = Om + 0.0
N = 400000
L = np.linalg.cholesky(Om + 1e-12 * np.eye(m * n))
g = (rng.standard_normal((N, m * n)) @ L.T).reshape(N, m, n)
R = (g ** 2).sum(2); C = (g ** 2).sum(1)
Jmc = ((g ** 2).sum((1, 2)))[:, None, None].reshape(N) * ((g ** 2) / (R[:, :, None] * C[:, None, :])).sum((1, 2))
# stats of heavy tailed J: E[J|X] finite? report mean +- se and quadrature
from scipy import integrate
sq = np.linalg.cholesky(Om + 1e-12 * np.eye(m * n))
w, Q = np.linalg.eigh(Om)
w = np.clip(w, 0, None)
Oh = (Q * np.sqrt(w)) @ Q.T
idx = lambda i, j: i * n + j
def integrand(t, s):
    tot = 0.0
    W = np.zeros(m * n)
    Wd = np.zeros((m * n, m * n))
    for i in range(m):
        for j in range(n):
            Wd[idx(i, j), idx(i, j)] = 0
    # W = t Pi_row_i + s Pi_col_j depends on (i,j); loop
    for i in range(m):
        for j in range(n):
            d = np.zeros(m * n)
            for jj in range(n): d[idx(i, jj)] += t
            for ii in range(m): d[idx(ii, j)] += s
            Mx = np.eye(m * n) + 2 * Oh @ np.diag(d) @ Oh
            L_ = np.linalg.det(Mx) ** -0.5
            Vm = Oh @ np.linalg.inv(Mx) @ Oh
            a = idx(i, j)
            tot += L_ * (Vm[a, a] * np.trace(Vm) + 2 * (Vm @ Vm)[a, a])
    return tot
# transform to (0,inf)^2 via t=u/(1-u)
val, err = integrate.dblquad(lambda s, t: integrand(t / (1 - t), s / (1 - s)) / ((1 - t) ** 2 * (1 - s) ** 2), 0, 1, 0, 1, epsabs=1e-4, epsrel=1e-4)
print(f'  (57) E[J|X] quadrature={val:.5f} (err {err:.1e}); MC mean={Jmc.mean():.5f} +- {Jmc.std()/np.sqrt(N):.5f}; MC median ratio check')
zcheck('(57) E[J|X] Laplace double integral vs MC', Jmc.mean(), Jmc.std() / np.sqrt(N), val, k=4)
finish()
