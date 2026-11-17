from sec7_11_common import *
from scipy.optimize import minimize
rng = np.random.default_rng(3)


def sinkhorn(G, L=11, tau=1e-3, rows_last=True):
    m, n = G.shape
    rn = np.linalg.norm(G, axis=1)
    keep = rn > tau * rn.mean()
    X = np.where(keep[:, None], G, 0.0)
    for l in range(1, L + 1):
        if l % 2 == 1:
            nr = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / np.where(nr > 0, nr, 1)
        else:
            nc = np.linalg.norm(X, axis=0, keepdims=True)
            X = X / np.where(nc > 0, nc, 1)
    return X * np.sqrt(n), keep


# rank one => sign G for odd L>=3 (retained rows)
bad = {1: 0, 3: 0, 5: 0, 11: 0, 13: 0}
badmax = {1: 0, 3: 0, 11: 0}
for it in range(300):
    m, n = int(rng.integers(3, 40)), int(rng.integers(3, 40))
    G = np.outer(rng.standard_normal(m), rng.standard_normal(n))
    for L in bad:
        U, keep = sinkhorn(G, L)
        ok = np.allclose(U[keep], np.sign(G[keep]), atol=1e-10)
        bad[L] += (not ok)
report('rank-one full support: L=3,5,11,13 give sign G on retained rows', all(bad[L] == 0 for L in (3, 5, 11, 13)), f'failures per L (of 300): {bad}')
report('CONTROL(fires) L=1 is NOT sign G', bad[1] > 250, f'L=1 fails {bad[1]}/300')
# even L (columns last): sign too?
U, keep = sinkhorn(np.outer(rng.standard_normal(9), rng.standard_normal(7)), 4)
print('  info: L=4 (columns last) row norms of U/sqrt(n):', np.round(np.linalg.norm(U, axis=1) / np.sqrt(7), 3)[:5])

# (58) fixed point vs iterating, general positive random matrices (K=3 gradient)
def solve58(A, m0, n0):
    # minimise sum A e^{u_i+v_j} - sum u - (m0/n0) sum v
    m, n = A.shape
    tgt = m0 / n0

    def f(x):
        u, v = x[:m], x[m:]
        E = A * np.exp(u[:, None] + v[None, :])
        val = E.sum() - u.sum() - tgt * v.sum()
        gu = E.sum(1) - 1
        gv = E.sum(0) - tgt
        return val, np.concatenate([gu, gv])
    res = minimize(f, np.zeros(m + n), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12))
    u, v = res.x[:m], res.x[m:]
    return A * np.exp(u[:, None] + v[None, :])

for (m, n, K) in [(8, 5, 3), (6, 10, 2), (20, 20, 4), (12, 7, 12)]:
    G, _ = sample_G(rng, 1, np.ones(m), np.ones(n), np.ones(K))
    G = G[0]
    U, keep = sinkhorn(G, 4001)
    A = (G[keep] ** 2)
    m0, n0 = A.shape[0], n
    Usq = U[keep] ** 2 / n
    P = solve58(A, m0, n0)
    err = np.abs(Usq - P).max()
    rs = Usq.sum(1)
    cs = Usq.sum(0)
    report(f'(58) fixed point of eq. (58) equals Sinkhorn limit, m={m},n={n},K={K}', err < 1e-6 and np.allclose(rs, 1, atol=1e-8) and np.allclose(cs, m0 / n0, atol=1e-6),
           f'max|U^2/n - solve58|={err:.2e}, row sums->{rs.min():.6f}..{rs.max():.6f}, col sums {cs.min():.5f}..{cs.max():.5f} vs m0/n0={m0/n0:.5f}')
control_cs = Usq.sum(0)
report('CONTROL(fires) column sums are NOT 1 when m0 != n0', abs(Usq.sum(0).mean() - 1) > 0.05 or m0 == n0, f'col-sum mean {Usq.sum(0).mean():.4f}')

# (59) contraction certificate
def cycle(A, v):
    # log column scalings; A squared entries. row update then column update (log domain)
    u = -np.log((A * np.exp(v)[None, :]).sum(1))
    v2 = -np.log((A * np.exp(u)[:, None]).sum(0))
    return v2

def span(x):
    return x.max() - x.min()

worst = 0
worst_q = None
viol_c = 0
viol_59 = 0
trials = 0
for it in range(4000):
    m, n = int(rng.integers(2, 8)), int(rng.integers(2, 8))
    mode = rng.integers(0, 3)
    if mode == 0:
        A = rng.uniform(0.05, 1, (m, n))
    elif mode == 1:
        A = rng.standard_normal((m, n)) ** 2 + 1e-3
    else:
        A = np.exp(rng.normal(0, 1.5, (m, n)))
    d = A.min() / A.max()
    qq = (1 - d ** 2) ** 2
    v1 = rng.normal(0, 3, n); v2 = rng.normal(0, 3, n)
    r_ = span(cycle(A, v1) - cycle(A, v2)) / span(v1 - v2)
    # also adversarial: perturb along a few random directions near each other
    viol_c += r_ > qq + 1e-12
    if r_ / qq > worst:
        worst = r_ / qq
    # (59)
    v = rng.normal(0, 2, n)
    vs_ = [v]
    for _ in range(400):
        vs_.append(cycle(A, vs_[-1]))
    vstar = vs_[-1]
    l = int(rng.integers(1, 8))
    lhs = span(vs_[l] - vstar)
    rhs = qq / (1 - qq) * span(vs_[l] - vs_[l - 1])
    if lhs > 1e-10:
        viol_59 += lhs > rhs * (1 + 1e-9)
    trials += 1
report('(59) per-cycle contraction <= q=(1-delta^2)^2 on 4000 random matrices/pairs', viol_c == 0, f'violations {viol_c}; max observed contraction/q = {worst:.4f}')
report('(59) span(v_l-v*) <= q/(1-q) span(v_l - v_{l-1})', viol_59 == 0, f'violations {viol_59}/{trials}')
# local adversarial: maximise contraction over (A, v1, v2) by random search + Nelder-Mead on 2x2 / 3x3
from scipy.optimize import minimize as mn_
def negratio(x, m, n):
    x = np.clip(x, -6, 6)
    A = np.exp(x[:m * n].reshape(m, n))
    v1 = x[m * n:m * n + n]; v2 = x[m * n + n:]
    if span(v1 - v2) < 1e-3:
        return 0.0
    d = A.min() / A.max()
    qq = (1 - d ** 2) ** 2
    return -span(cycle(A, v1) - cycle(A, v2)) / span(v1 - v2) / qq
best = 0
for m, n in [(2, 2), (3, 3), (2, 4), (4, 3)]:
    for rep in range(40):
        x0 = rng.normal(0, 1, m * n + 2 * n)
        res = mn_(negratio, x0, args=(m, n), method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12))
        best = max(best, -res.fun)
report('(59) adversarial search (Nelder-Mead) for counterexample to q', best <= 1 + 1e-9, f'max contraction/q found = {best:.5f}')
# 11 steps not uniformly close: show Gaussian squared entries give tiny delta
G, _ = sample_G(rng, 1, np.ones(200), np.ones(200), np.ones(3)); A = G[0] ** 2
print(f'  info: delta=amin/amax for 200x200 K=3 Gaussian squared entries: {A.min()/A.max():.2e} (q = {(1-(A.min()/A.max())**2)**2:.12f})')

finish()
