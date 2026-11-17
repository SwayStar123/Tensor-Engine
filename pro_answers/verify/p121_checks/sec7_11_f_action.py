from sec7_11_common import *
rng = np.random.default_rng(6)
SQ = np.sqrt


def safe_div(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)

def st_sgd(G): return G
def st_muon(G): return ns_matrix(G)
def st_row(G):
    n = G.shape[1]
    return SQ(n) * safe_div(G, np.linalg.norm(G, axis=1, keepdims=True))
def st_col(G):
    m = G.shape[0]
    return SQ(m) * safe_div(G, np.linalg.norm(G, axis=0, keepdims=True))
def st_adafactor(G):
    R = (G ** 2).sum(1); C = (G ** 2).sum(0)
    V = np.outer(R, C) / R.sum()
    U = safe_div(G, SQ(V))
    return U / max(1.0, SQ((U ** 2).mean()))
def st_sinkhorn(G, L=11, tau=1e-3):
    n = G.shape[1]
    rn = np.linalg.norm(G, axis=1)
    X = np.where((rn > tau * rn.mean())[:, None], G, 0.0)
    for l in range(1, L + 1):
        if l % 2 == 1:
            X = safe_div(X, np.linalg.norm(X, axis=1, keepdims=True))
        else:
            X = safe_div(X, np.linalg.norm(X, axis=0, keepdims=True))
    return X * SQ(n)
def st_ns5sign(G): return ns_matrix(np.sign(G))
def st_entrysign(G): return np.sign(ns_matrix(G))

def action(U, X):
    K = X.shape[1]
    return np.linalg.norm(U @ X) ** 2 / (K * np.linalg.norm(U) ** 2)

# (80): identity per draw
mx = 0
for _ in range(300):
    m, n, K = 7, 6, 3
    X = rng.standard_normal((n, K)); D = rng.standard_normal((m, K)); G = D @ X.T
    for f in (st_sgd, st_muon, st_row, st_col, st_adafactor, st_sinkhorn, st_ns5sign, st_entrysign):
        U = f(G)
        B = U.T @ U / (U ** 2).sum()
        a1 = np.mean([np.linalg.norm(U @ X[:, [u]]) ** 2 for u in range(K)]) / (U ** 2).sum()
        a2 = np.trace(B @ X @ X.T) / K
        mx = max(mx, abs(a1 - a2), abs(action(U, X) - a2), abs(np.trace(B) - 1))
        lam = np.linalg.eigvalsh(X @ X.T)
        assert lam[0] / K - 1e-9 <= a2 <= lam[-1] / K + 1e-9
report('(80) action = tr(B XX^T)/(K sigma^2), tr B=1, lam_min/K<=A<=lam_max/K, all 8 steps', mx < 1e-10, f'max dev {mx:.1e}')

# (81) and (82)
steps = {'SGD': st_sgd, 'Muon': st_muon, 'row-norm': st_row}
for (n, K, m) in [(2, 50, 6), (2, 200, 4), (4, 64, 6), (8, 400, 4), (6, 3, 6), (3, 1, 5)]:
    b = n * np.log(9) + np.log(2)
    rhs = 4 / K * (SQ(K * (b + 1)) + (b + 1))
    for name, f in steps.items():
        N = 1500 if K <= 64 else 150
        A = []
        for _ in range(N):
            X = rng.standard_normal((n, K)); D = rng.standard_normal((m, K))
            A.append(action(f(D @ X.T), X))
        A = np.array(A)
        EA, se = mean_se(A)
        lhs = np.abs(A - 1).mean()
        report(f'(81)/(82) n={n} K={K} m={m} {name}', 0 <= EA <= n + 4 * se and lhs <= rhs, f'E A={EA:.4f}+-{se:.4f} (<= n={n}); E|A-tr(BC)|={lhs:.4f} <= RHS(82)={rhs:.3f} ({"vacuous (>n+1)" if rhs > n + 1 else "nontrivial"})')

# (83)
def psi_eigs(h, ngrid=6000):
    """Psi eigenvalues for H with eigenvalues h (all n, zeros included): int prod(1+2t h)^(-1/2) h_k/(1+2 t h_k) dt; log grid."""
    x = np.linspace(-45, 60, ngrid)
    t = np.exp(x)
    la = np.log1p(2 * t[:, None] * h[None, :])
    P = np.exp(-0.5 * la.sum(1))
    return np.trapezoid(P[:, None] * h[None, :] / (1 + 2 * t[:, None] * h[None, :]) * t[:, None], x, axis=0)

n, K = 5, 3
X = rng.standard_normal((n, K)); H = X @ X.T
w, V = np.linalg.eigh(H); w = np.clip(w, 0, None)
ps = psi_eigs(w)
Psi = (V * ps) @ V.T
report('(83) tr Psi(H) = 1', abs(ps.sum() - 1) < 1e-6, f'{ps.sum():.8f}')
N = 3_000_000
g = rng.standard_normal((N, K)) @ X.T
gu = g * SQ(n) / np.linalg.norm(g, axis=1, keepdims=True)
emp = (gu[:, :, None] * gu[:, None, :]).mean(0) / n
sd = (gu[:, :, None] * gu[:, None, :] / n).std(0) / SQ(N)
z = (emp - Psi) / sd
report('(83) E[U_row^T U_row | X] = n m_+ Psi(H) (entries, matrix 5x5, rank-3 H)', np.abs(z).max() < 4.5, f'max |z| over 25 entries = {np.abs(z).max():.2f}; Frobenius err {np.linalg.norm(emp-Psi):.2e}')
Hn = H / np.trace(H)
zc = (emp - Hn) / sd
report('CONTROL(fires) Psi replaced by H/trH', np.abs(zc).max() > 6, f'max|z|={np.abs(zc).max():.1f}')

def EA_formula(n, K, N=30000):
    s = 0; s2 = 0
    for _ in range(N):
        X = rng.standard_normal((n, K))
        h = np.linalg.eigvalsh(X @ X.T)
        h = np.clip(h, 0, None)
        v = (psi_eigs(h, 2500) * h).sum() / K
        s += v; s2 += v * v
    return s / N, SQ((s2 / N - (s / N) ** 2) / N)
for (n, K, m) in [(5, 3, 40), (4, 1, 30), (6, 8, 40)]:
    f_, sf = EA_formula(n, K, 8000)
    A = []
    for _ in range(8000):
        X = rng.standard_normal((n, K)); D = rng.standard_normal((m, K))
        A.append(action(st_row(D @ X.T), X))
    mc, sm = mean_se(A)
    zcheck(f'(83) E A_row n={n} K={K}: executed row-norm vs formula (diff of means; SE combined)', mc - f_, np.hypot(sm, sf), 0.0)
    # wrong: SGD-like
    sgd = []
    for _ in range(8000):
        X = rng.standard_normal((n, K)); D = rng.standard_normal((m, K))
        sgd.append(action(D @ X.T, X))
    print(f'    n={n} K={K}: formula {f_:.4f}+-{sf:.4f}, MC row-norm {mc:.4f}+-{sm:.4f}, MC SGD {np.mean(sgd):.4f}')
    control(f'(83) row-norm action != SGD action n={n} K={K}', mc, sm, np.mean(sgd), k=4) if K > 1 else None

# (84) K=1 table
def k1_mc(f, c, m=30, N=30000):
    n = len(c); A = []
    for _ in range(N):
        x = SQ(c) * rng.standard_normal(n); d = rng.standard_normal(m)
        U = f(np.outer(d, x))
        A.append(np.linalg.norm(U @ x[:, None]) ** 2 / np.linalg.norm(U) ** 2 / c.mean())
    return mean_se(A)
flat = np.ones(5)
nonflat = np.array([2.2, 0.6, 1.4, 0.0, 0.8, 1.0]); nonflat = nonflat / nonflat.mean()
for cname, c in (('flat n=5', flat), ('c nonflat with a zero n=6', nonflat)):
    n = len(c)
    npl = (c > 0).sum()
    sgn_val = ((1 - 2 / np.pi) * c.sum() + (2 / np.pi) * SQ(c).sum() ** 2) / npl
    print(f'  --- {cname}: sign-direction value (84) = {sgn_val:.4f}; n = {n}')
    for nm, f, expect in [('SGD', st_sgd, c.sum()), ('NS5(G)', st_muon, c.sum()), ('row-norm', st_row, c.sum()),
                          ('Adafactor', st_adafactor, sgn_val), ('Sinkhorn L=11', st_sinkhorn, sgn_val), ('NS5(sign G)', st_ns5sign, sgn_val),
                          ('col-norm', st_col, sgn_val), ('entry-sign post(NS5 G)', st_entrysign, sgn_val)]:
        mc, se = k1_mc(f, c, N=12000)
        zcheck(f'(84) K=1 {cname} {nm}', mc, se, expect)
        wrong = c.sum() if expect != c.sum() else sgn_val
        control(f'(84) K=1 {cname} {nm}: other class value', mc, se, wrong)

# SGD warning
for (n, K) in [(5, 1), (5, 3), (4, 6)]:
    m = 6
    num, den, A = [], [], []
    for _ in range(60000):
        X = rng.standard_normal((n, K)); D = rng.standard_normal((m, K)); G = D @ X.T
        num.append(np.linalg.norm(G @ X) ** 2); den.append(np.linalg.norm(G) ** 2)
        A.append(num[-1] / den[-1] / K)
    num, den, A = map(np.array, (num, den, A))
    ratio = num.mean() / den.mean() / K
    # SE of ratio of means by delta method
    se_r = np.std(num - ratio * K * den, ddof=1) / SQ(len(num)) / den.mean() / K
    zcheck(f'SGD n={n} K={K}: ratio of expectations = 1+(n+1)/K', ratio, se_r, 1 + (n + 1) / K)
    mA, sA = mean_se(A)
    print(f'    n={n} K={K}: E[action ratio]={mA:.4f}+-{sA:.4f}   ratio of expectations={ratio:.4f}')
    if K == 1:
        zcheck('SGD K=1: E[action ratio] = n', mA, sA, n)
        control('SGD K=1: E[action ratio] vs ratio of expectations n+2', mA, sA, 1 + (n + 1) / K)

# (85)
p_, K = 2, 3
Lm = rng.standard_normal((p_, K))
St = Lm @ Lm.T
for n in (4, 6):
    m = 60
    vals = []
    for _ in range(30000):
        a = rng.standard_normal((m, p_)); B = rng.standard_normal((n, p_))
        U = np.sign(a @ B.T)
        Xm = B @ Lm
        vals.append(np.linalg.norm(U @ Xm) ** 2 / (K * np.linalg.norm(U) ** 2))
    mc, se = mean_se(vals)
    # exact pieces of (85) for h = sign(a.b): E h^2 b^T S b = tr S ; E_b[h L^T b] = sqrt(2/pi) L^T a_hat ; E_a|.|^2 = (2/pi) tr(S)/p
    f85 = (np.trace(St) + (n - 1) * (2 / np.pi) * np.trace(St) / p_) / K
    zcheck(f'(85) kernel h=sign(a.b), p=2,K=3, n={n}', mc, se, f85)
    control(f'(85) with n instead of n-1', mc, se, (np.trace(St) + n * (2 / np.pi) * np.trace(St) / p_) / K)
    control(f'(85) without diagonal term', mc, se, ((n - 1) * (2 / np.pi) * np.trace(St) / p_) / K)
finish()
