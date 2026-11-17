"""(7.14)-(7.16): |M_j - tr T^{2j}| bound and (7.16) feasibility."""
from adamuon_common import *
from numpy.polynomial import chebyshev as Ch
rng = np.random.default_rng(6)
J = 2_000_000
ls = 2 * np.arange(J) + 1


def trT(K, j):
    if K == 1:
        return 1.0
    return float(np.sum(d_mult(K, ls.astype(float)) * a_l(K, ls) ** (2 * j)))


def Mj(m, n, K, N, js=(2, 3)):
    out = {j: [] for j in js}
    B = max(1, min(2000, 4_000_000 // (m * max(n, K))))
    for s in range(0, N, B):
        b = min(B, N - s)
        S = np.sign(rng.standard_normal((b, m, K)) @ rng.standard_normal((b, K, n))) / np.sqrt(m * n)
        T = S @ S.transpose(0, 2, 1) if m <= n else S.transpose(0, 2, 1) @ S
        for j in js:
            out[j].append(np.trace(np.linalg.matrix_power(T, j), axis1=1, axis2=2))
    return {j: np.concatenate(v) for j, v in out.items()}


print('tr T_K^4, tr T_K^6:', {K: (round(trT(K, 2), 6), round(trT(K, 3), 6)) for K in (1, 2, 3, 4, 5)})
for (m, n, K, N) in [(3, 4, 1, 2000), (4, 4, 2, 100000), (10, 10, 3, 40000), (30, 30, 3, 8000), (50, 80, 4, 3000), (200, 200, 3, 400), (100, 100, 8, 800), (6, 40, 2, 50000)]:
    v = Mj(m, n, K, N)
    for j in (2, 3):
        mu, se = v[j].mean(), v[j].std() / np.sqrt(len(v[j]))
        t = trT(K, j)
        bd = j * (j - 1) * (1 / m + 1 / n)
        report(f'(7.14) |M_{j}-trT^{2*j}|<=j(j-1)(1/m+1/n) at (m,n,K)=({m},{n},{K})', abs(mu - t) <= bd + 3 * se, f'M={mu:.5f}+-{se:.5f} trT={t:.5f} |diff|={abs(mu-t):.5f} bound {bd:.5f} ratio {abs(mu-t)/bd:.3f}')
# consistency: M2 formula limit equals tr T^4 = theta_K
print('theta_K (=lim M2 as m,n->inf) vs trT^4:', [(K, round(trT(K, 2), 6)) for K in (2, 3, 4)], ' (theta_2=1/3, theta_3=0.189431)')

# (7.16): polynomial approximation of f(lam)/lam = p(sqrt(lam))^2/lam on [0,1]
def h(lam):
    lam = np.asarray(lam, float)
    out = np.empty_like(lam)
    z = lam < 1e-300
    out[~z] = ns.p(np.sqrt(lam[~z])) ** 2 / lam[~z]
    out[z] = (3.4445 ** 5) ** 2
    return out


Ad2 = (3.4445 ** 5) ** 2
grid = np.concatenate([np.logspace(-14, 0, 40000), np.linspace(0, 1, 40000)])
print(f'h(0)=A^2={Ad2:.1f}; h(1e-5)={h(1e-5):.1f}; h(1e-3)={h(1e-3):.2f}; h(1)={h(1.0):.3f}')
m = 8192
rows = []
for deg in (5, 10, 20, 30, 40, 60, 80):
    x = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))
    c = Ch.chebfit(x, h((x + 1) / 2), deg)
    approx = lambda lam: Ch.chebval(2 * lam - 1, c)
    eps = np.max(np.abs(approx(grid) - h(grid)))
    # monomial coefficients in lam (b_1..b_L with g = sum b_j lam^{j-1}) via exact rational conversion
    from mpmath import mp, mpf, matrix
    mp.dps = 80
    # cheb series in x=2lam-1 -> poly in lam using numpy poly (Chebyshev -> power in x) then substitute
    px = Ch.cheb2poly(c)
    from numpy.polynomial import polynomial as Pn
    pl = np.zeros(1)
    # (2 lam -1)^k expansions in mpmath
    import mpmath
    coef = [mpf(0)] * (deg + 1)
    for k, ck in enumerate(px):
        for i in range(k + 1):
            coef[i] += mpf(float(ck)) * mpmath.binomial(k, i) * mpf(2) ** i * mpf(-1) ** (k - i)
    S = sum(abs(coef[j - 1]) * j * (j - 1) for j in range(2, deg + 2))
    bound = 2 * eps + (1 / m + 1 / m) * float(S)
    rows.append((deg, eps, float(S), bound))
    print(f'  deg {deg}: sup|h-g| eps={eps:.4g}; sum|b_j|j(j-1)={float(S):.3g}; (7.16) bound at m=n=8192: {bound:.3g}  (L_3=4137, L_4=10026)')
best = min(r[3] for r in rows)
report("(7.16) answer's own admission confirmed: NO informative bound (<10% of L_3=4137) at m=8192 for any degree<=80", best >= 413.7, f'best bound {best:.3g} (min over degrees)')
finish()
