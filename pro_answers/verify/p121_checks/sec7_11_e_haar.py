from sec7_11_common import *
from scipy.optimize import brentq
from scipy import integrate
rng = np.random.default_rng(5)

# (76)
N = 2_000_000
rho = 0.6
g = rng.standard_normal(N); qv = rho * g + np.sqrt(1 - rho ** 2) * rng.standard_normal(N)
num = g * np.sign(qv)
zcheck('(76) E[g sign q]/E|g| = Corr(g,q), rho=0.6', num.mean() / np.abs(g).mean(), num.std() / np.sqrt(N) / np.abs(g).mean(), rho, k=4)
sgn = np.sign(g) * np.sign(qv)
control('(76) E[sign g sign q] (arcsine) vs rho', sgn.mean(), sgn.std() / np.sqrt(N), rho)

def Nint(s, f):
    s, f = np.asarray(s, float), np.asarray(f, float)
    x = np.linspace(-60, 60, 60001)
    t = np.exp(x)
    la = np.log1p(2 * t[:, None] * f[None, :] ** 2)
    P = np.exp(-0.5 * la.sum(1))
    S = (s * f / (1 + 2 * t[:, None] * f ** 2)).sum(1)
    return np.trapezoid(np.sqrt(t) * P * S, x) / np.sqrt(np.pi)  # t^{-1/2} dt = t^{1/2} dx

def haar_frames(N, m, d):
    A = rng.standard_normal((N, m, d))
    Qm, Rr = np.linalg.qr(A)
    Qm = Qm * np.sign(np.diagonal(Rr, axis1=1, axis2=2))[:, None, :]
    return Qm

# MC of N(s,f) definition
for (s, f) in [((1.0, 0.4), (0.9, 1.3)), ((0.7, 0.2, 0.5), (1.0, 0.3, 0.6))]:
    s, f = np.array(s), np.array(f)
    Z = rng.standard_normal((2_000_000, len(s)))
    v = (s * f * Z ** 2).sum(1) / np.sqrt((f ** 2 * Z ** 2).sum(1))
    zcheck(f'(77) N(s,f) integral vs MC s={s}', v.mean(), v.std() / np.sqrt(len(v)), Nint(s, f))

# (78)-(79) at small exact sizes (exact in m, n)
for (m, n, s, f) in [(5, 7, (1.0, 0.4), (0.9, 1.3)), (6, 6, (0.7, 0.2, 0.5), (1.0, 0.3, 0.6)), (9, 4, (1.0, 0.2), (1.0, 1.0))]:
    s, f = np.array(s), np.array(f); d = len(s)
    Nn = 400_000
    U = haar_frames(Nn, m, d); V = haar_frames(Nn, n, d)
    G = np.einsum('nik,k,njk->nij', U, s, V)
    Q = np.einsum('nik,k,njk->nij', U, f, V)
    gs = (G * np.sign(Q)).sum((1, 2))
    g1 = np.abs(G).sum((1, 2))
    qn_r = np.linalg.norm(Q, axis=2)
    gr = np.sqrt(n) * ((G * Q).sum(2) / qn_r).sum(1)
    qn_c = np.linalg.norm(Q, axis=1)
    gc = np.sqrt(m) * ((G * Q).sum(1) / qn_c).sum(1)
    cm, cn = chi_mean(m), chi_mean(n)
    Nv = Nint(s, f)
    zcheck(f'(78) E<G,sign Q> m={m} n={n} d={d}', *mean_se(gs), m * n * np.sqrt(2 / np.pi) / (cm * cn) * Nv)
    zcheck(f'(78) E|G|_1 m={m} n={n} d={d}', *mean_se(g1), m * n * np.sqrt(2 / np.pi) / (cm * cn) * m1_quad(s ** 2))
    zcheck(f'(79) E gain_row(Q) m={m} n={n} d={d}', *mean_se(gr), np.sqrt(n) * m / cm * Nv)
    zcheck(f'(79) E gain_col(Q) m={m} n={n} d={d}', *mean_se(gc), np.sqrt(m) * n / cn * Nv)
    rho_ = (s * f).sum() / np.linalg.norm(s) / np.linalg.norm(f)
    if d == 2 and f[0] != f[1] or d == 3:
        a_formula = Nv / m1_quad(s ** 2)
        # ratio of expectations vs frobenius cosine
        a_mc = gs.mean() / g1.mean()
        print(f'  m={m} n={n}: a=N/M1={a_formula:.4f}, MC ratio of expectations={a_mc:.4f}, Frobenius cosine rho={rho_:.4f}')
        sea = np.sqrt((mean_se(gs)[1] / g1.mean()) ** 2 + (a_mc * mean_se(g1)[1] / g1.mean()) ** 2)
        control(f'(78) ratio = Frobenius cosine (m={m},n={n},d={d})', a_mc, sea, rho_)

# NS5 counterexample
ts = np.linspace(0.1, 0.5, 4001)
h = lambda t: p(np.sqrt(1 - t ** 2)) - p(t)
vals = h(ts)
roots = [brentq(h, ts[i], ts[i + 1], xtol=1e-14) for i in range(len(ts) - 1) if vals[i] * vals[i + 1] < 0]
print('  roots t* of p(sqrt(1-t^2))=p(t) in (0.1,0.5):', roots, ' p at roots:', [float(p(np.array(t))) for t in roots])
report('exists t* in (0.1,0.5) with p(sqrt(1-t^2))=p(t)>0', len(roots) > 0 and all(p(np.array(t)) > 0 for t in roots), f'{len(roots)} root(s)')
# validate rank-2 reduction against the executed iteration
for t in roots[:1]:
    s = np.array([np.sqrt(1 - t ** 2), t])
    mm = 200
    U = haar_frames(1, mm, 2)[0]; V = haar_frames(1, mm, 2)[0]
    G = (U * s) @ V.T
    Qfull = ns_matrix(G)
    Qred = (U * p(s / (1 + 1e-7))) @ V.T
    report('rank-2 reduction of executed NS5 matches matrix iteration', np.abs(Qfull - Qred).max() < 1e-10, f'{np.abs(Qfull-Qred).max():.1e}')
for t in roots:
    s = np.array([np.sqrt(1 - t ** 2), t]); f = p(s / (1 + 1e-7))
    M1v = m1_quad(s ** 2)
    a_form = (s.sum()) * chi_mean(2) / (2 * M1v)
    a_gen = Nint(s, f) / M1v
    rho_ = s.sum() / np.sqrt(2)
    print(f'  t*={t:.6f}: f={f}, a formula={a_form:.5f}, a general N/M1={a_gen:.5f}, rho={rho_:.5f}, M1={M1v:.5f} < Echi2/sqrt2={chi_mean(2)/np.sqrt(2):.5f}')
    report(f'a_formula == N/M1 (f equal) at t*={t:.4f} and a>rho', abs(a_form - a_gen) < 1e-6 * 100 and a_form > rho_, f'{a_form:.5f} vs {a_gen:.5f}')
    for m in (250, 500, 1000, 2000):
        reps = {250: 60, 500: 30, 1000: 12, 2000: 6}[m]
        A_, R_, gs_, g1_ = [], [], [], []
        for _ in range(reps):
            U = haar_frames(1, m, 2)[0]; V = haar_frames(1, m, 2)[0]
            G = (U * s) @ V.T
            Q = (U * p(s / (1 + 1e-7))) @ V.T
            g1 = np.abs(G).sum(); gsg = (G * np.sign(Q)).sum()
            A_.append(gsg / g1)
            R_.append((G * Q).sum() / np.linalg.norm(G) / np.linalg.norm(Q))
        a, sea = mean_se(A_); rr, ser = mean_se(R_)
        finite = a_form  # asymptotic
        print(f'    m=n={m}: a MC={a:.5f}+-{sea:.5f} (formula {a_form:.5f}), rho MC={rr:.5f}+-{ser:.5f} (formula {rho_:.5f}); gap a-rho = {a-rr:.5f}')
        if m == 2000:
            zcheck(f'(NS5 counterex) a vs formula t*={t:.4f} m=2000', a, sea, a_form, k=4)
            control(f'(NS5 counterex) a vs Frobenius rho t*={t:.4f} m=2000', a, sea, rho_)
        report(f'a>rho at m={m} (t*={t:.4f})', a - rr > 0.01, f'gap={a-rr:.4f}')

# nonzero entries / rows of NS5 output
for (m, n, K) in [(64, 64, 64), (64, 64, 3), (40, 90, 5), (90, 40, 2)]:
    zeros = 0; minrel = 1.0; minrow = 1.0
    for _ in range(200):
        Z1 = rng.standard_normal((m, K)); Z2 = rng.standard_normal((n, K))
        G = Z1 @ Z2.T
        Q = ns_matrix(G)
        zeros += (Q == 0).sum()
        minrel = min(minrel, np.abs(Q).min() / np.abs(Q).mean())
        minrow = min(minrow, np.linalg.norm(Q, axis=1).min() / np.linalg.norm(Q, axis=1).mean())
    report(f'NS5(G) entries/rows nonzero a.s. m={m},n={n},K={K}', zeros == 0 and minrow > 1e-3, f'exact zeros={zeros}; min|Q_ij|/mean|Q|={minrel:.2e}; min row norm ratio={minrow:.3f}')
# NS5 of sign matrix: cancellations?
for (m, n, d) in [(64, 64, 1), (64, 64, 2), (64, 64, 3), (6, 6, 2), (5, 5, 1)]:
    nz = 0; tot = 0; mx = 0
    for _ in range(300):
        G = rng.standard_normal((m, d)) @ rng.standard_normal((d, n))
        Q = ns_matrix(np.sign(G))
        sc = np.abs(Q).max()
        nz += (np.abs(Q) < 1e-9 * sc).sum(); tot += Q.size
    print(f'  info NS5(sign G) m={m} n={n} d={d}: fraction of entries <1e-9*max: {nz/tot:.4f}')
finish()
