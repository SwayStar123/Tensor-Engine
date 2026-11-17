"""(7.4) rank-one counterexample and a spike-plus-flat row covariance R = I + c 11^T (spike = half the trace)."""
from adamuon_common import *
rng = np.random.default_rng(3)
P1 = float(ns.p(np.array(1.0))) ** 2

# (7.4): G = 1 g^T, Sign rank one, size p(1)^2 exactly; surrogate has diffuse bulk
m = n = 256
K = 256
sz, szs, gn, gns = [], [], [], []
for _ in range(10):
    Z2 = rng.standard_normal((n, K))
    g = rng.standard_normal(K) @ Z2.T * np.sqrt(1.0)  # g_j ~ N(0,K)
    G = np.outer(np.ones(m), g)
    S = np.sign(G)
    U = ns.ns_matrix(S)
    V = ns_fast(ALPHA * G / np.sqrt(K) + BETA * rng.standard_normal((m, n)))
    sz.append(np.sum(U * U))
    szs.append(np.sum(V * V))
    gn.append(np.sum(G * U) / m)
    gns.append(np.sum(G * V) / m)
print(f'(7.4) real size {np.mean(sz):.6f} (p(1)^2={P1:.6f}); surrogate size {np.mean(szs):.2f}; gain real {np.mean(gn):.2f} sur {np.mean(gns):.2f}')
report('(7.4) size = p(1)^2 exactly (rank one)', abs(np.mean(sz) - P1) < 1e-6, f'{np.mean(sz):.8f} vs {P1:.8f}')
report('(7.4) surrogate size far from p(1)^2', np.mean(szs) > 100 * P1, f'{np.mean(szs):.1f}')

# spike + flat: R = I + c 11^T, R_ii=1+c(…): rows a_i = (R^{1/2} Z1)_i
def run(m, K, reps):
    c = (m - 2) / m                                   # spike eigenvalue 1+cm = m-1 = (trace R) / 2 (approx)
    kap = (np.sqrt(1 + c * m) - 1) / m                # R^{1/2} = I + kap 11^T
    Rd = (1 + kap * m) ** 2 - (1 - 0) * 0
    # R_ii = 1 + c
    rho = c / (1 + c)
    sd = np.sqrt(1 + c)                               # entry sd = sqrt(R_ii K) = sd*sqrt(K)
    gam = (2 / np.pi) * (np.arcsin(rho) - rho)        # row-shared noise variance from arcsine
    out = {k: [] for k in ('gr', 'sr', 'gf', 'sf', 'gb', 'sb', 'gF', 'sF')}
    for _ in range(reps):
        Z1 = rng.standard_normal((m, K))
        A = Z1 + kap * np.outer(np.ones(m), np.ones(m) @ Z1)
        Z2 = rng.standard_normal((m, K))
        G = A @ Z2.T
        U = ns_fast(np.sign(G))
        Gu = G / (sd * np.sqrt(K))                    # unit-variance entries
        # flat scalar surrogate: alpha*Gu + beta*E (iid noise), as in 7.2
        Vf = ns_fast(ALPHA * Gu + BETA * rng.standard_normal((m, m)))
        # Bussgang structured surrogate: noise with the exact arcsine row covariance (shared row component)
        w = rng.standard_normal(m)
        noise = np.sqrt(1 - 2 / np.pi - gam) * rng.standard_normal((m, m)) + np.sqrt(gam) * np.outer(np.ones(m), w)
        Vb = ns_fast(ALPHA * Gu + noise)
        # flat unrelated check: R=I Gaussian-equivalence surrogate vs real sign at same shape
        G0 = sample_G(rng, m, m, K)
        U0 = ns_fast(np.sign(G0))
        V0 = ns_fast(ALPHA * G0 / np.sqrt(K) + BETA * rng.standard_normal((m, m)))
        for key, X, GG in (('r', U, G), ('f', Vf, G), ('b', Vb, G), ('F', None, None)):
            pass
        out['gr'].append(np.sum(G * U) / m)
        out['sr'].append(np.sum(U * U))
        out['gf'].append(np.sum(G * Vf) / m)
        out['sf'].append(np.sum(Vf * Vf))
        out['gb'].append(np.sum(G * Vb) / m)
        out['sb'].append(np.sum(Vb * Vb))
        out['gF'].append((np.sum(G0 * U0) / m, np.sum(G0 * V0) / m))
        out['sF'].append((np.sum(U0 * U0), np.sum(V0 * V0)))
    return out


for (m, K, reps) in [(256, 256, 12), (256, 64, 12), (512, 512, 4)]:
    o = run(m, K, reps)
    g = {k: mean_se(o[k]) for k in ('gr', 'sr', 'gf', 'sf', 'gb', 'sb')}
    gF = np.array(o['gF']).mean(0)
    sF = np.array(o['sF']).mean(0)
    print(f'  m=n={m} K={K} spike+flat: gain real {g["gr"][0]:.1f}+-{g["gr"][1]:.1f} | flat-sur {g["gf"][0]:.1f} (rel {g["gf"][0]/g["gr"][0]-1:+.3f}) | Bussgang-sur {g["gb"][0]:.1f} (rel {g["gb"][0]/g["gr"][0]-1:+.3f})')
    print(f'      size real {g["sr"][0]:.2f}+-{g["sr"][1]:.2f} | flat-sur {g["sf"][0]:.2f} (rel {g["sf"][0]/g["sr"][0]-1:+.3f}) | Bussgang-sur {g["sb"][0]:.2f} (rel {g["sb"][0]/g["sr"][0]-1:+.3f})')
    print(f'      flat R=I reference: gain real {gF[0]:.1f} sur {gF[1]:.1f} (rel {gF[1]/gF[0]-1:+.3f}); size real {sF[0]:.2f} sur {sF[1]:.2f} (rel {sF[1]/sF[0]-1:+.3f})')
    report(f'spike+flat m={m},K={K}: flat surrogate size error exceeds flat-R=I error by > 3x',
           abs(g['sf'][0] / g['sr'][0] - 1) > 3 * abs(sF[1] / sF[0] - 1), f'{g["sf"][0]/g["sr"][0]-1:+.3f} vs {sF[1]/sF[0]-1:+.3f}')
finish()
