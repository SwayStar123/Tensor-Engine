"""(7.1)-(7.3) mixed-resolvent overlap real vs surrogate; NS5 gain/size real vs surrogate."""
from adamuon_common import *
rng = np.random.default_rng(2)


def overlap(H, W, rho):
    m = H.shape[0]
    return np.sum(np.linalg.solve(rho * np.eye(m) + H @ H.T, H) * W) / m


print('--- overlap (1/m)<(rho I+HH^T)^-1 H, W>, W=G/sqrt(nK), m=n=K')
ov = {}
for rho in (1.0, 0.1):
    prev = None
    for m, reps in ((100, 100), (200, 60), (400, 24), (800, 6)):
        a, b = [], []
        for _ in range(reps):
            G = sample_G(rng, m, m, m)
            W = G / np.sqrt(m * m)
            E = rng.standard_normal((m, m))
            a.append(overlap(np.sign(G) / np.sqrt(m), W, rho))
            b.append(overlap((ALPHA * G / np.sqrt(m) + BETA * E) / np.sqrt(m), W, rho))
        (ma, sa), (mb, sb) = mean_se(a), mean_se(b)
        ov[(rho, m)] = (ma, sa, mb, sb)
        print(f'  rho={rho} m={m}: real {ma:.5f}+-{sa:.5f}  surrogate {mb:.5f}+-{sb:.5f}  diff {mb-ma:+.5f} z={(mb-ma)/np.hypot(sa,sb):+.1f} rel {mb/ma-1:+.4f}')
for rho in (1.0, 0.1):
    d = [abs(ov[(rho, m)][2] - ov[(rho, m)][0]) for m in (100, 200, 400, 800)]
    report(f'(7.2/7.3) overlap |surrogate-real| shrinks with m (rho={rho})', d[3] < d[0], ' '.join(f'{x:.5f}' for x in d))
    ma, sa, mb, sb = ov[(rho, 800)]
    report(f'(7.2/7.3) overlap agree within 2% at m=800 (rho={rho})', abs(mb / ma - 1) < 0.02, f'rel {mb/ma-1:+.4f}')

print('--- NS5 gain <G,U>/sqrt(mn) and size ||U||_F^2: real vs surrogate-matrix')
for (m, K, reps) in [(256, 256, 20), (1024, 1024, 4), (256, 64, 20), (1024, 256, 4)]:
    r = {k: [] for k in ('gr', 'sr', 'gs', 'ss')}
    for _ in range(reps):
        G = sample_G(rng, m, m, K)
        E = rng.standard_normal((m, m))
        U = ns_fast(np.sign(G))
        V = ns_fast(ALPHA * G / np.sqrt(K) + BETA * E)
        r['gr'].append(np.sum(G * U) / m)
        r['sr'].append(np.sum(U * U))
        r['gs'].append(np.sum(G * V) / m)
        r['ss'].append(np.sum(V * V))
    (g1, e1), (g2, e2), (s1, f1), (s2, f2) = (mean_se(r[k]) for k in ('gr', 'gs', 'sr', 'ss'))
    print(f'  m=n={m} K={K}: gain real {g1:.2f}+-{e1:.2f} sur {g2:.2f}+-{e2:.2f} rel {g2/g1-1:+.3f} | size real {s1:.2f}+-{f1:.2f} sur {s2:.2f}+-{f2:.2f} rel {s2/s1-1:+.3f}')
    report(f'surrogate NS5 gain within 5% of real, m={m},K={K}', abs(g2 / g1 - 1) < 0.05, f'{g2/g1-1:+.3f}')
    report(f'surrogate NS5 size within 5% of real, m={m},K={K}', abs(s2 / s1 - 1) < 0.05, f'{s2/s1-1:+.3f}')
finish()
