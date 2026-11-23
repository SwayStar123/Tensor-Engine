"""Referee: ratio-of-expectations P_eff(P) for the declared bigram law (own code), monotonicity in B at S = 1024,
and the r threshold for a decrease. roe: 1/P_eff = sum_v[E c^3 g_v + E c^2 (1-b_v)] / (P sum_v[E c^2 g_v + E c (1-b_v)])."""
import numpy as np
D = '<scratch>/work/DATA/'
p = np.load(D + 'unigram.npy'); p /= p.sum(); V = len(p)
beta = np.load(D + 'beta.npy'); pi2 = (p ** 2).sum(); beta = np.where(np.isfinite(beta), beta, pi2)
def peff(P, g, rest):
    e1 = P * p; e2 = e1 + P * (P - 1) * p ** 2; e3 = e1 + 3 * P * (P - 1) * p ** 2 + P * (P - 1) * (P - 2) * p ** 3
    return P * (e2 * g + e1 * rest).sum() / (e3 * g + e2 * rest).sum()
g, rest = beta - 1 / V, 1 - beta
print('real bigram law, roe, by B (S=1024):')
for B in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 10**5):
    print(f'  B={B:6d} P_eff {peff(B*1024, g, rest):7.2f}')
print('  limit (b2-pi2/V)/(b3-pi3/V) =', ((p**2*g).sum())/((p**3*g).sum()))
print('real law by P (small P):', [(P, round(peff(P, g, rest), 2)) for P in (1, 2, 8, 32, 64, 128, 256, 512, 1024)])
# uniform share r on Zipf(1): where does dP_eff/dB < 0 at S = 1024 start?
w = np.arange(1, V + 1.0) ** -1.0; q = w / w.sum()
def peff_u(P, r, pp):
    pi2, pi3 = (pp**2).sum(), (pp**3).sum()
    M2 = P + P*(P-1)*pi2; M3 = P + 3*P*(P-1)*pi2 + P*(P-1)*(P-2)*pi3
    return P*(P + r*M2)/(M2 + r*M3)
for pp, name in ((q, 'zipf1'), (p, 'real unigram')):
    print(name, 'pi2', (pp**2).sum())
    for r in (0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.067):
        vals = [peff_u(B*1024, r, pp) for B in (1, 2, 4, 16, 64, 256)]
        print(f'  r={r:7.4f} B=1,2,4,16,64,256:', ' '.join(f'{v:8.1f}' for v in vals))
