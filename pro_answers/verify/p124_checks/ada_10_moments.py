from ada_common import *
import mpmath as mp
from scipy import special
rng = np.random.default_rng(61)
K = 3
def mu_j(j):
    s = mp.mpf(0); lam = mp.mpf(1)/2
    for r in range(0, 400000):
        l = 2*r+1
        if r > 0: lam = lam*(-1)*(mp.mpf(1)/2+r-1)/(2+r-1)
        s += (2*l+1)*lam**(2*j)
        if r > 2000 and j >= 2: break
    return float(s)
mus = {j: mu_j(j) for j in (2, 3)}
print("mu_2=%.8f mu_3=%.8f (K=3; kappa_3=%.8f)" % (mus[2], mus[3], 0.18943053))
for m, N in [(64, 3000), (256, 600), (1024, 40)]:
    n = m
    acc = {2: [], 3: []}
    for _ in range(N):
        S = np.sign(rng.standard_normal((m, K))@rng.standard_normal((K, n)))/np.sqrt(m*n)
        ev = np.linalg.eigvalsh(S@S.T)
        for j in (2, 3): acc[j].append((ev**j).sum())
    for j in (2, 3):
        M = np.mean(acc[j]); se = np.std(acc[j])/np.sqrt(N)
        bound = j*(j-1)*(1/m+1/n)
        dev = abs(M-mus[j])
        check("(66) |M_j-mu_j| <= j(j-1)(1/m+1/n), j=%d m=n=%d K=3" % (j, m), dev <= bound, "M_j=%.6f+-%.1e mu_j=%.6f dev=%.5f bound=%.5f (dev/bound=%.3f) sign of M-mu: %+.5f" % (M, se, mus[j], dev, bound, dev/bound, M-mus[j]))
finish()
