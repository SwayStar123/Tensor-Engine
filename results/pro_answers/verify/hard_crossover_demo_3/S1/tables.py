"""Declared-table constants for block 0's token readers (unigram, beta, K head block)."""
import numpy as np, json
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy").astype(np.float64)
p = p / p.sum()
beta = np.nan_to_num(np.load(SP + "/work/DATA/beta.npy").astype(np.float64), nan=1.0)
print("V", len(p), "nonzero", (p > 0).sum(), "p_max", p.max(), "1/p_max", 1 / p.max())
pi = lambda k: (p[p > 0] ** k).sum()
print("pi2 %.6g 1/pi2 %.2f  pi3 %.4g  pi2/pi3 %.2f  pi3/pi4 %.2f" % (pi(2), 1 / pi(2), pi(3), pi(2) / pi(3), pi(3) / pi(4)))
print("H nats", -(p[p > 0] * np.log(p[p > 0])).sum())
for g in (0, .25, .5, .75, 1.0):
    print("gamma %.2f: pi_{1-g}/pi_{2-g} = %.1f  h=%.0f" % (g, pi(1 - g) / pi(2 - g), np.pi / 2 * pi(1 - g) / pi(2 - g) - 1))
for P in (1024, 8192, 262144):
    seen = (1 - (1 - p) ** P).sum()
    print("P", P, "N_seen", seen, " tokens with c>=sqrt? P*p>=1:", (P * p >= 1).sum(), " P p>=16:", (P * p >= 16).sum())
ps = np.sort(p)[::-1]
tail = 1 - np.cumsum(ps)
for n in (256, 512, 1024, 2048):
    print("n_res", n, int(np.argmax(ps <= tail / n)))
print("beta: mean_p", (p * beta).sum(), "sum p^2 beta/pi2", (p ** 2 * beta).sum() / pi(2))
# init table-form numbers (ratio of expectations) for a direct read: mu_u^2 = beta_u - 1/V, sigma_u^2 = 1 - beta_u
V = len(p)
mu2 = np.clip(beta - 1 / V, 0, None)
s2 = 1 - beta
P = 262144
rho2 = P * (p ** 2 * mu2).sum() / (p * s2).sum()
PG = (p ** 2 * mu2).sum() / (p ** 3 * mu2).sum()
PN = (p * s2).sum() / (p ** 2 * s2).sum()
print("direct read at init (roe, diagonal K only): rho2 %.1f P_G %.1f P_N %.1f  P_eff %.1f" % (rho2, PG, PN, (1 + rho2) / (rho2 / PG + 1 / PN)))
