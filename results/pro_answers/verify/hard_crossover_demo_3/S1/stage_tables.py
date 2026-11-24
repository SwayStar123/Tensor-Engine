"""Signal/noise token tables by fitting stage (declared tables: unigram p, beta_u = sum_y q(y|u)^2, m_u = sum_y q(y|u) p_y).

Token-diagonal ratio-of-expectations form (DETAILS.md T2.2):
  rho2 = P sum p^2 mu^2 / sum p sig^2,  P_G = sum p^2 mu^2 / sum p^3 mu^2,  P_N = sum p sig^2 / sum p^2 sig^2.
stage 0 (uniform softmax):   mu_u^2 = beta_u - 1/V          sig_u^2 = 1 - beta_u
stage 1 (unigram fitted):    mu_u^2 = beta_u - 2 m_u + pi_2  sig_u^2 = 1 - beta_u
stage 2 (bigram fitted for p_u >= p*): mu_u^2 = 0 above the front.
"""
import numpy as np, json
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy").astype(np.float64)
p /= p.sum()
V = len(p)
beta = np.nan_to_num(np.load(SP + "/work/DATA/beta.npy").astype(np.float64), nan=1.0)
tok = np.load(SP + "/work/DATA/tokens.npy", mmap_mode="r")
M = 64_000_000
num, cnt = np.zeros(V), np.zeros(V)
for a in range(0, M, 8_000_000):
    t = np.asarray(tok[a:a + 8_000_001], dtype=np.int64)
    num += np.bincount(t[:-1], weights=p[t[1:]], minlength=V)
    cnt += np.bincount(t[:-1], minlength=V)
m = np.where(cnt > 0, num / np.maximum(cnt, 1), p @ p)
pi2 = p @ p
bc = np.clip(beta - 2 * m + pi2, 0, None)
np.save("beta_c.npy", bc)
P = 262144
out = {}


def stats(mu2, s2, tag):
    S2, S3 = (p ** 2 * mu2).sum(), (p ** 3 * mu2).sum()
    N1, N2 = (p * s2).sum(), (p ** 2 * s2).sum()
    r = {"rho2": P * S2 / N1, "P_G": S2 / S3, "P_N": N1 / N2}
    r["P_in"] = (1 + r["rho2"]) / (r["rho2"] / r["P_G"] + 1 / r["P_N"])
    out[tag] = r
    print(f"{tag:34s} rho2 {r['rho2']:8.2f}  P_G {r['P_G']:7.1f} (h {np.pi/2*r['P_G']-1:6.0f})  P_N {r['P_N']:6.1f}  P_in {r['P_in']:7.1f} (h {np.pi/2*r['P_in']-1:6.0f})")


s2 = 1 - beta
print("sum_u p_u beta_u %.5f  sum p beta_c %.5f (stats2 b1c 0.05523)  pi2 %.5f" % (p @ beta, p @ bc, pi2))
stats(np.clip(beta - 1 / V, 0, None), s2, "stage 0 direct (beta-1/V)")
stats(np.ones(V), s2, "token-blind mean (wv, stage 0)")
stats(bc, s2, "stage 1 direct (beta_c)")
order = np.argsort(-p)
for k in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000):
    mu2 = bc.copy()
    mu2[order[:k]] = 0
    stats(mu2, s2, f"stage 2 front: top {k} fitted (p*={p[order[k]]:.1e})")
json.dump(out, open("stage_tables.json", "w"), indent=1)
