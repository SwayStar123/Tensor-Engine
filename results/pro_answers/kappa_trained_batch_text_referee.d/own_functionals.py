"""Referee: own implementation of the first-step a, b of out.weight and norm.weight from the saved limit Gram of text
seed 300 (gram_dump.py). out.weight: closed form re-derived (Adam-eps factor by own quadrature, all K classes summed
explicitly with the K-D unseen classes as one repeated class). norm.weight: direct Monte Carlo over the width
coordinate law (zeta_S from an eigen-root of Kt_SS, zeta_held's regression on it), no Stein identity. Also a with the
held target integrated over the unigram law (the engine's convention) for comparison with the i.i.d. arm."""
import json
import math
import numpy as np
from scipy import integrate

D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
K, N, H = 50304, 8192, 8192
base = json.load(open(f"{D}/base_50304.json"))
sw, eps, wd, n = base["base"]["out.weight"], base["eps"], base["weight_decay"], 256
LAM = float(n)          # out.weight: lr * n with base lr 1 (author's constants(); checked against the rule string)
ETA = n * sw            # norm.weight: lr n sigma_W
pdf = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def h(t):
    """E[Z^2 / (|Z| + t)], Z ~ N(0,1): the Adam-eps first-step factor (sqrt(2/pi) at t = 0)."""
    return 2 * integrate.quad(lambda x: x * x / (x + t) * pdf(x), 0, 50, limit=400)[0]


win = np.load("win300.npy")
y_s, y_h = win[:256, 1:].ravel(), win[256:, 1:].ravel()
kss = np.load("gram_ss.npy")
khs = np.load("gram_hs.npy")
kaa = np.load("gram_hhdiag.npy")
pi = np.load(f"{D}/data/counts.npy").astype(float)
pi /= pi.sum()
cls, inv = np.unique(y_s, return_inverse=True)
Dn = len(cls)
O = np.zeros((N, Dn))
O[np.arange(N), inv] = 1
# residual vectors r_c = 1/K - 1[y_s = c] (columns), plus r_R = 1/K for the unseen classes
R = 1 / K - O
rR = np.full(N, 1 / K)
KR = kss @ R
quad = np.einsum("sc,sc->c", R, KR)
quadR = rR @ kss @ rR
sc, sR = np.sqrt(quad) / N, math.sqrt(quadR) / N
hc = np.array([h(eps / s) for s in sc])
hR = h(eps / sR)
df = -LAM * hc * (khs @ R) / np.sqrt(quad)            # (H, D) logit change of the seen classes
dfR = -LAM * hR * (khs @ rR) / math.sqrt(quadR)        # (H,) logit change of every unseen class


def a_b(df, dfR, target):
    total = df.sum(1) + (K - Dn) * dfR
    pos = np.searchsorted(cls, target)
    hit = (pos < Dn) & (cls[np.minimum(pos, Dn - 1)] == target)
    own = np.where(hit, df[np.arange(len(target)), np.minimum(pos, Dn - 1)], dfR)
    a = own - total / K
    sq = (df ** 2).sum(1) + (K - Dn) * dfR ** 2
    b = sq / K - total ** 2 / K ** 2
    # integrated over the unigram law: E_y[own] = sum_C pi_c df_c + (1 - pi(C)) dfR
    a_int = df @ pi[cls] + (1 - pi[cls].sum()) * dfR - total / K
    return a, b, a_int


a_out, b_out, a_out_int = a_b(df, dfR, y_h)

# norm.weight by direct MC over the width coordinate law
lam, V = np.linalg.eigh(kss)
keep = lam > 1e-9 * lam.max()
root = V[:, keep] * np.sqrt(lam[keep])                 # zeta_S = root z
C = (khs @ V[:, keep]) / np.sqrt(lam[keep])            # E[zeta_h | z] = C z
del V
rng = np.random.default_rng(11)
S, B = 4096, 256
acc = np.zeros((H, Dn))
accR = np.zeros(H)
norms = []
for _ in range(S // B):
    z = rng.standard_normal((root.shape[1], B))
    zs = root @ z                                      # (N, B)
    m = R.T @ zs                                       # (D, B): m_c = r_c . zeta_S
    mR = rR @ zs                                       # (B,): m for each unseen class
    nm = np.sqrt((m ** 2).sum(0) + (K - Dn) * mR ** 2)
    norms.append(nm)
    zh = C @ z                                         # (H, B)
    acc += zh @ (m / nm).T
    accR += zh @ (mR / nm)
acc /= S
accR /= S
nm = np.concatenate(norms)
t_med = eps * N / (sw * np.median(nm))
hn = h(t_med)
dfn = -ETA * hn * acc
dfnR = -ETA * hn * accR
a_norm, b_coh, a_norm_int = a_b(dfn, dfnR, y_h)
drop = 1 - h2 if (h2 := 2 * integrate.quad(lambda x: (x / (x + t_med)) ** 2 * pdf(x), 0, 50)[0]) else 0
b_perp = (K - 1) / K * sw * sw * n * (h2 + wd ** 2) * kaa
z = np.load(f"{D}/runs/text/batch_300.npz")
print(f"D {Dn}, kept eigen-directions {keep.sum()}, |m| cv {nm.std() / nm.mean():.3f}")
for name, mine, theirs in (("a_out", a_out, z["a_out"]), ("b_out", b_out, z["b_out"]), ("a_norm", a_norm, z["a_norm"]),
                           ("b_norm_coh", b_coh, z["b_norm_coh"]), ("b_perp", b_perp, z["b_perp"])):
    corr = np.corrcoef(mine, theirs)[0, 1]
    print(f"{name}: mine {mine.mean():.6g}  stored {theirs.astype(float).mean():.6g}  ratio {mine.mean() / theirs.mean():.5f}"
          f"  per-token corr {corr:.5f}")
for name, act, it in (("out", a_out, a_out_int), ("norm", a_norm, a_norm_int)):
    print(f"a_{name}: actual next token {act.mean():.5g}, target integrated over unigram law {it.mean():.5g}, "
          f"ratio {act.mean() / it.mean():.3f}")
np.savez("own300.npz", a_out=a_out, b_out=b_out, a_norm=a_norm, b_coh=b_coh, b_perp=b_perp, a_out_int=a_out_int,
         a_norm_int=a_norm_int)
