"""P118 Theorem 16/17 check: the attention W_o SGD b-gap n(b_exec/b_lim - 1) ~ 105 of referee/p114/xarch2.py, split into
O(1/n) kernel-fluctuation terms computed from the population head law (no executed network), plus readout-side terms.
Usage: python th16.py [WORKTREE] [HEADS]   (default /home/user/wt-p114ref, 1_000_000)."""
import math
import sys
import numpy as np
import torch
from torch.func import jacfwd

WT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/wt-p114ref"
HEADS = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
sys.path.insert(0, f"{WT}/referee/p114")
from net import Net  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
gen = torch.Generator().manual_seed(2026)
proto = Net(["attn"], 8, 1, seed=0)
Bq, T, K, DH, EPS = proto.B + 1, proto.T, proto.K, proto.dh, proto.eps
B, M = proto.B, (proto.B + 1) * proto.T
X = proto.X.reshape(M, 6)
Q0 = X @ X.T / 6                                     # population Gram of x0 = W0 X
r0 = proto.r0.reshape(M, K)
H0 = torch.eye(K) / K - 1 / K ** 2
HELD, TRAIN = slice(B * T, M), slice(0, B * T)
RR = r0[TRAIN] @ H0 @ r0[TRAIN].T / (B * T) ** 2     # Q in b(k) = mean_t k_t^T RR k_t (block-diagonal over held t)
CHUNK = 50_000


def Z_heads(Sg, xi):
    """Per-head Z_h[a, b] = o_{h,a} . o_{h,b} / d_h at input Gram X Sg X^T / 6 (Sg = I: population), noise xi (H,3,d_h,M)."""
    Qn = X @ Sg @ X.T / 6
    s0 = torch.sqrt(Qn.diag() + EPS)
    L = torch.linalg.cholesky(Qn / torch.outer(s0, s0) + 1e-12 * torch.eye(M))
    H = xi.shape[0]
    q, k, v = ((xi[:, i] @ L.T).transpose(1, 2).reshape(H, Bq, T, DH) for i in range(3))
    sc = torch.einsum("hbtd,hbud->hbtu", q, k) / DH
    sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    o = torch.einsum("hbtu,hbud->hbtd", torch.softmax(sc, -1), v).reshape(H, M, DH)
    return torch.einsum("hmc,hpc->hmp", o, o) / DH


def noise(H):
    return torch.randn(H, 3, DH, M, generator=gen)


def b_of(k):                                          # (10.1)-(10.2) b for the held x train kernel block
    return torch.einsum("tu,uv,tv->", k, RR, k) / T


def qform_cov(D, C):
    """E[dk^T Q dk] for dk = D g (D: (T, BT, p)), Cov g = C (p, p)."""
    return torch.einsum("tup,pq,tvq,uv->", D, C, D, RR) / T


# ---- population limit
I6 = torch.eye(6)
mu = sum(Z_heads(I6, noise(CHUNK)).sum(0) for _ in range(HEADS // CHUNK)) / (HEADS // CHUNK * CHUNK)
G = Q0 + mu                                          # limit Gram of x = x0 + W_o o
s = torch.sqrt(G.diag() + EPS)
klim = mu / torch.outer(s, s)
kl = klim[HELD, TRAIN]
b_lim = b_of(kl)
print(f"b_lim (population, heads={HEADS}) = {b_lim:.5g}   [xarch2 seed-mean: 1.392e-05, 1.444e-05, 1.423e-05]")


def dk_full(dA, dGdiag):
    """Linearised kernel change (held x train) from dA (.., M, M) and d diag Gram (.., M); s responds to the Gram."""
    num = dA[..., HELD, TRAIN] / torch.outer(s[HELD], s[TRAIN])
    rel = dGdiag / s ** 2
    return num - kl / 2 * (rel[..., HELD, None] + rel[..., None, TRAIN])


# ---- (i) head fluctuation: n Cov(A) = d_h Cov(Z)
qf, qx = [], []
for _ in range(HEADS // CHUNK):
    dZ = Z_heads(I6, noise(CHUNK)) - mu
    fixed = dZ[:, HELD, TRAIN] / torch.outer(s[HELD], s[TRAIN])
    full = dk_full(dZ, torch.diagonal(dZ, dim1=-2, dim2=-1))
    qf.append(torch.einsum("htu,uv,htv->h", fixed, RR, fixed) / T)
    qx.append(torch.einsum("htu,uv,htv->h", full, RR, full) / T)
terms = {}
for name, q in (("head, fixed normaliser", torch.cat(qf)), ("head, normaliser responds", torch.cat(qx))):
    terms[name] = (DH * q.mean() / b_lim, DH * q.std() / math.sqrt(len(q)) / b_lim)
muQmu = b_of(mu[HELD, TRAIN])
# ratio tr(Q Sigma_Z) / mu^T Q mu in the raw-Z quadratic form (normaliser held fixed: same Q up to the s weights)
Zq = []
for _ in range(max(1, HEADS // CHUNK // 4)):
    dZ = (Z_heads(I6, noise(CHUNK)) - mu)[:, HELD, TRAIN]
    Zq.append(torch.einsum("htu,uv,htv->h", dZ, RR, dZ) / T)
Zq = torch.cat(Zq)
print(f"raw-Z ratio tr(Q Sigma_Z)/mu^T Q mu = {Zq.mean() / muQmu:.4f} ± {Zq.std() / math.sqrt(len(Zq)) / muQmu:.4f} "
      f"(x d_h = {DH * Zq.mean() / muQmu:.2f}; the claim needs 13.125 / 105)")

# ---- (ii) W_o's own Gaussian rows (Theorem 17 C C + C C): n Cov(YY_tt, YY_uu) = 2 mu_tu^2, diag of the Gram only
Dg = torch.stack([dk_full(torch.zeros(M, M), torch.eye(M)[p]) for p in range(M)], -1)   # (T, BT, M)
terms["W_o rows (Thm 17 Wishart)"] = (qform_cov(Dg, 2 * mu ** 2) / b_lim, 0.0)
# ---- (iii) x0-y cross term: n Cov(2 cross_tt, 2 cross_uu) = 4 Q0_tu mu_tu
terms["x0 . W_o o cross"] = (qform_cov(Dg, 4 * Q0 * mu) / b_lim, 0.0)

# ---- (iv) input Gram (W0 Wishart): dSg sym, n Var diag 2, off-diag 1; moves the head law (Jacobian) and x0's Gram
iu = torch.triu_indices(6, 6)
var_e = torch.where(iu[0] == iu[1], 2.0, 1.0)


def sym(e):
    E = torch.zeros(6, 6).index_put((iu[0], iu[1]), e)
    return E + E.T - torch.diag(E.diag())


def dk_input(e, xi):
    Sg = I6 + sym(e)
    A = Z_heads(Sg, xi).mean(0)
    Gd = torch.diagonal(X @ Sg @ X.T / 6 + A)
    return torch.stack([dk_full(A - mu, Gd - G.diag()), (A - mu)[HELD, TRAIN] / torch.outer(s[HELD], s[TRAIN])])


Js = []
for _ in range(max(8, HEADS // CHUNK // 4)):
    xi = noise(CHUNK // 2)
    Js.append(jacfwd(lambda e: dk_input(e, xi))(torch.zeros(len(var_e))))    # (2, T, BT, 21)
Js = torch.stack(Js)


def c_input(J, which):
    return qform_cov(J[which], torch.diag(var_e)) / b_lim


for which, name in ((0, "input Gram (W0 Wishart), normaliser responds"), (1, "input Gram via heads only, fixed norm")):
    c = c_input(Js.mean(0), which)
    jk = torch.stack([c_input((Js.sum(0) - Js[i]) / (len(Js) - 1), which) for i in range(len(Js))])
    terms[name] = (c, math.sqrt((len(Js) - 1) * jk.var(unbiased=False)))

# ---- readout side (analytic, exact at leading order): R Wishart and the final-RMSNorm projection
terms["readout R Wishart (= K for v perp 1)"] = (torch.tensor(float(K)), 0.0)
rho = G.diag() / s ** 2
pi = (rho[:, None] + rho[None, :] - G ** 2 / torch.outer(s, s) ** 2)[HELD, TRAIN]
terms["final-RMSNorm projection (kernel bias)"] = (-2 * torch.einsum("tu,uv,tv->", kl * pi, RR, kl) / T / b_lim, 0.0)

print("\nO(1/n) coefficients c = n (b - b_lim) / b_lim:")
for name, (c, se) in terms.items():
    print(f"   {name:46s} {float(c):8.2f} ± {float(se):.2f}")
keys = ["head, normaliser responds", "W_o rows (Thm 17 Wishart)", "x0 . W_o o cross",
        "input Gram (W0 Wishart), normaliser responds"]
tot = sum(float(terms[k][0]) for k in keys)
tse = math.sqrt(sum(float(terms[k][1]) ** 2 for k in keys))
print(f"   kernel-fluctuation total (per-seed formula gap)  {tot:8.2f} ± {tse:.2f}")
ro = sum(float(terms[k][0]) for k in list(terms)[-2:])
print(f"   + readout R and projection                       {tot + ro:8.2f} ± {tse:.2f}")
print("   measured n(b_exec/b_lim - 1): 110.0±12.6, 108.8±15.3, 99.8±27.3 (n = 128, 256, 512)")
