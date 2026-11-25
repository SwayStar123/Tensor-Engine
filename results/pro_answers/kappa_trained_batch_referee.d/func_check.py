"""Independent direct simulation of the first Adam step's a, b (out.weight, norm.weight) given the limit Gram,
against functionals.py's closed forms (Prop F + Lemma E; Stein), and the finite-shape b of the gain at n = 256."""
import sys, json, math
import numpy as np, torch
sys.path.insert(0, "/home/user/wt-strata"); sys.path.insert(0, "/tmp/claude-0/ref_strata")
import functionals as fn, run_batch as rb
from gram import DenseRecursion, law_from_base
torch.set_num_threads(2)
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/"
counts = np.load(D + "data/counts.npy").astype(np.float64)
law = torch.tensor(counts / counts.sum()); K = len(law)
base = json.load(open(D + "base_50304.json")); const = rb.constants(base)
rows, P = int(sys.argv[1]), 32
gen = torch.Generator().manual_seed(int(sys.argv[2]))
draw = lambda r: torch.multinomial(law, r * P, True, generator=gen).reshape(r, P)
ids_s, y_s, ids_h = draw(rows), draw(rows), draw(rows)
rec = DenseRecursion(law_from_base(base["base"], 256, 4, 704), 256)
gram, info = rec(ids_s, ids_h, gen)
N = ids_s.numel(); ys = y_s.reshape(-1)
con = fn.contractions(gram, ys)
a_o, b_o, d_o = fn.out_weight(con, K, N, law, const["lam_lr"], const["eps"])
a_n, b_c, b_p, d_n = fn.norm_weight(con, K, N, law, const["eta"], const["sigma_w"], const["vn"], const["lam_decay"],
                                    const["eps"], gram["hh_diag"], 20000, torch.Generator().manual_seed(5))
print("closed: a_out %.5f b_out %.4f a_norm %.6f b_coh %.3e b_perp %.5f D %d" % (a_o.mean(), b_o.mean(), a_n.mean(), b_c.mean(), b_p.mean(), d_o["D"]), flush=True)
# ---- direct simulation (own code) ----
kss, khs = gram["ss"], gram["hs"]
lam, vec = torch.linalg.eigh(kss)
keep = lam > 1e-9 * lam.max()
root = vec[:, keep] * lam[keep].sqrt()                       # zeta_S = root @ g
proj = khs @ (vec[:, keep] / lam[keep].sqrt())               # zeta_H mean part = proj @ g  (Kt_HS Kt_SS^+ zeta_S)
classes = torch.unique(ys); Dn = len(classes)
onehot = (ys[None, :] == classes[:, None]).double()          # D x N
L = torch.cat([1.0 / K - onehot, torch.full((1, N), 1.0 / K, dtype=torch.float64)])   # residual weights, last row = rest
pi = law[classes]; pi_rest = 1 - pi.sum()
eps, sw, lamd = const["eps"], const["sigma_w"], const["lam_decay"]
nsim, chunk = int(sys.argv[3]), 20000
g2 = torch.Generator().manual_seed(11)
fo = torch.zeros(len(khs), Dn + 1, dtype=torch.float64); fnm = torch.zeros(len(khs), Dn + 1, dtype=torch.float64)
done = 0
while done < nsim:
    g = torch.randn(root.shape[1], chunk, generator=g2, dtype=torch.float64)
    zs, zh = root @ g, proj @ g                                # N x c, H x c
    G = L @ zs / N                                             # gradient per class row per coordinate
    psi = G / (G.abs() + eps)
    fo -= zh @ psi.T                                           # sum_i psi_ci zeta_ai  (lr 1; scaled by 256/nsim later)
    m = L @ zs                                                 # m_c (D+1 rows; last row = M_R / K)
    w = torch.randn(Dn + 1, chunk, generator=g2, dtype=torch.float64)
    w[-1] *= math.sqrt(K - Dn)                                 # aggregate of the K - D rest rows (unit-variance units)
    gg = (w * m).sum(0) * sw / N
    psig = gg / (gg.abs() + eps)
    wc = w.clone(); wc[-1] /= (K - Dn)                         # E[W_ci | sum] for one rest class
    fnm -= zh @ (wc * psig).T
    done += chunk
fo *= 256 / nsim; fnm *= 256 * sw / nsim
def ab(f):
    fc, fr = f[:, :Dn], f[:, Dn]
    a = (fc @ (pi - 1 / K)) + fr * (pi_rest - (K - Dn) / K)
    s1 = fc.pow(2).sum(1) + (K - Dn) * fr.pow(2); s0 = fc.sum(1) + (K - Dn) * fr
    return a, s1 / K - (s0 / K).pow(2)
ad, bd = ab(fo); an, _ = ab(fnm)
print("direct: a_out %.5f b_out %.4f a_norm %.6f  (nsim %d)" % (ad.mean(), bd.mean(), an.mean(), nsim), flush=True)
print("per-token corr a_out", float(np.corrcoef(ad.numpy(), a_o.numpy())[0, 1]), "a_norm", float(np.corrcoef(an.numpy(), a_n.numpy())[0, 1]))
# ---- finite-shape gain b at n = 256: full K readout, zeta drawn at n = 256 from the Gram ----
bs = []
for rep in range(6):
    g = torch.randn(root.shape[1], 256, generator=g2, dtype=torch.float64)
    zs, zh = root @ g, proj @ g
    zh = zh + torch.randn_like(zh) * (gram["hh_diag"] - (proj * proj).sum(1)).clamp_min(0).sqrt()[:, None]  # full marginal
    W = torch.randn(K, 256, generator=g2, dtype=torch.float64) * sw
    r = torch.full((N, K), 1.0 / K, dtype=torch.float64); r[torch.arange(N), ys] -= 1
    grad = ((r @ W) * zs).sum(0) / N                           # d L / d gain_i
    psi = grad / (grad.abs() + eps)
    fd = -(zh * (psi + lamd)[None]) @ W.T                      # H x K, lr 1
    b = (fd.pow(2).sum(1) / K - (fd.sum(1) / K).pow(2))
    bs.append(float(b.mean()))
print("finite n=256 gain b (direct, full K) %.5f  vs engine b_coh+b_perp %.5f  ratio %.4f  (K-1)/(K-1-D) %.4f" %
      (np.mean(bs), float((b_c + b_p).mean()), np.mean(bs) / float((b_c + b_p).mean()), (K - 1) / (K - 1 - Dn)))
