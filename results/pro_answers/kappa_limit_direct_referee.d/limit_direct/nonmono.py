# d Att_(2,30) / d C_(3,7) on the step row (r=32), pathwise forward-mode derivative of the law (explicit term is
# exactly 0 here: A_2a = 0 for a in {3,7}). C = I (layer 0, distinct ids) and C = N(K_2) of my limit recursion.
import sys, math, torch
import torch.autograd.forward_ad as fwAD
sys.path.insert(0, "results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import *
r = R
mask = torch.ones(r, r, dtype=torch.bool).tril()
def Y_of(L, dL, C, n, gen, batch=1000):
    vals = []
    for i in range(0, n, batch):
        zk = torch.randn(batch, r, D, generator=gen, dtype=torch.float64)
        zq = torch.randn(batch, HEADS, r, D, generator=gen, dtype=torch.float64)
        with fwAD.dual_level():
            Ld = fwAD.make_dual(L, dL)
            q, k = Ld @ zq, Ld @ zk
            q = q * D**0.5 / q.norm(dim=-1, keepdim=True)
            k = k * D**0.5 / k.norm(dim=-1, keepdim=True)
            qt = rope_row(q)
            kt = rope_row(k)
            s = qt @ kt[:, None].transpose(-1, -2) / D**0.5
            A = torch.softmax(s.masked_fill(~mask, -math.inf), -1)
            Y = (A @ C @ A.transpose(-1, -2)).mean(1)
            vals.append(fwAD.unpack_dual(Y).tangent[:, 2, 30].clone())
    return torch.cat(vals)
def chol_tangent(C, delta):
    L = torch.linalg.cholesky(C)
    Li = torch.linalg.inv(L)
    M = Li @ delta @ Li.T
    Phi = M.tril(); Phi.diagonal().mul_(0.5)
    return L, L @ Phi
delta = torch.zeros(r, r, dtype=torch.float64); delta[3, 7] = delta[7, 3] = 1
n = int(sys.argv[1])
g = torch.Generator().manual_seed(9)
Cs = {"I": torch.eye(r, dtype=torch.float64)}
K = pattern_K0(())
K = K + att_samples(N(K), 4000, torch.Generator().manual_seed(1)).mean(0); K = K + G(N(K))
Cs["N(K_2)"] = N(K)[:r, :r]
for name, C in Cs.items():
    L, dL = chol_tangent(C, delta)
    v = Y_of(L, dL, C, n, g)
    print(name, "d Att_(2,30)/d C_(3,7) = %.3e +- %.2e" % (v.mean(), v.std() / n**0.5), flush=True)
