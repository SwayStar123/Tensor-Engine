# Lemma A1 (Price form) vs an independent pathwise (reparameterisation, autograd) derivative of Att along delta.
# Reduced size: two rows of r=8 positions (T=16), head_dim 64, 4 query heads per KV group, engine RoPE.
# A1's derivation (Price's theorem + chain rule through QK-norm, RoPE, softmax) is pointwise in the row length, so a
# check at r=8 exercises every term the r=32 statement has.
import sys, math, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine.primitives.rope import rotary
torch.set_num_threads(1)
r, D, H = 8, 64, 4
T = 2 * r
pos = torch.arange(T) % r
row = torch.arange(T) // r
same = row[:, None] == row[None, :]
causal = same & (torch.arange(T)[None, :] <= torch.arange(T)[:, None]) & same
mask = causal

def rot(x, inverse=False):
    """x (..., T, D): rotate each position by its in-row angle (engine rotary on (batch, seq=r, 1, D))."""
    shp = x.shape
    y = x.reshape(-1, 2, r, D).reshape(-1, r, 1, D)
    y = rotary(y, inverse=inverse)
    return y.reshape(shp)

def weights(q, k):
    qh = q * D**0.5 / q.norm(dim=-1, keepdim=True)
    kh = k * D**0.5 / k.norm(dim=-1, keepdim=True)
    qt, kt = rot(qh), rot(kh)
    s = qt @ kt.unsqueeze(1).transpose(-1, -2) / D**0.5
    A = torch.softmax(s.masked_fill(~mask, -math.inf), -1)
    return A, qt, kt

g = torch.Generator().manual_seed(5)
# a random correlation matrix with nonnegative entries, PD
X = torch.rand(T, 40, generator=g, dtype=torch.float64) + 0.3 * torch.randn(T, 40, generator=g, dtype=torch.float64)
C = X @ X.T
d = C.diagonal().sqrt(); C = C / d[:, None] / d[None, :]
C = 0.8 * C + 0.2 * torch.eye(T, dtype=torch.float64)
delta = torch.randn(T, T, generator=g, dtype=torch.float64); delta = (delta + delta.T) / 2
delta.fill_diagonal_(0)
print("lambda_min C", torch.linalg.eigvalsh(C).min().item())

def pathwise(nsamp, gen, batch=200):
    outs = []
    for i in range(0, nsamp, batch):
        t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        Ct = C + t * delta
        L = torch.linalg.cholesky(Ct)
        zk = torch.randn(batch, T, D, generator=gen, dtype=torch.float64)
        zq = torch.randn(batch, H, T, D, generator=gen, dtype=torch.float64)
        A, _, _ = weights(L @ zq, L @ zk)
        Y = (A @ Ct @ A.transpose(-1, -2)).mean(1)          # (batch, T, T)
        J = torch.zeros(batch, T, T, dtype=torch.float64)
        for u in range(T):
            for v in range(u, T):
                gr, = torch.autograd.grad(Y[:, u, v].sum(), t, retain_graph=True)
                # per-sample derivative needs per-sample grads: use jacobian trick below instead
        outs.append(None)
    return outs

def pathwise_fast(nsamp, gen, batch=100):
    """Per-sample d/dt Y via forward-mode (dual numbers)."""
    import torch.autograd.forward_ad as fwAD
    res = []
    Lc = torch.linalg.cholesky(C)
    # dL for d/dt chol(C + t delta): L Phi(L^-1 delta L^-T), Phi lower half with halved diagonal
    Li = torch.linalg.inv(Lc)
    M = Li @ delta @ Li.T
    Phi = M.tril(); Phi.diagonal().mul_(0.5)
    dL = Lc @ Phi
    for i in range(0, nsamp, batch):
        zk = torch.randn(batch, T, D, generator=gen, dtype=torch.float64)
        zq = torch.randn(batch, H, T, D, generator=gen, dtype=torch.float64)
        with fwAD.dual_level():
            L = fwAD.make_dual(Lc, dL)
            Ct = C if LAW_ONLY else fwAD.make_dual(C, delta)
            A, _, _ = weights(L @ zq, L @ zk)
            Y = (A @ Ct @ A.transpose(-1, -2)).mean(1)
            res.append(fwAD.unpack_dual(Y).tangent.clone())
    return torch.cat(res)

def price(nsamp, gen, batch=50, swap_q=False):
    Lc = torch.linalg.cholesky(C)
    res = []
    eye = torch.eye(D, dtype=torch.float64)
    for i in range(0, nsamp, batch):
        zk = torch.randn(batch, T, D, generator=gen, dtype=torch.float64)
        zq = torch.randn(batch, H, T, D, generator=gen, dtype=torch.float64)
        q, k = Lc @ zq, Lc @ zk
        A, qt, kt = weights(q, k)                 # A (b,H,T,T), qt (b,H,T,D), kt (b,T,D)
        qn, kn = q.norm(dim=-1), k.norm(dim=-1)   # (b,H,T), (b,T)
        uq, uk = q / qn[..., None], k / kn[..., None]
        # D_us = A_us P_{q_u} R_u^T (kt_s - sum_j A_uj kt_j) / |q_u|
        w = kt[:, None, None, :, :] - (A @ kt[:, None])[:, :, :, None, :]          # (b,H,u,s,D)
        w = rot(w.transpose(-2, -3).contiguous(), inverse=True).transpose(-2, -3)  # R_u^T along u
        w = w - (w * uq[:, :, :, None, :]).sum(-1, keepdim=True) * uq[:, :, :, None, :]
        Dv = A[..., None] * w / qn[:, :, :, None, None]
        # g_ua = P_{k_a} R_a^T qt_u / |k_a|
        gq = qt[:, :, :, None, :].expand(-1, -1, -1, T, -1).contiguous()          # (b,H,u,a,D)
        gq = rot(gq, inverse=True)                                                 # R_a^T along a
        gq = gq - (gq * uk[:, None, None]).sum(-1, keepdim=True) * uk[:, None, None]
        gq = gq / kn[:, None, None, :, None]
        ACAt = A @ C @ A.transpose(-1, -2)                                         # (b,H,u,v)
        CAt = C @ A.transpose(-1, -2)                                              # (b,H,a,v)
        AC = A @ C                                                                 # (b,H,u,b)
        expl = A @ delta @ A.transpose(-1, -2)
        qterm = delta * torch.einsum('bhusd,bhvtd,st->bhuv', Dv, Dv, C)
        qterm = qterm * (1 - torch.eye(T, dtype=torch.float64))
        GG = torch.einsum('bhuad,bhvcd->bhuavc', gq, gq)                          # <g_ua, g_vc>
        m = (C[None, None, None, :, None, :] - CAt.transpose(-1, -2)[:, :, None, :, :, None].permute(0, 1, 2, 3, 4, 5)
             * 0)  # placeholder, replaced below
        # m_{u a v c} = C_ac - (CA^T)_{a v} - (AC)_{u c} + (ACA^T)_{uv}
        m = (C[None, None, None, :, None, :]
             - CAt[:, :, None, :, :, None]
             - AC[:, :, :, None, None, :]
             + ACAt[:, :, :, None, :, None])
        kcross = torch.einsum('ac,bhua,bhvc,bhuavc->bhuv', delta, A, A, m * GG)
        # same-u: (1/2) sum_{a,c} delta_ac A_ua A_uc (2 ACAt_uv - CAt_av - CAt_cv) <g_ua, g_uc>
        GGu = torch.einsum('bhuad,bhucd->bhuac', gq, gq)
        W = delta[None, None, None] * A[..., :, None] * A[..., None, :] * GGu       # (b,H,u,a,c)
        S0 = W.sum((-1, -2))                                                       # sum_ac W
        Sa = W.sum(-1)                                                             # (b,H,u,a)
        Sc = W.sum(-2)
        ksame_u = 0.5 * (2 * ACAt * S0[..., None] - Sa @ CAt - Sc @ CAt)          # (b,H,u,v)
        ksame = ksame_u + ksame_u.transpose(-1, -2)
        tot = expl + qterm + kcross + ksame
        if swap_q:
            tot = tot + qterm
        res.append(torch.stack([tot.mean(1), expl.mean(1), qterm.mean(1), kcross.mean(1), ksame.mean(1)], 1))
    return torch.cat(res)

LAW_ONLY = len(sys.argv) > 2
if __name__ == "__main__":
    n = int(sys.argv[1])
    P = pathwise_fast(n, torch.Generator().manual_seed(11))
    Q = price(n, torch.Generator().manual_seed(12))
    pm, ps = P.mean(0), P.std(0) / n**0.5
    lawsum = Q[:, 0] - Q[:, 1] if LAW_ONLY else Q[:, 0]
    qm, qs = lawsum.mean(0), lawsum.std(0) / n**0.5
    iu = torch.triu_indices(T, T)
    z = ((pm - qm) / (ps**2 + qs**2).sqrt())[iu[0], iu[1]]
    z = z[torch.isfinite(z)]
    print("entries", z.numel(), "mean z", z.mean().item(), "rms z", z.pow(2).mean().sqrt().item(), "max |z|", z.abs().max().item())
    qt = Q[:, 2].mean(0)
    z2 = ((pm - qm - qt) / (ps**2 + qs**2).sqrt())[iu[0], iu[1]]
    z2 = z2[torch.isfinite(z2)]
    for j, nm in ((3, "k cross"), (4, "k same")):
        zz = ((pm - qm + Q[:, j].mean(0)) / (ps**2 + qs**2).sqrt())[iu[0], iu[1]]
        zz = zz[torch.isfinite(zz)]
        print("if the", nm, "term were omitted: rms z", zz.pow(2).mean().sqrt().item())
    print("if the q-row term were doubled ('u<->v' applied to it): rms z", z2.pow(2).mean().sqrt().item())
    zero = ((pm - Q[:, 1].mean(0)) / (ps**2 + Q[:, 1].std(0)**2 / n).sqrt())[iu[0], iu[1]]
    zero = zero[torch.isfinite(zero)]
    print("explicit term alone: rms z", zero.pow(2).mean().sqrt().item())
    for (u, v) in [(3, 5), (12, 4), (15, 15), (10, 13), (7, 7)]:
        print((u, v), "pathwise %.5f+-%.5f  price %.5f+-%.5f  [expl %.5f q %.5f kx %.5f ks %.5f]" % (
            pm[u, v], ps[u, v], qm[u, v], qs[u, v], *[Q[:, j].mean(0)[u, v].item() for j in range(1, 5)]))
    # non-monotonicity spot check at this size: d Att_(2,6)/d C_(3,5) style entries, sign of explicit+law
