"""Pattern (15, 0) trajectory of the limit recursion (N_TRAJ groups per attention layer), the gradient g_l of the
target-averaged a_out with respect to each attention layer's output (pathwise, Cholesky reparametrisation, common
random numbers), and per layer: entrywise variances V, ranges W, the variance of the scalar g_l . Y over groups,
its within / cross split, and an antithetic (q -> -q) pair variance. Saves traj.pt for budget.py.
Run from the repo root: python3 results/pro_answers/kappa_enclosure_gap_2.d/scout_structure/traj_grad.py"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../..")))
import ld
from tensor_engine.primitives.rope import rotary

torch.set_num_threads(1)
P, T, HD = ld.P, ld.T, ld.HEAD
N_TRAJ, N_GRAD, N_VAR, N_TGT = 20000, 3000, 20000, 200
pq = (15, 0)


def causal_max(c):
    out = c.clone()
    for i in (slice(0, P), slice(P, T)):
        for j in (slice(0, P), slice(P, T)):
            out[i, j] = c[i, j].cummax(0).values.cummax(1).values
    return out


def weights(c, groups, gen, dtype, chol=False, anti=False):
    """Causal weights A (g, 4, 64, 64) at c (Cholesky root if chol: differentiable); anti: also A at q -> -q."""
    r = torch.linalg.cholesky(c) if chol else ld.root(c).to(dtype)
    zq = torch.randn(groups, 4, HD, T, generator=gen, dtype=dtype)
    zk = torch.randn(groups, 1, HD, T, generator=gen, dtype=dtype)
    def draw(z, h):
        return (z @ r.T).reshape(groups, h, HD, 2, P).permute(0, 3, 4, 1, 2)
    q, k = draw(zq, 4), draw(zk, 1)
    qn = rotary(q * (HD ** 0.5 / q.norm(dim=-1, keepdim=True)))
    kn = rotary(k * (HD ** 0.5 / k.norm(dim=-1, keepdim=True)))
    s = torch.einsum("grthc,grsc->ghrts", qn, kn[:, :, :, 0]) / HD ** 0.5
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    a = ld.full(s.masked_fill(~mask, -math.inf).softmax(-1))
    if not anti:
        return a
    return a, ld.full((-s).masked_fill(~mask, -math.inf).softmax(-1))


def functional(k8, tg):
    """Target-averaged a_out at the final stream Gram (run_pattern.py's centre, fixed target draws)."""
    kt = ld.normalise(k8)
    ss, hs = kt[:P, :P], kt[P:, :P]
    c0, tot = math.sqrt(2 / math.pi), 0
    for ell, wts in tg:
        rho = (hs @ ell) / (ell * (ss @ ell)).sum(0).sqrt()
        tot = tot + (c0 * (-rho[:, :-1] + rho[:, -1:]) @ wts).mean()
    return tot / len(tg)


def targets(gen, n):
    zipf = 1 / torch.arange(1, ld.VOCAB + 1, dtype=torch.float64)
    zipf = zipf / zipf.sum()
    out = []
    for _ in range(n):
        t = torch.multinomial(zipf, P, True, generator=gen)
        lab = torch.unique(t)
        oh = (t[:, None] == lab[None]).to(torch.float64)
        out.append((torch.cat(((1 / ld.VOCAB - oh) / P, torch.ones(P, 1, dtype=torch.float64)), 1),
                    zipf[lab] - 1 / ld.VOCAB))
    return out


def mlp(k):
    return k + ld.g(ld.normalise(k))


def main():
    t0 = time.time()
    ids = torch.arange(T)
    ids[P + pq[0]] = pq[1]
    k = (ids[:, None] == ids[None]).to(torch.float64)
    gen = torch.Generator().manual_seed(11)
    traj = []
    for l in range(4):
        c = ld.normalise(k)
        mean, var = ld.attention_kernel(c, N_TRAJ, gen)
        kmid = k + mean
        traj.append(dict(kpre=k, c=c, mean=mean, var=var, W=causal_max(c), kmid=kmid))
        k = mlp(kmid)
    k8 = k
    tg = targets(torch.Generator().manual_seed(5), N_TGT)
    print(f"trajectory: {time.time() - t0:.0f} s; a_out centre (200 target draws) {functional(k8, tg).item():.6e}")
    # adjoint sweep: grad[l] = d a_out / d K after attention l (pathwise J^T of later layers, common random numbers)
    ggen = torch.Generator().manual_seed(23)
    kmid = traj[3]["kmid"].clone().requires_grad_(True)
    functional(mlp(kmid), tg).backward()
    grads = [None, None, None, kmid.grad.clone()]
    for l in (3, 2, 1):
        up = grads[l]
        kpre = traj[l]["kpre"].clone().requires_grad_(True)
        acc = torch.zeros(T, T, dtype=torch.float64)
        done = 0
        while done < N_GRAD:
            b = min(250, N_GRAD - done)
            c = ld.normalise(kpre)
            a = weights(c, b, ggen, torch.float64, chol=True)
            y = (a @ c @ a.transpose(-1, -2)).mean((0, 1)) * (b / N_GRAD)
            (gk,) = torch.autograd.grad((y * up).sum(), kpre)
            acc += gk
            done += b
        dk = up + acc                                            # residual identity + attention VJP
        kmid = traj[l - 1]["kmid"].clone().requires_grad_(True)
        (gm,) = torch.autograd.grad(mlp(kmid), kmid, dk)
        grads[l - 1] = gm
    print(f"gradients: {time.time() - t0:.0f} s")
    vgen = torch.Generator().manual_seed(31)
    within = torch.zeros(T, T, dtype=torch.bool)
    within[:P, :P] = within[P:, P:] = True
    for l in range(4):
        g, c = grads[l], traj[l]["c"]
        gw, gx = g * within, g * ~within
        s, sw, sx, sa = [], [], [], []
        done = 0
        c32 = c.float()
        while done < N_VAR:
            b = min(500, N_VAR - done)
            a, a2 = weights(c, b, vgen, torch.float32, anti=True)
            y = (a @ c32 @ a.transpose(-1, -2)).mean(1).double()
            y2 = (a2 @ c32 @ a2.transpose(-1, -2)).mean(1).double()
            s.append((y * g).sum((1, 2)))
            sw.append((y * gw).sum((1, 2)))
            sx.append((y * gx).sum((1, 2)))
            sa.append(((y + y2) / 2 * g).sum((1, 2)))
            done += b
        s, sw, sx, sa = (torch.cat(x) for x in (s, sw, sx, sa))
        traj[l].update(grad=g, var_s=s.var().item(), var_sw=sw.var().item(), var_sx=sx.var().item(),
                       var_anti=sa.var().item(), range_s=(g.abs() * traj[l]["W"]).sum().item(),
                       range_sx=(gx.abs() * traj[l]["W"]).sum().item(), mean_s=s.mean().item())
        print(f"layer {l}: |g|_1 = {g.abs().sum():.4e} (within {gw.abs().sum():.4e}, cross {gx.abs().sum():.4e});"
              f" sd(g.Y) = {s.std():.4e} (within part {sw.std():.4e}, cross part {sx.std():.4e});"
              f" antithetic pair sd = {sa.std():.4e} vs sd/sqrt2 = {s.std() / math.sqrt(2):.4e};"
              f" range sum|g|W = {traj[l]['range_s']:.4e} (cross {traj[l]['range_sx']:.4e})")
    torch.save(dict(traj=traj, k8=k8, pq=pq, n_traj=N_TRAJ), os.path.join(HERE, "traj.pt"))
    print(f"done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
