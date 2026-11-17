"""Empirical cross-check on executed nets (referee/p114/net.py): the per-seed kernel-fluctuation gap
n(mean_s b(k_s) - b(mean k))/b(mean k) (forward only, many seeds), and the paired readout-side residual
n(b_exec - b(k_s))/b(mean k) from Net.measure (realised residual and H, R Wishart, final-norm projection, NC term).
Usage: python emp.py [WORKTREE]."""
import math
import sys
import numpy as np
import torch

WT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/wt-p114ref"
sys.path.insert(0, f"{WT}/referee/p114")
from net import Net  # noqa: E402
from xarch import wo_input  # noqa: E402

torch.set_num_threads(4)
rng = np.random.default_rng(0)


def ab_b(k, r0, B, T):                              # b of (10.1)-(10.2), as xarch2.ab
    K = r0.shape[-1]
    Tinf = -np.einsum("...tu,uk->...tk", k, r0[:B].reshape(B * T, K)) / (B * T)
    H0 = np.eye(K) / K - 1 / K ** 2
    return np.einsum("...tk,kl,...tl->...t", Tinf, H0, Tinf).mean(-1)


def kernels(net, S):
    B, T, n = net.B, net.T, net.n
    with torch.no_grad():
        _, o, sL = wo_input(net, "attn", net.P, net.X)
    oH, oT = o[:, B], o[:, :B].reshape(S, B * T, n)
    sH, sT = sL[:, B], sL[:, :B].reshape(S, B * T)
    return (torch.einsum("stn,sun->stu", oH, oT) / n / (sH[:, :, None] * sT[:, None, :])).numpy()


def gap(k, r0, B, T, n):
    return n * (ab_b(k, r0, B, T).mean() / ab_b(k.mean(0), r0, B, T) - 1)


S = 16
for n, batches in ((128, 128), (256, 96), (512, 64)):
    k = np.concatenate([kernels(Net(["attn"], n, S, seed=40000 + 97 * n + i), S) for i in range(batches)])
    r0 = Net(["attn"], 8, 1, seed=0).r0.numpy()
    c = gap(k, r0, 4, 3, n)
    boot = [gap(k[rng.integers(0, len(k), len(k))], r0, 4, 3, n) for _ in range(200)]
    print(f"n={n} seeds={len(k)}: kernel-fluctuation gap n(b_perseed/b(mean k) - 1) = {c:.1f} ± {np.std(boot):.1f}",
          flush=True)

S = 16
for n, batches in ((128, 128), (256, 64)):
    d, kk = [], []
    for i in range(batches):
        net = Net(["attn"], n, S, seed=70000 + 97 * n + i)
        k = kernels(net, S)
        m = net.measure("0.o", "sgd")
        r0 = net.r0.numpy()
        d.append(m["b"].detach().numpy() - ab_b(k, r0, 4, 3))
        kk.append(k)
    d, kk = np.concatenate(d), np.concatenate(kk)
    bl = ab_b(kk.mean(0), r0, 4, 3)
    print(f"n={n} seeds={len(d)}: readout-side residual n(b_exec - b(k_s))/b(mean k) = {n * d.mean() / bl:.1f} ± "
          f"{n * d.std() / math.sqrt(len(d)) / bl:.1f}", flush=True)
