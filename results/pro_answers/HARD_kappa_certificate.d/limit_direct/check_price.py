"""Check (numerical) of the Price form of D Att(C)[delta] used in ld.lipschitz_bound against a finite difference
with common random numbers, at a generic correlation matrix with a coincidence-like cross block."""
import sys, time
import torch
sys.path.insert(0, "/home/user/Tensor-Engine")
import ld

torch.set_num_threads(1)


def _symmetric_root(c):
    lam, vec = torch.linalg.eigh(c)
    return (vec * lam.clamp_min(0).sqrt()) @ vec.T


ld.root = _symmetric_root      # smooth in c: common random numbers survive the finite difference
gen = torch.Generator().manual_seed(1)
x = torch.randn(200, ld.T, generator=gen, dtype=torch.float64)
x[:, 40] = 0.8 * x[:, 5] + 0.6 * x[:, 40]
x[:, 1] = 0.5 * x[:, 0] + x[:, 1]
c = ld.normalise(x.T @ x / 200)
d = torch.randn(ld.T, ld.T, generator=gen, dtype=torch.float64)
d = (d + d.T) / 2
d.fill_diagonal_(0)
n, nfd, h = int(sys.argv[1]), int(sys.argv[2]), 1e-3


def kernel(cc, seed):
    g = torch.Generator().manual_seed(seed)
    tot = torch.zeros(ld.T, ld.T, dtype=torch.float64)
    for _ in range(nfd // 100):
        a = ld.full(ld.heads(cc, 100, g, torch.float64)[0])
        tot += (a @ cc @ a.transpose(-1, -2)).mean(1).sum(0)
    return tot / nfd


t = time.time()
fd = (kernel(c + h * d, 5) - kernel(c - h * d, 5)) / (2 * h)
print("fd time", time.time() - t)
t = time.time()
mean, var, _, parts = ld.lipschitz_bound(c, d, 0.0, n, torch.Generator().manual_seed(9), signed=True)
print("price time", time.time() - t)
se = (var / n).sqrt()
print("max |fd|", fd.abs().max().item(), "max |price|", mean.abs().max().item())
print("max |fd - price|", (fd - mean).abs().max().item(), "max se(price)", se.max().item())
print("parts max: explicit, q, k", [p.abs().max().item() for p in parts])
for name, sl in (("SS", (slice(0, 32), slice(0, 32))), ("HS", (slice(32, 64), slice(0, 32)))):
    print(name, "rms fd", fd[sl].pow(2).mean().sqrt().item(), "rms diff", (fd - mean)[sl].pow(2).mean().sqrt().item(),
          "rms law part (q + k)", (parts[1] + parts[2])[sl].pow(2).mean().sqrt().item())
