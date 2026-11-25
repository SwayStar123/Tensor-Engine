"""Full-size check (T = 64, position RoPE) of the Price integrand (zsampler.Z_parts signed, = ld's) against the pathwise
derivative d/ds F(chol(C^ + s delta) xi; C^ + s delta) on the same xi: E of both is J(C^)[delta].
Usage: python3 .../price_check.py <state file> <n groups>."""
import os
import sys

import torch
from torch.func import jvp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
st = torch.load(sys.argv[1])
n = int(sys.argv[2])
C, e = st["C"], st["e"]
T = zs.T
gen = torch.Generator().manual_seed(77)
s = torch.randint(0, 2, (T, T), generator=gen, dtype=torch.float64) * 2 - 1
s = s.triu(1)
deltas = {"+e": e, "rand": e * (s + s.T)}
L = torch.linalg.cholesky(C)
Li = torch.linalg.inv(L)
acc = {k: [torch.zeros(T, T, dtype=torch.float64) for _ in range(4)] for k in deltas}    # s1 path, s1 price, s1 d, s2 d
for _ in range(n):
    xq = torch.randn(1, zs.H, zs.D, T, generator=gen, dtype=torch.float64)
    xk = torch.randn(1, zs.D, T, generator=gen, dtype=torch.float64)
    q, k = (xq @ L.T).transpose(-1, -2), (xk @ L.T).transpose(-1, -2)
    w = zs.weights(q, k)
    for name, dl in deltas.items():
        phi = (Li @ dl @ Li.T).tril()
        phi.diagonal().mul_(0.5)
        dlc = L @ phi
        _, jp = jvp(lambda t: zs.F((xq @ (L + t * dlc).T).transpose(-1, -2), (xk @ (L + t * dlc).T).transpose(-1, -2),
                                   C + t * dl), (torch.zeros((), dtype=torch.float64),), (torch.ones((), dtype=torch.float64),))
        pr = zs.Z1(zs.Z_parts(q, k, C, dl, signed=True, w=w))
        d = (jp - pr)[0]
        a = acc[name]
        a[0] += jp[0]
        a[1] += pr[0]
        a[2] += d
        a[3] += d * d
iu = torch.triu_indices(T, T)
print(f"{os.path.basename(sys.argv[1])}: n = {n}")
for name, (sp, sq, sd, sd2) in acc.items():
    md = sd / n
    se = ((sd2 / n - md ** 2).clamp_min(0) / (n - 1)).sqrt()
    z = (md / se.clamp_min(1e-300))[iu[0], iu[1]]
    z = z[se[iu[0], iu[1]] > 0]
    print(f"  delta {name}: max|E path| = {(sp / n).abs().max():.3e}, max|E price| = {(sq / n).abs().max():.3e};"
          f" path - price: max|mean| = {md.abs().max():.3e}, max se = {se.max():.2e}; z over {z.numel()} entries: "
          f"rms {z.pow(2).mean().sqrt():.3f}, max |z| {z.abs().max():.2f}")
