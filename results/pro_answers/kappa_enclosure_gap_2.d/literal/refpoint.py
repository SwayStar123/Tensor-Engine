"""Theorem T's functional at the reference operating points (full size: rows of 32, D = 64, 4 heads): C^ and e of
refnum/state_ld_l{1,2,3}.pt.  For a few entries: E Z, E Z2^T, sqrt(E (Z2^T)^2), the proved second-order term
E Z2^T + theta sqrt(E (Z2^T)^2), and A3(b)'s first-order term theta sqrt(E Z^2) (Z = gap 1's literal functional).
usage: refpoint.py [n]"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zlit  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64


def main(n):
    r, D, H = 32, 64, 4
    batch = 50
    for layer in (1, 2, 3):
        st = torch.load(os.path.join(HERE, "..", "refnum", f"state_ld_l{layer}.pt"), weights_only=False)
        C, e = st["C"].to(DT), st["e"].to(DT)
        C = (C + C.T) / 2
        e = torch.maximum(e, e.T)
        e.fill_diagonal_(0)
        lam = torch.linalg.eigvalsh(C)[0].item()
        rho, alpha = e.max().item(), e.norm().item() / lam
        theta = math.sqrt(math.expm1(160 * alpha ** 2 / (1 - alpha ** 2)))
        Cinv = torch.linalg.inv(C)
        L = torch.linalg.cholesky(C)
        print(f"layer {layer}: lambda_min = {lam:.4f}, rho = {rho:.4e}, |e|_F = {e.norm().item():.4e}, alpha = {alpha:.4f}, "
              f"theta = {theta:.4f}; sum|C^-1| = {Cinv.abs().sum().item():.1f}, max diag C^-1 = {Cinv.diagonal().max().item():.2f}; n = {n}",
              flush=True)
        for (u, v) in [(31, 31), (20, 31), (31, 63), (10, 50)]:
            gen = torch.Generator().manual_seed(100 + layer)
            zs, z2s = [], []
            for _ in range(n // batch):
                q, k = zlit.apply(L, zlit.noise(batch, H, D, 2 * r, gen))
                z, z2, _, _ = zlit.z2t(q, k, C, e, u, v, r, alpha=alpha)
                zs.append(z)
                z2s.append(z2)
            z, z2 = torch.cat(zs), torch.cat(z2s)
            ez2, l2 = z2.mean().item(), z2.pow(2).mean().sqrt().item()
            a3 = theta * z.pow(2).mean().sqrt().item()
            print(f"   entry ({u},{v}): E Z = {z.mean().item():.3e} (+-{z.std().item() / math.sqrt(n):.1e}); E Z2T = {ez2:.3e}; "
                  f"L2(Z2T) = {l2:.3e}; E Z2T + theta L2 = {ez2 + theta * l2:.3e}; A3b theta sqrt(E Z^2) = {a3:.3e}; "
                  f"ratio A3b / transport = {a3 / (ez2 + theta * l2):.2f}; E Z2T / rho^2 = {ez2 / rho ** 2:.0f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
