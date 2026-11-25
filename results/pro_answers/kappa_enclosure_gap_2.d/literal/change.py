"""E_{C+Delta} Z - E_C Z by common random numbers (X = L xi, X' = L' xi, Cholesky roots) at sign corners of the
box, against rho^2, and the transport bound Z2^T of literal.md (Theorem T) on the same cases.

Z = Z_uv(e; X, C^) with e = rho on every off-diagonal entry (gap 1's literal reading, with widenings).
Per case and entry: the change / rho^2 for a decreasing sequence of rho (second order <=> the ratio stays bounded;
it is a + b rho because the widenings are second order in e), then at the smallest rho, all divided by rho^2:
  stein   = E <grad Z, (1/2) Delta C^-1 X>        (exact d/ds at s = 0, same sign corner)
  absdir  = E (1/2) sum_a |grad_a Z| |(Delta C^-1 X)_a|   (absolute values, this Delta)
  EZ2T    = E_{C^} Z2^T,  L2 = sqrt(E (Z2^T)^2),  theta(alpha)   (the proved bound is EZ2T + theta * L2)
  A3b     = theta * sqrt(E Z^2)                    (the first-order chi-square bound it would replace)
usage: change.py CASE   (CASE in 1, 2, 3; log change_CASE.log)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlit  # noqa: E402
from validate import corr  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64


def sign_corners(C, gen):
    T = C.shape[0]
    off = 1 - torch.eye(T, dtype=DT)
    s = torch.triu(torch.randn(T, T, generator=gen, dtype=DT).sign(), 1)
    n = torch.linalg.eigh(C)[1][:, 0]
    nn = torch.outer(n, n).sign()
    return {"+": off, "-": -off, "rand": (s + s.T), "thin+": nn * off, "thin-": -nn * off}


def mean_se(x, groups=20):
    m = x.reshape(groups, -1).mean(1)
    return m.mean().item(), m.std().item() / math.sqrt(groups)


def case(r, D, H, floor, rhos, entries, n, batch, seed):
    T = 2 * r
    g = torch.Generator().manual_seed(seed)
    C = corr(T, g, floor=floor)
    lam = torch.linalg.eigvalsh(C)[0].item()
    off = 1 - torch.eye(T, dtype=DT)
    L = torch.linalg.cholesky(C)
    Cinv = torch.linalg.inv(C)
    copies = (H + 1) * D
    corners = sign_corners(C, g)
    print(f"== rows of {r}, D = {D}, heads = {H}; lambda_min(C^) = {lam:.4f}; n = {n} ==", flush=True)
    for rho in rhos:
        e = rho * off
        alpha = e.norm().item() / lam
        assert alpha < 1
        roots = {c: torch.linalg.cholesky(C + rho * S) for c, S in corners.items()}
        gen = torch.Generator().manual_seed(seed + 1)
        diffs = {(c, uv): [] for c in corners for uv in entries}
        for _ in range(n // batch):
            xi = zlit.noise(batch, H, D, T, gen)
            q, k = zlit.apply(L, xi)
            base = {uv: zlit.Z_entry(q, k, C, e, *uv, r) for uv in entries}
            for c, Lp in roots.items():
                qp, kp = zlit.apply(Lp, xi)
                for uv in entries:
                    diffs[c, uv].append(zlit.Z_entry(qp, kp, C, e, *uv, r) - base[uv])
        print(f" rho = {rho:g}, alpha = {alpha:.4f}: (E_(C^+Delta) Z - E_(C^) Z) / rho^2")
        for uv in entries:
            print(f"   entry {uv}: " + "  ".join(
                "%s %+.4f+-%.4f" % (c, *mean_se(torch.cat(diffs[c, uv]) / rho ** 2)) for c in corners), flush=True)
    rho = rhos[-1]
    e = rho * off
    alpha = e.norm().item() / lam
    theta = math.sqrt(math.expm1(copies / 2 * alpha ** 2 / (1 - alpha ** 2)))
    nb = max(batch, n // 5)
    print(f" bound at rho = {rho:g}: alpha = {alpha:.4f}, theta = {theta:.4f} ({copies} copies), n = {nb}; all / rho^2")
    for uv in entries:
        gen = torch.Generator().manual_seed(seed + 2)
        zs, z2s, pks, pqs, steins, absd = [], [], [], [], {c: [] for c in corners}, {c: [] for c in corners}
        for _ in range(nb // batch):
            q, k = zlit.apply(L, zlit.noise(batch, H, D, T, gen))
            z, gq, gk = zlit.grads(q, k, C, e, *uv, r)
            pk = 0.5 * (zlit.omega(k, Cinv, e, alpha) * gk.norm(dim=-1)).sum(-1)
            pq = 0.5 * (zlit.omega(q, Cinv, e, alpha) * gq.norm(dim=-1)).sum((-1, -2))
            zs.append(z)
            z2s.append(pk + pq)
            pks.append(pk)
            pqs.append(pq)
            for c, S in corners.items():
                V = 0.5 * rho * S @ Cinv
                vk = torch.einsum("ab,nbd->nad", V, k)
                vq = torch.einsum("ab,nhbd->nhad", V, q)
                steins[c].append((gk * vk).sum((-1, -2)) + (gq * vq).sum((-1, -2, -3)))
                absd[c].append((gk.norm(dim=-1) * vk.norm(dim=-1)).sum(-1)
                               + (gq.norm(dim=-1) * vq.norm(dim=-1)).sum((-1, -2)))
        z, z2 = torch.cat(zs), torch.cat(z2s)
        ez2, l2 = z2.mean().item() / rho ** 2, z2.pow(2).mean().sqrt().item() / rho ** 2
        print(f"   entry {uv}: E Z/rho = {z.mean().item() / rho:.3f}; E Z2T = {ez2:.2f} (k {torch.cat(pks).mean().item() / rho ** 2:.2f},"
              f" q {torch.cat(pqs).mean().item() / rho ** 2:.2f}); L2(Z2T) = {l2:.2f}; E Z2T + theta L2 = {ez2 + theta * l2:.2f};"
              f" A3b theta sqrt(E Z^2) = {theta * z.pow(2).mean().sqrt().item() / rho ** 2:.2f}")
        print("      stein:  " + "  ".join("%s %+.4f+-%.4f" % (c, *mean_se(torch.cat(steins[c]) / rho ** 2, 4)) for c in corners))
        print("      absdir: " + "  ".join(f"{c} {torch.cat(absd[c]).mean().item() / rho ** 2:.3f}" for c in corners), flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "1":
        case(4, 16, 1, 0.3, [0.02, 0.01, 0.005], [(3, 3), (2, 3), (3, 7)], 160000, 8000, 1)
    if which == "2":
        case(4, 16, 4, 0.3, [0.02, 0.005], [(3, 3), (3, 7)], 80000, 4000, 2)
    if which == "3":
        case(8, 64, 4, 0.3, [0.01, 0.003], [(7, 7), (7, 15)], 20000, 1000, 3)
