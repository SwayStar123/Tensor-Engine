"""Does (E_{C^+Delta} Z - E_{C^} Z) / rho^2 stay bounded as lambda_min(C^) -> 0 at fixed alpha = |e|_F / lambda_min?

Families of nearly singular correlation matrices (parameter lam -> 0):
  merge : positions 0 and 1 (same row) nearly equal, x_1 = (1-lam) x_0 + ..., the rest generic
  dup   : the two rows nearly identical, C = [[C_r, c C_r], [c C_r, C_r]], c = 1 - lam
  rank1 : C = (1 - lam) 1 1^T + lam I
  defic : C = (1 - lam) N(B B^T) + lam I, B of rank T - 2
Radii: 'full' e = rho on all off-diagonal entries, Delta = +-rho sign(n n^T) (n = bottom eigenvector);
       'pair' e = rho on the single pair (i, j) maximising |n_i n_j|, Delta = +-e.   alpha = 1/2 in both.
Estimator: X = U sqrt(mu) xi (eigen root), X' = C'^(1/2) C^(-1/2) X (so X' ~ N(0, C')), averaged with the
antithetic sample that flips xi on the thin eigen-directions (mu_j < 1/2); both are exact samples.
Also E Z / rho and E Z2^T / rho^2 (Theorem T's functional) to show how the transport bound degrades.
usage: lam.py FAMILY [r D H [n]]   (log lam_FAMILY.log, or lam_FAMILY_r.log for r != 2)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlit  # noqa: E402
from validate import corr  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64
ALPHA = 0.5


def normalise(C):
    d = C.diagonal().sqrt()
    return C / d[:, None] / d[None, :]


def family(name, T, lam, gen):
    r = T // 2
    if name == "merge":
        Cb = corr(T, gen)
        M = torch.eye(T, dtype=DT)
        M[1, 0], M[1, 1] = 1 - lam, math.sqrt(1 - (1 - lam) ** 2)
        return normalise(M @ Cb @ M.T)
    if name == "dup":
        Cr = corr(r, gen)
        c = 1 - lam
        return torch.cat([torch.cat([Cr, c * Cr], 1), torch.cat([c * Cr, Cr], 1)], 0)
    if name == "rank1":
        return (1 - lam) * torch.ones(T, T, dtype=DT) + lam * torch.eye(T, dtype=DT)
    if name == "defic":
        B = torch.randn(T, T - 2, generator=gen, dtype=DT)
        return (1 - lam) * normalise(B @ B.T) + lam * torch.eye(T, dtype=DT)
    raise ValueError(name)


def psd_power(C, p):
    mu, U = torch.linalg.eigh(C)
    return (U * mu.pow(p)) @ U.T


def mean_se(x, groups=20):
    m = x.reshape(groups, -1).mean(1)
    return m.mean().item(), m.std().item() / math.sqrt(groups)


def run(name, r, D, H, lams, entries, batch, n):
    T = 2 * r
    off = 1 - torch.eye(T, dtype=DT)
    print(f"== family {name}: rows of {r}, D = {D}, heads = {H}, alpha = {ALPHA} ==", flush=True)
    for lam in lams:
        C = family(name, T, lam, torch.Generator().manual_seed(5))
        mu, U = torch.linalg.eigh(C)
        lmin, nvec = mu[0].item(), U[:, 0]
        thin = mu < 0.5
        root = U * mu.sqrt()
        flip = torch.where(thin, -1.0, 1.0).to(DT)
        Cinv = torch.linalg.inv(C)
        nn = torch.outer(nvec, nvec) * off
        i, j = divmod(nn.abs().argmax().item(), T)
        pair = torch.zeros(T, T, dtype=DT)
        pair[i, j] = pair[j, i] = 1
        print(f" lam = {lam:g}: lambda_min = {lmin:.3e}, {int(thin.sum())} thin directions, pair = ({i},{j}), n = {n} x 2 (antithetic)")
        for kind, shape, S in (("full", off, nn.sign()), ("pair", pair, pair)):
            rho = ALPHA * lmin / shape.norm().item()
            e = rho * shape
            maps = {"+": psd_power(C + rho * S, 0.5) @ psd_power(C, -0.5), "-": psd_power(C - rho * S, 0.5) @ psd_power(C, -0.5)}
            gen = torch.Generator().manual_seed(17)
            diffs = {(c, uv): [] for c in maps for uv in entries}
            ez = {uv: [] for uv in entries}
            for _ in range(n // batch):
                xi = zlit.noise(batch, H, D, T, gen)
                acc = {key: 0.0 for key in diffs}
                for sgn in (None, flip):
                    q, k = zlit.apply(root, xi if sgn is None else (xi[0] * sgn, xi[1] * sgn))
                    for uv in entries:
                        base = zlit.Z_entry(q, k, C, e, *uv, r)
                        if sgn is None:
                            ez[uv].append(base.mean())
                        for c, M in maps.items():
                            qp, kp = torch.einsum("ab,nhbd->nhad", M, q), torch.einsum("ab,nbd->nad", M, k)
                            acc[c, uv] = acc[c, uv] + 0.5 * (zlit.Z_entry(qp, kp, C, e, *uv, r) - base)
                for key in diffs:
                    diffs[key].append(acc[key])
            q, k = zlit.apply(root, zlit.noise(20000, H, D, T, gen))
            for uv in entries:
                z2 = zlit.z2t(q, k, C, e, *uv, r, alpha=ALPHA)[1]
                print(f"   {kind} rho = {rho:.3e} entry {uv}: change/rho^2  " + "  ".join(
                    "%s %+.4f+-%.4f" % (c, *mean_se(torch.cat(diffs[c, uv]) / rho ** 2)) for c in maps)
                    + f"   E Z/rho = {torch.stack(ez[uv]).mean().item() / rho:.3f}   E Z2T/rho^2 = {z2.mean().item() / rho ** 2:.1f}",
                    flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    r, D, H = (int(a) for a in sys.argv[2:5]) if len(sys.argv) > 2 else (2, 16, 1)
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 80000
    entries = [(1, 1), (1, 3), (0, 1)] if r == 2 else [(r - 1, r - 1), (r - 1, 2 * r - 1)]
    run(name, r, D, H, [1e-1, 1e-2, 1e-3, 1e-4, 1e-5], entries, 4000, n)
