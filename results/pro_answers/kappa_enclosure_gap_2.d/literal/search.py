"""Random search for a large (E_{C^+Delta} Z - E_{C^} Z) / rho^2 at alpha = 1/2 over nearly singular C^.

C^ = (1 - lam) N(B B^T) + lam I with B (T x m) random of random rank m (rows of B randomly duplicated up to sign,
so that positions nearly coincide), lam in {1e-2, 1e-3}; radii e: full / single pair on the thin direction / random
sparse pattern with random magnitudes; Delta = e * sign(n n^T), e * random signs (and their negatives through the
antithetic pair +-). Every entry (u <= v). Estimator as in lam.py (eigen root, exact map, thin-direction antithetic).
Prints the largest |ratio| found per size with its standard error.   usage: search.py 2|3   (rows of 2 or 3; logs search_2.log, search_3.log)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlit  # noqa: E402
from lam import normalise, psd_power, mean_se  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64
ALPHA = 0.5


def random_c(T, lam, g):
    m = int(torch.randint(1, T, (1,), generator=g))
    B = torch.randn(T, m, generator=g, dtype=DT)
    for _ in range(int(torch.randint(0, T // 2 + 1, (1,), generator=g))):
        i, j = torch.randperm(T, generator=g)[:2].tolist()
        B[i] = B[j] * (1 if torch.rand(1, generator=g).item() < 0.7 else -1)
    return (1 - lam) * normalise(B @ B.T + 1e-12 * torch.eye(T, dtype=DT)) + lam * torch.eye(T, dtype=DT)


def search(r, D, H, configs, n, batch, seed):
    T = 2 * r
    off = 1 - torch.eye(T, dtype=DT)
    g = torch.Generator().manual_seed(seed)
    entries = [(u, v) for u in range(T) for v in range(u, T)]
    found = []
    for ci in range(configs):
        lam = [1e-2, 1e-3][ci % 2]
        C = random_c(T, lam, g)
        mu, U = torch.linalg.eigh(C)
        lmin, nvec = mu[0].item(), U[:, 0]
        root = U * mu.sqrt()
        flip = torch.where(mu < 0.5, -1.0, 1.0).to(DT)
        nn = torch.outer(nvec, nvec) * off
        kind = ["full", "pair", "sparse"][ci % 3]
        if kind == "full":
            shape = off.clone()
        elif kind == "pair":
            i, j = divmod(nn.abs().argmax().item(), T)
            shape = torch.zeros(T, T, dtype=DT)
            shape[i, j] = shape[j, i] = 1
        else:
            shape = torch.triu((torch.rand(T, T, generator=g) < 0.5) * (0.2 + 0.8 * torch.rand(T, T, generator=g, dtype=DT)), 1)
            shape = shape + shape.T
            if shape.max() == 0:
                shape = off.clone()
        rho_scale = shape / shape.max()
        rho = ALPHA * lmin / rho_scale.norm().item()
        e = rho * rho_scale
        sgn = torch.triu(torch.randn(T, T, generator=g, dtype=DT).sign(), 1)
        dirs = {"thin": e * torch.where(nn >= 0, 1.0, -1.0), "rand": e * (sgn + sgn.T)}
        maps = {}
        for name, Dl in dirs.items():
            for s in (1, -1):
                maps[name + "+-"[s < 0]] = psd_power(C + s * Dl, 0.5) @ psd_power(C, -0.5)
        gen = torch.Generator().manual_seed(seed + 1000 + ci)
        diffs = {(c, uv): [] for c in maps for uv in entries}
        for _ in range(n // batch):
            xi = zlit.noise(batch, H, D, T, gen)
            acc = {key: 0.0 for key in diffs}
            for sg in (None, flip):
                q, k = zlit.apply(root, xi if sg is None else (xi[0] * sg, xi[1] * sg))
                moved = {c: (torch.einsum("ab,nhbd->nhad", M, q), torch.einsum("ab,nbd->nad", M, k)) for c, M in maps.items()}
                for uv in entries:
                    base = zlit.Z_entry(q, k, C, e, *uv, r)
                    for c in maps:
                        acc[c, uv] = acc[c, uv] + 0.5 * (zlit.Z_entry(*moved[c], C, e, *uv, r) - base)
            for key in diffs:
                diffs[key].append(acc[key])
        best = max(((*mean_se(torch.cat(d) / rho ** 2, 10), key) for key, d in diffs.items()), key=lambda t: abs(t[0]))
        found.append((abs(best[0]), best[0], best[1], best[2], kind, lam, lmin, int((mu < 0.5).sum())))
        print(f"  config {ci}: {kind}, lam = {lam:g}, lambda_min = {lmin:.2e}, {int((mu < 0.5).sum())} thin: "
              f"max |change|/rho^2 = {best[0]:+.3f}+-{best[1]:.3f} at {best[2]}", flush=True)
    top = max(found)
    print(f"rows of {r}, D = {D}, H = {H}: {configs} configs x {len(entries)} entries x 4 directions; largest |change|/rho^2 = "
          f"{top[1]:+.3f}+-{top[2]:.3f} ({top[4]}, lam = {top[5]:g}, {top[3]})", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "2":
        search(2, 16, 1, 9, 8000, 4000, 21)
    else:
        search(3, 16, 1, 6, 4000, 2000, 22)
