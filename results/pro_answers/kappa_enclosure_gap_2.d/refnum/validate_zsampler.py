"""zsampler vs ld.lipschitz_bound on identical samples (ld's eigen root, ld's batch order), with ld.heads (row-angle
rotation, as in the reference run) and with ld_rope.heads (position rotation). Generic correlation matrix and radii."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ld  # noqa: E402
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
g = torch.Generator().manual_seed(1)
x = torch.randn(200, 64, generator=g, dtype=torch.float64)
x[:, 40] = 0.8 * x[:, 5] + 0.6 * x[:, 40]
C = ld.normalise(x.T @ x / 200)
e = torch.rand(64, 64, generator=g, dtype=torch.float64) * 1e-3
e = (e + e.T) / 2
e.fill_diagonal_(0)
n = 4


def compare(label):
    q, k = zs.sample_X(C, n, torch.Generator().manual_seed(3), root=ld.root(C), batch=2)
    a = torch.cat([ld.full(ld.heads(C, 2, gg, torch.float64)[0]) for gg in [torch.Generator().manual_seed(3)]
                   for _ in range(n // 2)])
    p = zs.Z_parts(q, k, C, e)
    m, _, _, parts = ld.lipschitz_bound(C, e, e.max().item(), n, torch.Generator().manual_seed(3))
    mine = (p["T1"].mean(0), (p["T2a"] + p["T2w"]).mean(0), (p["T3a"] + p["T3w"] + p["T4a"] + p["T4w"]).mean(0))
    print(f"{label}: max|A_ld - A_zs| = {(a - zs.weights(q, k).A).abs().max():.2e}; max|Z_ld - Z_zs| = "
          f"{(zs.Z(p).mean(0) - m).abs().max():.2e} (max Z {m.max():.2e}); parts (explicit, q, k) max diff = "
          + ", ".join(f"{(u - v).abs().max():.2e}" for u, v in zip(parts, mine)), flush=True)
    sp = zs.Z_parts(q, k, C, e, signed=True)
    print(f"  signed (Price integrand at delta = e) vs ld signed: "
          f"{(zs.Z1(sp).mean(0) - ld.lipschitz_bound(C, e, 0, n, torch.Generator().manual_seed(3), signed=True)[0]).abs().max():.2e}")


compare("ld.heads (row-angle RoPE, reference run)")
import ld_rope  # noqa: E402,F401  (patches ld.heads)
compare("ld_rope.heads (position RoPE)")
