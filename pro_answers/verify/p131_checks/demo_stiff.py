"""Where the frozen-Adam operator's top curvature lives: power iteration on P^1/2 G P^1/2 at init (pilot 64, seed 1);
prints lambda_max and the top eigenvector's mass per parameter tensor (top 6)."""
import sys
import torch
from demo_common import make_model, pilot_set
from demo_proxies import GGN, flat
from demo_run import frozen_precond
torch.set_num_threads(1)
for arch in sys.argv[1:]:
    m = make_model(arch, 1)
    P = frozen_precond(m, 1)
    sq = flat(P.values()).sqrt()
    op = GGN(m, *pilot_set(64))
    v = torch.randn_like(sq, dtype=torch.float64)
    for _ in range(40):
        w = sq * op.mv(sq * v)
        lam = float(w @ v / (v @ v))
        v = w / w.norm()
    mass, i = {}, 0
    for n, p in m.named_parameters():
        mass[n] = float((v[i:i + p.numel()] ** 2).sum())
        i += p.numel()
    top = sorted(mass.items(), key=lambda kv: -kv[1])[:6]
    print(arch, f"lambda_max {lam:.1f}", " ".join(f"{n}:{x:.2f}" for n, x in top), flush=True)
