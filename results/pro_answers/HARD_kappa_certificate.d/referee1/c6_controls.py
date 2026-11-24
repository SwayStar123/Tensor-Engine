"""Referee1 C6: what master's control variates (`kappa._controls`, `_adjusted`, leave-one-out over R = 12 replicas)
do to a replica mean whose signal sits on the cross-row id coincidence. Real probe batches (`kappa.probe`, vocabulary
50304, Zipf targets, B = 1, P = 32; a pool of 24000 pairs drawn once, sets of 12 taken without replacement per pass),
real `_controls`, real `_adjusted`; synthetic replica values x = J * (#cross pairs) + sd * N(0, 1) (the leak's constant
part is irrelevant: the fit has an intercept). Truth: E x = J E[#pairs] = J (BP)^2 / K."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
from experiments.demos import architecture_part as ap
from tensor_engine.tp import kappa

model = ap.graph_model(ap.proxy("dense"))
data = ap.data_law(model)
g, base = model.graph, model.shape.base
K = kappa._sizes(g, base)[0]
R = kappa.REPLICAS
POOL = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
gen = torch.Generator().manual_seed(123)
ctrl, pairs = [], []
for _ in range(POOL):
    b = [kappa.probe(g, base, 1, 32, data, gen) for _ in range(2)]
    ctrl.append(kappa._controls(g, base, data, b))
    pairs.append(float((b[0][0].reshape(-1, 1) == b[1][0].reshape(1, -1)).sum()))
ctrl, pairs = torch.stack(ctrl), torch.tensor(pairs, dtype=torch.float64)
print(f"K = {K}, R = {R}, pool {POOL}: mean #pairs {pairs.mean():.5f} (exact {1024 / K:.5f}); overlap control = "
      f"#pairs/1024 - 1/K exactly: max dev {(ctrl[:, 1] - (pairs / 1024 - 1 / K)).abs().max():.2e}")
for sd in (0.0, 0.25, 4.0):
    est_adj, est_raw, nco = [], [], []
    for p in range(4):
        perm = torch.randperm(POOL, generator=gen)
        for s in range(POOL // R):
            idx = perm[s * R:(s + 1) * R]
            xv = pairs[idx] + sd * torch.randn(R, generator=gen, dtype=torch.float64)
            x = xv[:, None].repeat(1, 12)
            y = kappa._adjusted(x, ctrl[idx])
            est_adj.append(y[:, 0].mean().item())
            est_raw.append(xv.mean().item())
            nco.append(int((pairs[idx] > 0).sum()))
    ea, er, nco = torch.tensor(est_adj), torch.tensor(est_raw), torch.tensor(nco)
    n = len(ea)
    print(f"noise sd {sd} (units of J): truth {1024 / K:.5f}; raw {er.mean():.5f} +- {er.std() / n ** .5:.5f} (sd {er.std():.4f}); "
          f"adjusted {ea.mean():.5f} +- {ea.std() / n ** .5:.5f} (sd {ea.std():.4f}); sets {n}")
    for k in range(4):
        m = nco == k
        if m.any():
            print(f"   {k} coincident replicas: frac {m.float().mean():.4f}; raw {er[m].mean():+.5f} (sd {er[m].std():.4f}), "
                  f"adjusted {ea[m].mean():+.5f} (sd {ea[m].std():.4f})")
