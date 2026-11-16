"""Truth for an independent-entry law G = sd o Z: J is diagonal (sign flips of rows / columns keep the law and commute
with the bi-equivariant step), so lambda_min(sym J) = min_ij j_ij, j_ij = E[Z_ij S(G)_ij] / sd_ij (Stein), all
entries from one step per draw; untruncated scores, plain CLT SE. The least entry is re-read by CRN central
differences on fresh draws. Then the planted law is run through `mean_susceptibility`.

usage: python entry_truth.py n u v corner [draws] [check: 0/1]"""
import sys
import time

import torch

from common import _cross, _drawn, crn_quotient, mean_susceptibility, model_step, summary

n, u, v, corner = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
draws = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
check = len(sys.argv) <= 6 or sys.argv[6] == "1"
sd = _cross(n, u, v, corner)
factor = torch.diag(sd.flatten())
model = _drawn(n, factor)
step, shape, _ = model_step(model)
rms = sd.square().sum().sqrt().item()
gen = torch.Generator().manual_seed(4242)
batched = torch.func.vmap(step)
total, squares, done = torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64), 0
while done < draws:
    z = torch.randn(min(1000, draws - done), *shape, generator=gen, dtype=torch.float64)
    s = z * batched(sd * z) / sd * rms
    total, squares, done = total + s.sum(0), squares + s.square().sum(0), done + len(z)
mean = total / draws
se = ((squares / draws - mean.square()) / draws).sqrt()
i = int(mean.argmin())
r, c = divmod(i, shape[1])
print(f"cross n={n} u={u} v={v} corner={corner}: Stein min_ij j_ij*rms = {mean[r, c]:.4f} +- {se[r, c]:.4f} at "
      f"({r},{c}); j_00 {mean[0, 0]:.4f} +- {se[0, 0]:.4f}; second least {mean.flatten().sort().values[1]:.4f}",
      flush=True)
e = torch.zeros(shape, dtype=torch.float64)
e[r, c] = 1
q, qse = crn_quotient(step, shape, factor, 0.0, e, 10000, seed=31337)
print(f"  CRN central difference at ({r},{c}): {q:.4f} +- {qse:.4f}", flush=True)
if check:
    t0 = time.time()
    found = mean_susceptibility(model)
    print("  check:", summary(found), f"{time.time() - t0:.0f}s", flush=True)
    for k, s in enumerate(found.spectra.get("W_h1", ())):
        q, qse = crn_quotient(step, shape, factor, 0.0, s.witness, 10000, seed=999 + k)
        print(f"  seed {k}: witness under fitted '{s.law}' {s.least:.4f}; truth along it {q:.4f} +- {qse:.4f}",
              flush=True)
