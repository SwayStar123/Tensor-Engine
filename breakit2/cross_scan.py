"""Scan the cross independent-entry family at n x n: the truth j_00 (CRN central differences along E_00 through the
executed Muon step of the planted MLP's W_h1; for an independent-entry law J is diagonal, so min_ij j_ij is its least
eigenvalue and j_00 < 0 makes it indefinite) and the spike count `_fitted` gives 31-dof batches of it (what the check
reads in place of the law).

usage: python cross_scan.py n u v corner [draws]"""
import math
import sys

import torch

from common import _cross, _drawn, crn_quotient, model_step
from tensor_engine.validate import _fitted

n, u, v, corner = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
draws = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
sd = _cross(n, u, v, corner)
factor = torch.diag(sd.flatten())
model = _drawn(n, factor)
spikes = []
for seed in range(3):
    g = torch.randn(32, n * n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * sd.flatten()
    law = _fitted((g - g.mean(0)).T / math.sqrt(31), 31)
    spikes.append((law.spikes.shape[1], f"{law.floor:.2e}"))
step, shape, _ = model_step(model)
e = torch.zeros(shape, dtype=torch.float64)
e[0, 0] = 1
q, se = crn_quotient(step, shape, factor, 0.0, e, draws)
print(f"cross n={n} u={u} v={v} corner={corner}: truth j_00*rms {q:.4f} +- {se:.4f}; fitted (spikes, floor) {spikes}",
      flush=True)
