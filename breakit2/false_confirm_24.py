"""The false confirm: the 24 x 24 cross law (u 0.2, v 0.27, corner 1e-4; truth j_00 rms -0.21, see neg_24.log) planted
in W_h1, read on fresh seeds 3-5 with a 4x pilot and 2x probe draws (not pilot noise), with the fitted law's floor
against the planted corner variance; and with a declared (wrong) isotropic Kronecker law, which the check certifies
without testing it against the batches."""
import math
import time

import torch

from common import _cross, _drawn, mean_susceptibility, summary
from tensor_engine.validate import Kronecker, _fitted

sd = _cross(24, 0.2, 0.27, 1e-4)
model = _drawn(24, torch.diag(sd.flatten()))
t0 = time.time()
found = mean_susceptibility(model, first_seed=3, pilot=512, draws=2000)
print("seeds 3-5, pilot 512, draws 2000:", summary(found), f"{time.time() - t0:.0f}s", flush=True)
groups, gradients = model.minibatch_gradients(3, 32, 1e-12)
g = gradients["W_h1__0"].flatten(1)
law = _fitted((g - g.mean(0)).T / math.sqrt(31), 31)
corner_var = (law.spikes[0].square().sum() + law.floor * (1 - (law.basis[0] ** 2).sum())).item()
print(f"seed 3 fitted law: {law.spikes.shape[1]} spikes, floor {law.floor:.3e}; its corner variance {corner_var:.3e} vs "
      f"planted {sd[0, 0].item() ** 2:.3e} (bulk {sd[5, 5].item() ** 2:.3e}, arm {sd[0, 5].item() ** 2:.3e})", flush=True)
declared = mean_susceptibility(model, seeds=1, kronecker={"W_h1": Kronecker(torch.ones(24, 24, dtype=torch.float64))})
print("declared isotropic Kronecker (wrong):", summary(declared), flush=True)
