"""Synthetic arm: torch.optim.Adam on Gaussian gradients g = mu + sigma xi, one noise stream per replica."""
import json
import math
import sys

import torch

from common import BETAS, RECORD, STEPS, energies, executed_update, make_adam, summarise

ENTRIES, REPLICAS = 2000, 4096
ARMS = {"noise": (0.02, 0.1), "signal": (2.0, 4.0)}


def run(arm, seed):
    gen = torch.Generator().manual_seed(seed)
    low, high = ARMS[arm]
    rho = low + (high - low) * torch.rand(ENTRIES, generator=gen, dtype=torch.float64)
    sign = torch.randint(0, 2, (ENTRIES,), generator=gen) * 2 - 1
    sigma = torch.exp(math.log(1e-3) * torch.rand(ENTRIES, generator=gen, dtype=torch.float64))
    mu = sign * rho * sigma
    params = {b: torch.zeros(REPLICAS, ENTRIES, dtype=torch.float64, requires_grad=True) for b in BETAS}
    optimizers = {b: make_adam([p], b, 1.0) for b, p in params.items()}
    everything = torch.ones(ENTRIES, dtype=torch.bool)
    ratios = {b: {} for b in BETAS}
    for step in range(1, STEPS + 1):
        grad = mu + sigma * torch.randn(REPLICAS, ENTRIES, generator=gen, dtype=torch.float64)
        for b in BETAS:
            params[b].grad = grad
            update = executed_update(optimizers[b], [params[b]], 1.0, step in RECORD)
            if step in RECORD:
                junk, coherent = energies(update, everything)
                ratios[b][step] = junk / coherent
    return {str(b): summarise(ratios[b], b) for b in BETAS}


if __name__ == "__main__":
    arm, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1)
    print(json.dumps({"arm": f"synthetic_{arm}", "seed": seed, "entries": ENTRIES, "betas": run(arm, seed)}))
