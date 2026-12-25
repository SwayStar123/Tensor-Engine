"""C1 / C2a / control: executed torch.optim.Adamax under i.i.d. noise; stationary mean of exp_inf / sigma, max |step|/lr."""
import json
import math
import sys

import torch

BETA2S = (0.9, 0.99, 0.999, 0.9999, 0.99999)
FROZEN = (1.36, 2.08, 2.76, 3.35, 3.88)
N, SIGMA, LR, NU = 2048, 0.37, 1e-3, 3


def noise(kind, gen):
    z = torch.randn(N, dtype=torch.float64, generator=gen)
    if kind == "gauss":
        return z
    chi2 = torch.randn(NU, N, dtype=torch.float64, generator=gen).square().sum(0)
    return z / (chi2 / NU).sqrt() / math.sqrt(NU / (NU - 2))     # Student-t(nu), unit variance


def run(kind, beta2, seed):
    gen = torch.Generator().manual_seed(seed)
    p = torch.nn.Parameter(torch.zeros(N, dtype=torch.float64))
    opt = torch.optim.Adamax([p], lr=LR, betas=(0.9, beta2))
    steps = max(20_000, round(10 / (1 - beta2)))
    burn, every = int(0.4 * steps), max(1, round(0.01 / (1 - beta2)))
    total, count, max_step = 0.0, 0, 0.0
    for t in range(steps):
        p.grad = SIGMA * noise(kind, gen)
        before = p.detach().clone()
        opt.step()
        max_step = max(max_step, float((p.detach() - before).abs().max()) / LR)
        if t >= burn and t % every == 0:
            total += float(opt.state[p]["exp_inf"].mean()) / SIGMA
            count += 1
    return {"kind": kind, "beta2": beta2, "seed": seed, "steps": steps, "M": total / count, "max_step_over_lr": max_step}


if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2])
    for beta2 in BETA2S:
        print(json.dumps(run(kind, beta2, seed)), flush=True)
