"""C3: executed torch.optim.RMSprop, g = mu + sigma xi: stationary mean step / lr against SNR = mu / sigma."""
import json
import sys

import torch

SNRS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
N, SIGMA, LR, STEPS, BURN = 4096, 0.37, 1e-3, 6000, 2000


def drift(centered, snr, seed):
    gen = torch.Generator().manual_seed(seed)
    p = torch.nn.Parameter(torch.zeros(N, dtype=torch.float64))
    opt = torch.optim.RMSprop([p], lr=LR, alpha=0.99, centered=centered)
    for t in range(STEPS):
        if t == BURN:
            start = p.detach().clone()
        p.grad = SIGMA * (snr + torch.randn(N, dtype=torch.float64, generator=gen))
        opt.step()
    return float((start - p.detach()).mean()) / LR / (STEPS - BURN)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    for centered in (True, False):
        for snr in SNRS:
            print(json.dumps({"centered": centered, "snr": snr, "seed": seed, "drift": drift(centered, snr, seed)}),
                  flush=True)
