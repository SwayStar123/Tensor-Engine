"""F200-X06: LoRA branch output after a few steps over the rank r, 3 seeds, per rule (log-log slope; 0 = transfers).

Frozen W0, W1, readout (width 512); trained A (r x n, std n^-1/2, r^0) and B (n x r, zero); branch = mult * B A h.
Rules: (mult, lr_A, lr_B) exponents in r. `float64`, fixed batch of 64, MSE on a random target.
"""
import math
import sys

import torch

N, D_IN, BATCH, STEPS = 512, 8, 64, 4
RANKS = (4, 8, 16, 32, 64, 128)
RULES = {      # name: (optimizer, mult, lr_A, lr_B)
    "adam  alpha/r, lr r^0 (AutoP)": ("adam", -1, 0, 0),
    "adam  alpha r^0, lr_B r^-1 (engine)": ("adam", 0, 0, -1),
    "adam  alpha/sqrt r, lr r^0 (rsLoRA)": ("adam", -0.5, 0, 0),
    "sgd   alpha/r, lr r^1 (AutoP)": ("sgd", -1, 1, 1),
    "sgd   alpha r^0, lr_A r^1, lr_B r^-1 (engine)": ("sgd", 0, 1, -1),
    "sgd   alpha/r, lr r^0": ("sgd", -1, 0, 0),
    "sgd   alpha/sqrt r, lr r^0 (rsLoRA)": ("sgd", -0.5, 0, 0),
}


def branch_rms(rank, seed, optimizer, mult_e, lr_a_e, lr_b_e):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape, std: torch.randn(*shape, generator=g, dtype=torch.float64) * std
    x, y = draw(BATCH, D_IN, std=1), draw(BATCH, 1, std=1)
    w0, w1, wout = draw(N, D_IN, std=D_IN ** -0.5), draw(N, N, std=(2 / N) ** 0.5), draw(1, N, std=1 / N)
    a = draw(rank, N, std=N ** -0.5).requires_grad_()
    b = torch.zeros(N, rank, dtype=torch.float64, requires_grad=True)
    scale = rank / RANKS[0]
    mult = scale ** mult_e
    base = 1e-3 if optimizer == "adam" else 1.0
    groups = [{"params": [a], "lr": base * scale ** lr_a_e}, {"params": [b], "lr": base * scale ** lr_b_e}]
    opt = (torch.optim.Adam(groups, eps=1e-30) if optimizer == "adam" else torch.optim.SGD(groups))
    h = torch.relu(x @ w0.T)

    def branch():
        return mult * (h @ a.T) @ b.T
    for _ in range(STEPS):
        loss = ((torch.relu(h @ w1.T + branch()) @ wout.T - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return branch().detach().pow(2).mean().sqrt().item()


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((u - mx) * (v - my) for u, v in zip(lx, ly)) / sum((u - mx) ** 2 for u in lx)


if __name__ == "__main__":
    for name, rule in RULES.items():
        slopes = [slope(RANKS, [branch_rms(r, seed, *rule) for r in RANKS]) for seed in range(3)]
        print(f"{name:46s} slopes {' '.join(f'{s:+.3f}' for s in slopes)}  mean {sum(slopes) / 3:+.3f}", flush=True)
