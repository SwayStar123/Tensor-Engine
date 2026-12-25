"""Tuned-lr exponents along duration D (samples) and batch B: online teacher-student 2-layer MLP with label noise.

For each (optimizer, B, D): constant lr on a log grid, K = D/B steps, 3 seeds; the tuned lr is the grid argmin of
the seed-mean final population loss (parabola-refined in log lr). Slopes of log lr* against log D (fixed B) and
log B (fixed D) are the measured exponents. Run: python fleet/X08/duration_sweep.py [out.json [names]]"""
import json
import math
import sys

import torch

WIDTH, DIM, NOISE = 64, 16, 1.0
SEEDS = (0, 1, 2)
GRID = [2.0 ** (k / 2) for k in range(-26, 3)]


def make(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    teacher = (torch.randn(DIM, WIDTH, generator=g) / DIM ** 0.5, torch.randn(WIDTH, 1, generator=g) / WIDTH ** 0.5)
    w1 = torch.randn(len(GRID), DIM, WIDTH, generator=g) / DIM ** 0.5
    w2 = torch.randn(len(GRID), WIDTH, 1, generator=g) / WIDTH ** 0.5
    test = torch.randn(4096, DIM, generator=g)
    return teacher, [w1.requires_grad_(), w2.requires_grad_()], test, g


def forward(x, w1, w2):
    return torch.relu(x @ w1) @ w2


def optimizer(name, params, lrs, steps):
    lr = torch.tensor(lrs).view(-1, 1, 1)       # one lr per grid replica, trained in parallel as a leading axis
    state = [dict(m=torch.zeros_like(p), v=torch.zeros_like(p)) for p in params]
    t = 0

    def step():
        nonlocal t
        t += 1
        with torch.no_grad():
            for p, s in zip(params, state):
                g = p.grad
                if name == "sgd":
                    update = g
                elif name == "adam":
                    s["m"].mul_(0.9).add_(g, alpha=0.1)
                    s["v"].mul_(0.999).addcmul_(g, g, value=0.001)
                    update = (s["m"] / (1 - 0.9 ** t)) / ((s["v"] / (1 - 0.999 ** t)).sqrt() + 1e-12)
                elif name == "sign":
                    update = g.sign()
                elif name == "lion_slow":       # sign of an EMA on the horizon clock, 1 - beta = 8 / K
                    gap = min(1.0, 8 / steps)
                    update = s["m"].mul_(1 - gap).add_(g, alpha=gap).sign()
                p.sub_(lr * update)
                p.grad = None
    return step


def run(name, batch, tokens, seed):
    teacher, params, test, g = make(seed)
    step = optimizer(name, params, GRID, tokens // batch)
    for _ in range(tokens // batch):
        x = torch.randn(batch, DIM, generator=g)
        y = forward(x, *teacher) + NOISE * torch.randn(batch, 1, generator=g)
        # replicas are independent: the sum's gradient per replica is its own mean-loss gradient
        ((forward(x, *params) - y) ** 2).mean(dim=(1, 2)).sum().backward()
        step()
    with torch.no_grad():
        loss = ((forward(test, *params) - forward(test, *teacher)) ** 2).mean(dim=(1, 2))
    return torch.nan_to_num(loss, nan=1e9, posinf=1e9).clamp(max=1e9)


def tuned(name, batch, tokens):
    logs = torch.stack([run(name, batch, tokens, s) for s in SEEDS]).log()
    mean = logs.mean(0)
    i = int(mean.argmin())
    shift = 0.0
    if 0 < i < len(GRID) - 1:
        a, b, c = mean[i - 1].item(), mean[i].item(), mean[i + 1].item()
        if a - 2 * b + c > 0:
            shift = 0.5 * (a - c) / (a - 2 * b + c)
    per_seed = [math.log2(GRID[int(row.argmin())]) for row in logs]
    return math.log2(GRID[i]) + shift * 0.5, mean[i].item(), per_seed, i in (0, len(GRID) - 1)


def slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main():
    torch.set_num_threads(1)
    out = {}
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else ("sgd", "adam", "sign")
    for name in names:
        for axis, points in (("tokens", [(16, 16 * 2 ** k) for k in (8, 10, 12, 14)]),
                             ("batch", [(2 ** k, 2 ** 16) for k in (2, 4, 6, 8)])):
            rows = []
            for batch, tokens in points:
                log_lr, loss, per_seed, edge = tuned(name, batch, tokens)
                rows.append(dict(batch=batch, tokens=tokens, log2_lr=log_lr, log_loss=loss, per_seed=per_seed,
                                 edge=edge))
                print(name, axis, rows[-1], flush=True)
            xs = [math.log2(r[axis]) for r in rows]
            fit = dict(lr=slope(xs, [r["log2_lr"] for r in rows]),
                       per_seed_lr=[slope(xs, [r["per_seed"][s] for r in rows]) for s in range(len(SEEDS))],
                       loss=slope(xs, [r["log_loss"] / math.log(2) for r in rows]))
            print(f"SLOPE {name} along {axis}: {fit}", flush=True)
            out[f"{name}/{axis}"] = dict(rows=rows, slope=fit)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main()
