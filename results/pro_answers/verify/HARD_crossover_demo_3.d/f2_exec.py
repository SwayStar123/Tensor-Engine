"""Focus 2 (executed): the identity and the four-run estimator on an engine-rendered network.
Embedding (V x n) -> hidden (n x n) -> ReLU -> read (M x n); rules from trace / derive_for / parameterize, steps by
EngineOptimizer(ADAM), float64, the demo's schedule, common random numbers across lr settings. Per group g:

- w_g by the four-run mixed difference (step 1/4 and the proposed 1/2), c from the shared curve;
- the direct shift of the shared optimum under a planted mis-scaling delta of g's lr, per unit delta;
- controls: another group's weight as the prediction; the sum of the weights against 1.

TOK moves the embedding's lr by that many octaves in the network under test (0: the rendered rule; -4: an embedding
stepping far below the matrices, as the demo's does, so the groups' weights differ and the control can fire).

    python f2_exec.py SEEDS TOK DELTA > out/f2_exec_tokTOK.json
"""
import json
import sys

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, EngineOptimizer, derive_for, format_table, parameterize, trace

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
V, M, P, T, WIDTH, TAU = 64, 8, 32, 128, 64, 1.0
GROUPS = ("tok.weight", "hid.weight", "out.weight")
p = 1 / np.arange(1, V + 1)
p /= p.sum()
TARGET = torch.from_numpy(np.random.default_rng(5).standard_normal((V, M)))
OFFSET = np.zeros(3)    # the network under test's per-group lr offsets, octaves (`main` sets the embedding's)


class Toy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tok = nn.Embedding(V, width)
        self.hid = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, M, bias=False)

    def forward(self, idx):
        return self.out(torch.relu(self.hid(self.tok(idx))))


traced = trace(Toy, lambda model: (torch.randint(0, V, (4, 6)),), widths=(8, 16), layouts={"idx": "BS"})
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)


def schedule():
    warm = max(1, round(T * 0.02))
    t = np.arange(T)
    return np.where(t < warm, (t + 1) / warm, 0.1 + 0.9 * (1 + np.cos(np.pi * (t + 1 - warm) / max(1, T - warm))) / 2)


def final_loss(seed, theta):
    """Final population loss at per-group log2 lrs ``theta`` (group order GROUPS) on the engine's rules."""
    torch.manual_seed(seed)
    model = Toy(WIDTH)
    traced.init_(model, rules, {"width": WIDTH})
    traced.apply_multipliers(model, rules, {"width": WIDTH}, factors=derivation.factors)
    groups = traced.param_groups(model, rules, {"width": WIDTH}, base_lr=1.0, base_eps=1e-30, base_betas=(0.9, 0.95),
                                 optimizer=ADAM)
    rates = [g["lr"] * 2.0 ** (theta[GROUPS.index(g["name"])] + OFFSET[GROUPS.index(g["name"])]) for g in groups]
    optimizer = EngineOptimizer(groups)
    rng = np.random.default_rng(10_000 + seed)
    for s in schedule():
        ids = torch.from_numpy(rng.choice(V, size=P, p=p))
        y = TARGET[ids] + TAU * torch.from_numpy(rng.standard_normal((P, M)))
        for g, lr in zip(optimizer.param_groups, rates):
            g["lr"] = lr * s
        optimizer.zero_grad()
        (0.5 * (model(ids) - y).square().sum() / P).backward()
        optimizer.step()
    with torch.no_grad():
        loss = float((((model(torch.arange(V)) - TARGET).square().sum(1)) * torch.from_numpy(p)).sum() / 2)
    return loss if np.isfinite(loss) else 1e6


def curve(seeds, centre, shift):
    """Per-seed losses on the shared grid centre + (-1.5 .. 1.5 step 1/4), group lrs shifted by ``shift``."""
    grid = centre + np.arange(-1.5, 1.5001, 0.25)
    return grid, np.array([[final_loss(seed, s + shift) for s in grid] for seed in seeds])


def argmin(grid, mean):
    """(the minimum, the curvature there) of the least-squares cubic through the nine grid points around the best."""
    k = int(np.clip(np.argmin(mean), 4, len(grid) - 5))
    c = np.polyfit(grid[k - 4:k + 5] - grid[k], mean[k - 4:k + 5], 3)
    roots = np.roots(np.polyder(c))
    roots = roots[np.isreal(roots)].real
    roots = roots[(np.polyval(np.polyder(c, 2), roots) > 0) & (np.abs(roots) <= 1)]
    return (grid[k] + roots[0], np.polyval(np.polyder(c, 2), roots[0])) if len(roots) else (np.nan, np.nan)


def main():
    seeds, delta = list(range(int(sys.argv[1]))), float(sys.argv[3])
    OFFSET[0] = float(sys.argv[2])
    print(format_table(rules), file=sys.stderr)
    coarse = np.arange(-12.0, 0.01, 1.0)
    centre = coarse[int(np.argmin([np.mean([final_loss(s, np.full(3, x)) for s in seeds[:3]]) for x in coarse]))]
    grid, base = curve(seeds, centre, np.zeros(3))
    s0 = argmin(grid, base.mean(0))[0]
    print(f"shared optimum {s0:+.3f}; seed-mean curve {np.round(base.mean(0), 4).tolist()}", file=sys.stderr, flush=True)
    at = np.full(3, s0)
    out = {"seeds": len(seeds), "offset": OFFSET.tolist(), "delta": delta, "grid": grid.tolist(), "base": base.tolist(),
           "s0": s0, "groups": {}}
    out["centre3"] = {str(step): [[final_loss(seed, at + d) for d in (-step, 0.0, step)] for seed in seeds]
                      for step in (0.25, 0.5)}
    for g, name in enumerate(GROUPS):
        e = np.eye(3)[g]
        found = {"corners": {str(step): [[final_loss(seed, at + a * step + b * step * e) for a, b in
                                         ((1, 1), (1, -1), (-1, 1), (-1, -1))] for seed in seeds] for step in (0.25, 0.5)},
                 "planted": {str(sign): curve(seeds, centre, sign * delta * e)[1].tolist() for sign in (-1, 1)}}
        out["groups"][name] = found
        print(f"{name} done", file=sys.stderr, flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
