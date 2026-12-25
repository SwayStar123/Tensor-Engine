"""F200-V20 runs (PREREG.md): SGD MLP on a fixed regression task through the shipped engine path, a planted lr
exponent error per arm, a blind coarse-then-fine lr search per (arm, width) cell.

    python fleet/V20/run.py pilot            # prints the coarse grid's centre c
    python fleet/V20/run.py sweep C OUT.csv  # every cell, 4 worker processes
    python fleet/V20/run.py transfer OUT.csv # appends the control arm's transferred-lr runs the sweep lacks (P1)
"""
from __future__ import annotations

import csv
import math
import sys
from fractions import Fraction
from multiprocessing import Pool

import torch
from torch import nn

from tensor_engine import MSE, SGD, EngineOptimizer, derive_for, factor_branches, parameterize, trace

WIDTHS = (64, 128, 256, 512, 1024, 2048)
DELTAS = (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2))
SEEDS = (1, 2, 3, 4, 5)
REFERENCE = 64
BATCH, STEPS, POINTS = 64, 64, 1024
COARSE = range(-6, 3)
FINE = [k / 4 for k in range(-4, 5)]


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def data():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2 * POINTS, 8, generator=generator)
    first, second = torch.randn(8, 16, generator=generator), torch.randn(16, 2, generator=generator)
    y = torch.tanh(x @ first / math.sqrt(8)) @ second / 4
    return x[:POINTS], y[:POINTS], x[POINTS:], y[POINTS:]


STATE = {}


def setup():
    torch.set_num_threads(1)
    x, y, test_x, test_y = data()
    traced = trace(MLP, lambda model: (x[:BATCH],), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    derivation = derive_for(traced.graph, SGD)
    STATE.update(data=(x, y, test_x, test_y), traced=traced, derivation=derivation,
                 rules=parameterize(derivation, SGD))


def train(delta, width, seed, log2_lr):
    """Final test MSE (inf where diverged) of one run at base lr 2**log2_lr, every group's lr times (n/64)**delta."""
    x, y, test_x, test_y = STATE["data"]
    traced, derivation, rules = STATE["traced"], STATE["derivation"], STATE["rules"]
    torch.manual_seed(seed)
    model, scale = MLP(width), {"width": width}
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, base_lr=2.0 ** log2_lr, optimizer=SGD, base_betas=(0.0, 0.0),
                                 reference={"width": REFERENCE})
    for group in groups:
        group["lr"] *= (width / REFERENCE) ** float(delta)
    optimizer = EngineOptimizer(groups)
    order = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        batch = torch.randint(POINTS, (BATCH,), generator=order)
        optimizer.zero_grad()
        loss = (model(x[batch]) - y[batch]).square().mean()
        if not math.isfinite(loss.item()):
            return math.inf
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = (model(test_x) - test_y).square().mean().item()
    return final if math.isfinite(final) else math.inf


def mean_argmin(losses, grid):
    """The grid point with the least seed-mean loss (a diverged seed makes the mean infinite)."""
    return min(grid, key=lambda lr: sum(losses[lr]) / len(losses[lr]))


def cell(args):
    """Rows (arm, width, seed, log2 lr, loss, stage) of one cell's blind search."""
    arm, width, centre = args
    delta, losses, rows = DELTAS[arm], {}, []

    def run(grid, stage):
        for lr in grid:
            if lr not in losses:
                losses[lr] = [train(delta, width, 1000 * arm + seed, lr) for seed in SEEDS]
                rows.extend((arm, width, seed, lr, loss, stage) for seed, loss in zip(SEEDS, losses[lr]))

    coarse = [float(centre + k) for k in COARSE]
    run(coarse, "coarse")
    fine = [mean_argmin(losses, coarse) + k for k in FINE]
    run(fine, "fine")
    best = mean_argmin(losses, fine)
    if best in (fine[0], fine[-1]):
        run([best + k for k in FINE], "recentre")
    return rows


def transferred(rows):
    """{width: base lrs transferred to it}: the control arm's seed-mean winners at width 64 and at width / 2."""
    losses = {}
    for row in rows:
        if row["arm"] == "0":
            losses.setdefault(int(row["width"]), {}).setdefault(float(row["log2_lr"]), []).append(float(row["loss"]))
    winner = {width: mean_argmin(cell, list(cell)) for width, cell in losses.items()}
    return {width: sorted({winner[REFERENCE], winner[width // 2]}) for width in WIDTHS[1:]}, losses


def transfer_cell(args):
    width, lr = args
    return [(0, width, seed, lr, train(DELTAS[0], width, seed, lr), "transfer") for seed in SEEDS]


def main():
    if sys.argv[1] == "transfer":
        with open(sys.argv[2], newline="") as handle:
            wanted, losses = transferred(list(csv.DictReader(handle)))
        missing = [(width, lr) for width, lrs in wanted.items() for lr in lrs if lr not in losses[width]]
        with Pool(4, initializer=setup) as pool, open(sys.argv[2], "a", newline="") as handle:
            for rows in pool.imap_unordered(transfer_cell, missing):
                csv.writer(handle).writerows(rows)
        print("transfer runs added", missing)
        return
    if sys.argv[1] == "pilot":
        setup()
        scan = {lr: train(DELTAS[0], REFERENCE, 99, float(lr)) for lr in range(-10, 7)}
        for lr, loss in scan.items():
            print(lr, loss)
        print("centre", min(scan, key=scan.get))
        return
    centre, out = int(sys.argv[2]), sys.argv[3]
    cells = [(arm, width, centre) for width in reversed(WIDTHS) for arm in range(len(DELTAS))]
    with Pool(4, initializer=setup) as pool, open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("arm", "width", "seed", "log2_lr", "loss", "stage"))
        for rows in pool.imap_unordered(cell, cells):
            writer.writerows(rows)
            handle.flush()
            print("done", rows[0][:2], flush=True)


if __name__ == "__main__":
    main()
