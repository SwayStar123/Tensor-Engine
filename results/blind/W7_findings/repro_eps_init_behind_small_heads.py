"""Engine eps vs the measured init gradient: a trunk behind one small-init head whose output u reaches the loss
through two paths that cancel at u = 0 (`exp(u) - u`, the KL's logvar term). Controls: `exp(u)`, `u ** 2`."""
import math
import sys

import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, trace

BASE, WIDTHS, SEEDS, BATCH, STD, BOUND, TOLERANCE = 32, (32, 64, 128, 256, 512, 1024), 6, 64, 0.02, 5.0, 0.25
LOSSES = {"exp(u) - u": lambda u: torch.exp(u) - u,
          "u - tanh(u)": lambda u: u - torch.tanh(u),
          "exp(u)": torch.exp,
          "u ** 2": lambda u: u ** 2}


class Net(nn.Module):
    def __init__(self, width, loss):
        super().__init__()
        self.loss = loss
        self.trunk = nn.Linear(16, width)
        self.head = nn.Linear(width, 4)
        for layer in (self.trunk, self.head):
            nn.init.normal_(layer.weight, std=STD)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        u = BOUND * torch.tanh(self.head(torch.relu(self.trunk(x))) / BOUND)    # exp needs a bounded input
        return LOSSES[self.loss](u).sum(-1)


def engine(loss):
    traced = trace(lambda width: Net(width, loss), lambda model: (torch.randn(8, 16),), None, {"x": "BF"},
                   axes={"width": (BASE, 2 * BASE)})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    return {name: (0 if r.init_std is None else r.init_std.get("width"), r.eps.get("width"))
            for name, r in rules.items()}


def gradient_rms(loss, width, seed, init):
    torch.manual_seed(seed)
    model = Net(width, loss).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p *= (width / BASE) ** float(init[name])
    model(torch.randn(BATCH, 16, dtype=torch.float64)).mean().backward()
    return {name: p.grad.pow(2).mean().sqrt().item() for name, p in model.named_parameters()}


def slope(points):
    xs, ys = zip(*((math.log(n), math.log(g)) for n, g in points))
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    residual = sum((y - my - b * (x - mx)) ** 2 for x, y in zip(xs, ys))
    return b, math.sqrt(residual / (len(xs) - 2) / sxx)


failed = False
for loss in LOSSES:
    rules = engine(loss)
    init = {name: exponent for name, (exponent, _) in rules.items()}
    runs = {(n, s): gradient_rms(loss, n, s, init) for n in WIDTHS for s in range(SEEDS)}
    print(f"loss = sum({loss})")
    for name, (exponent, eps) in rules.items():
        b, se = slope([(n, run[name]) for (n, _), run in runs.items()])
        miss = abs(b - float(eps)) > TOLERANCE
        failed |= miss
        print(f"  {name:13s} init n^{exponent}  engine eps n^{eps}  measured init gradient n^({b:+.2f} +- {se:.2f})"
              f"  {'MISS' if miss else 'ok'}")
sys.exit(int(failed))
