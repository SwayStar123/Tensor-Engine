"""Trained regime of a saturated change (`crossover.SATURATED`) on `tests/test_saturated_change.NormedProjection`
under the engine's rules (shipped path: `Traced.init_`, `param_groups`, `EngineOptimizer`):

    python -m experiments.saturated_transient --lr 0.01 --seeds 4 --steps 1,2,5,10,30,100

Measured: the per-step change of the head input's gain-free RMS norm rn on a probe batch, fitted slope over widths.
Predicted, nothing fitted across widths: each seed's ratio-1 init u_0, accumulated change A_{t-1} and step D_t scaled
by the derived forward (f) and change (c) exponents of the head input,

    change_t(r) = rms(rn(u_0 r^f + (A_{t-1} + D_t) r^c) - rn(u_0 r^f + A_{t-1} r^c)),

so the slope falls from the uncapped exponent to the capped one as A outgrows u_0 r^f (the trained steps' width-flat
A and D carry the first step's derived exponent: a premise the measured slopes test). 4 seeds, widths 32 .. 2048,
measured / predicted slope by step:

    lr 1e-2: +0.40/+0.39 (1), +0.07/+0.06 (10), -0.09/-0.03 (30)
    lr 1e-3: +0.49/+0.49 (1), +0.31/+0.16 (30), -0.25/-0.00 (100)

The lag at lr 1e-3: the step D and the summed A acquire width exponents -0.17 / -0.14 at step 10 and -0.80 / -0.47
at 100, alike at --betas 0.9,0.5 / 0.9,0.95 / 0.9,0.999: not Adam's memory but the trained direction losing the first
step's width-flatness (underived).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.parameterization import factor_branches
from tensor_engine.torch_optim import EngineOptimizer
from tests.test_saturated_change import EXAMPLE, NormedProjection

BASE = 32


def _run(traced, d, rules, width: int, seed: int, lr: float, steps: int, betas, fresh: bool) -> list[torch.Tensor]:
    """The head's input on a probe batch after each of ``steps`` steps (index 0: init); ``fresh``: a new batch per
    step, labelled by a fixed random linear teacher, else one batch of random labels throughout."""
    torch.manual_seed(seed)
    model, scale = NormedProjection(width), {"width": width}
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d), derivation=d)
    opt = EngineOptimizer(traced.param_groups(model, rules, scale, lr, 1e-12, optimizer=ADAM, base_betas=betas,
                                              reference=traced.bases))
    data = torch.Generator().manual_seed(1000 + seed)
    x, y, probe = torch.randn(64, 16, generator=data), torch.randint(0, 8, (64,), generator=data), torch.randn(
        64, 16, generator=data)
    teacher = torch.randn(16, 8, generator=data)
    head = []
    for t in range(steps + 1):
        if t:
            if fresh:
                x = torch.randn(64, 16, generator=data)
                y = (x @ teacher).argmax(-1)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        with torch.no_grad():
            head.append(model.proj(torch.relu(model.up(probe))).double())
    return head


def _change(before: torch.Tensor, after: torch.Tensor) -> float:
    return (F.rms_norm(after, (16,)) - F.rms_norm(before, (16,))).pow(2).mean().sqrt().item()


def _rms(t: torch.Tensor) -> float:
    return t.pow(2).mean().sqrt().item()


def _slope(ratios, values) -> float:
    return float(np.polyfit(np.log(ratios), np.log(values), 1)[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", default="1,2,5,10,30,100")
    parser.add_argument("--ratios", default="1,4,16,64")
    parser.add_argument("--betas", default="0.9,0.95")
    parser.add_argument("--fresh", action="store_true", help="a fresh teacher-labelled batch per step")
    args = parser.parse_args()
    steps, ratios = [int(s) for s in args.steps.split(",")], [float(r) for r in args.ratios.split(",")]
    betas = tuple(float(b) for b in args.betas.split(","))
    traced = trace(NormedProjection, EXAMPLE, (16, BASE), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    f, c = d.forward["proj.weight"].get("width"), d.delta["proj.weight"].get("width")
    print(f"head input exponents: forward {f}, change {c}; lr {args.lr}, {args.seeds} seeds, widths "
          f"{[int(BASE * r) for r in ratios]}")
    runs = {(r, s): _run(traced, d, rules, int(BASE * r), s, args.lr, max(steps), betas, args.fresh)
            for r in ratios for s in range(args.seeds)}
    for t in steps:
        measured = [math.sqrt(np.mean([_change(runs[r, s][t - 1], runs[r, s][t]) ** 2 for s in range(args.seeds)]))
                    for r in ratios]
        predicted = []
        for r in ratios:
            sq = []
            for s in range(args.seeds):
                head = runs[1.0, s]
                before = head[0] * r ** float(f) + (head[t - 1] - head[0]) * r ** float(c)
                sq.append(_change(before, before + (head[t] - head[t - 1]) * r ** float(c)) ** 2)
            predicted.append(math.sqrt(np.mean(sq)))
        terms = {name: _slope(ratios, [math.sqrt(np.mean([_rms(term(runs[r, s])) ** 2 for s in range(args.seeds)]))
                                       for r in ratios])
                 for name, term in (("D", lambda h: h[t] - h[t - 1]), ("A", lambda h: h[t - 1] - h[0]))
                 if t > 1 or name == "D"}
        print(f"step {t:4d} measured slope {_slope(ratios, measured):+.2f} predicted {_slope(ratios, predicted):+.2f}  "
              f"head input {' '.join(f'{k} {v:+.2f}' for k, v in terms.items())}  "
              f"change {' '.join(f'{v:.2e}' for v in measured)}")


if __name__ == "__main__":
    main()
