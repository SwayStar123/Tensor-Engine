"""A routed router's and members' gradient slopes along the experts: a top-k route's order-statistic law
(the selected logits climb the logit law's tail like sigma sqrt(2 ln(N / k)), so E Sum a^2 moves with N), by quadrature
on the graph's score op and the shipped route (autograd, i.i.d. N(0, sigma^2) logits at the engine's predicted RMS, an
i.i.d. cotangent: tokens independent), against the gradients on `validate.measure`'s path.

    PYTHONPATH=. python experiments/route_selection_gradient.py --router sqrt_softplus [--init 0.1] [--axis granularity]
    PYTHONPATH=. python experiments/route_selection_gradient.py --router softmax --no-normalize
"""
from __future__ import annotations

import argparse
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.checks import Fired
from tensor_engine.primitives import of
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _classes, _inputs, _ratios, _unrefused, at_measurement, mean_loss
from tests.slope_null import Mean, log_slope

BATCH, SEQ, RATIOS = 2, 16, (1, 2, 4)
TOKENS = BATCH * SEQ    # one seed's tokens: the rows a measured gradient's mean square averages
SEEDS = 128             # the router row's standard error is about 0.05 at 16 seeds
LAW_SE = 0.005
DRAWS = 400_000         # logit rows per size: the law's slope to a quadrature SE below `LAW_SE`
ROUTER, ROUTED, MEMBERS = "W_router", "routed", "members"


@cache
def _built(router: str, normalize: bool, axis: str) -> tuple:
    """(graph, rules, the model's shape at each ratio) of `route.moe_block` at the measurement's counts."""
    d = derive_for(at_measurement(moe_block(router, normalize=normalize), MOE_BASE, {}, batch=BATCH, seq=SEQ), ADAM)
    return d, _unrefused(parameterize(d, ADAM)), [Shape(MOE_BASE, _ratios(axis, r), {}) for r in RATIOS]


def _energies(scores, k: int, normalize: bool, eps: float, sigma: float, members: int) -> np.ndarray:
    """(Sum_e a_e^2 / N, Sum_e w_e^2 / N) per drawn row of N(0, sigma^2) logits: a the logits' gradient and w the
    members' weights (the cotangent's gradient) of the shipped route's output paired with an i.i.d. cotangent. Seeded 0
    on every call: every score map reads the same draws, which `law_groups`' paired contrasts rely on."""
    g = torch.Generator().manual_seed(0)
    s = (torch.randn(DRAWS, members, generator=g, dtype=torch.float64) * sigma).requires_grad_(True)
    u = torch.randn(DRAWS, members, 1, generator=g, dtype=torch.float64).requires_grad_(True)
    torch_ops.route(scores(s), u, k, normalize=normalize, eps=eps).sum().backward()
    return np.stack([s.grad.square().sum(-1).numpy(), u.grad.square().sum((-1, -2)).numpy()]) / members


@cache
def law_groups(router: str, normalize: bool = True, axis: str = "experts", init: float = 1.0) -> dict[str, np.ndarray]:
    """Per group of `TOKENS` quadrature rows, the slope along ``axis`` of 1/2 log of the group's `_energies` mean over
    the ratios, for `route.moe_block`'s router (`ROUTER`) and members' weights (`MEMBERS`) at the predicted logit RMS
    times ``init``. Group j holds the same draws (seed 0) for every score map: contrasts between maps are paired."""
    d, rules, shapes = _built(router, normalize, axis)
    route, logits = d.graph.tensors[ROUTED].producer, d.graph.tensors[ROUTER]
    score = route.inputs[0].producer

    def scores(s):
        return of(score).run(score, [s], None, None)
    x = np.log(RATIOS)
    weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    slopes = 0.0
    for w, shape in zip(weights, shapes):
        model = GraphModel(d.graph, d, rules, shape)
        sigma = init * math.sqrt(np.mean(np.square(model.predicted_rms(SEQ, batch=BATCH)[ROUTER])))
        energy = _energies(scores, model.ctx.size(route.attrs["top_dim"]), route.attrs["normalize"],
                           route.attrs["eps"], sigma, model.ctx.size(logits.dims[-1]))
        slopes = slopes + w * 0.5 * np.log(energy.reshape(2, -1, TOKENS).mean(-1))
    return dict(zip((ROUTER, MEMBERS), slopes))


def law(router: str, normalize: bool = True, axis: str = "experts", init: float = 1.0) -> dict[str, Mean]:
    """The law's slopes on `measured`'s estimator: the mean over `law_groups`, its standard error their spread."""
    return {name: Mean.of(groups) for name, groups in law_groups(router, normalize, axis, init).items()}


@cache
def measured(router: str, normalize: bool = True, axis: str = "experts", init: float = 1.0) -> dict[str, Mean]:
    """Each parameter's gradient RMS slope along ``axis`` at init in `route.moe_block`, per seed, on
    `validate.measure`'s path (its inputs, targets and mean loss); the router's weight scaled by ``init`` after its
    rule's draw."""
    d, rules, shapes = _built(router, normalize, axis)
    found: dict[str, list] = {}
    for shape in shapes:
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(d.graph, d, rules, shape)
            with torch.no_grad():
                model.params[f"{ROUTER}__0"].mul_(init)
            targets = torch.randint(0, _classes(d.graph, shape), (BATCH, SEQ))
            logits, _ = model(None, record=True, inputs=_inputs(d.graph, shape, BATCH, SEQ))
            mean_loss(d.graph, logits, targets, BATCH, shape.ratios).backward()
            for key, p in model.params.items():
                if p.grad is not None:
                    found.setdefault(key.rsplit("__", 1)[0], []).append(p.grad.square().mean().sqrt().item())
    return {name: Mean.of([log_slope(RATIOS, values[seed::SEEDS]) for seed in range(SEEDS)])
            for name, values in found.items()}


def law_misses(router: str, normalize: bool = True, axis: str = "experts", init: float = 1.0,
               row: str = ROUTER) -> Fired:
    """Whether the measured gradient slope of ``row`` (the router, or a members' weight read at the `MEMBERS` law)
    misses `law` beyond their difference's band (`Mean.within`: the seeds' spread and the quadrature's standard
    error). One row's band: the rows of one run share their seeds, and no level is split over them."""
    derived = law(router, normalize, axis, init)[ROUTER if row == ROUTER else MEMBERS]
    return not (measured(router, normalize, axis, init)[row] - derived).within(0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", default="sqrt_softplus")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--axis", default="experts", choices=("experts", "granularity"))
    parser.add_argument("--init", type=float, default=1.0, help="scales the router's weight after its rule's draw")
    args = parser.parse_args()
    for name, m in law(args.router, not args.no_normalize, args.axis, args.init).items():
        print(f"law      {name:14s} {m.value:+.3f} +- {m.se:.3f}")
    for name, m in measured(args.router, not args.no_normalize, args.axis, args.init).items():
        print(f"measured {name:14s} {m.value:+.3f} +- {m.se:.3f}")


if __name__ == "__main__":
    main()
