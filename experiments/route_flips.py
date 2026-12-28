"""Selection flips in top-k routing, measured through the public API against the engine and a paper analysis of the flips (unverified).

One optimizer step of a traced sigmoid-router MoE block (`trace` -> `derive_for` -> `parameterize` -> `EngineOptimizer`)
splits exactly as Delta y = H + J: H the routed output's change with the pre-step selection held
(`validate.HeldSelection`), J the flips' part. Per point: ||Delta y||, ||H||, ||J|| (RMS over positions and
coordinates), the flip fraction p (positions whose selected set changed), the contrast ||J|| / sqrt(p), the score step
r (RMS over positions of the oscillation over the experts of the logits' change) and the cutoff gap G (RMS of the k-th
minus the (k+1)-th logit; selecting on the sigmoid scores is selecting on the logits). Slopes are log-log over the
sizes, one per seed (`fit`); `tests/test_route_flips.py` calibrates their test.

That analysis: p ~ (r / G)^beta (beta = 1, Gaussian logits), ||J|| ~ sqrt(p) x contrast, so at a small step over a fixed gap the
flips give r^1/2 against the smooth part's r. The engine's route change carries both (claims.ROUTE_FLIP); its held
reading (`Assumptions.held_selection`) is H alone.

Cases:
* ``duration``: the engine's batch / duration schedule (`TrainingScale.noise_dominated`, gamma_D = -1/2) scales every
  lr as tokens^-1/2 at fixed batch; on a router whose gap is pinned Theta(1) (`derive_for`'s ``init``) the score step
  vanishes along tokens;
* ``width``: the engine's own router (init n^-1, lr n^-1), first step: gap ~ n^-1/2 against a Theta(1) step (by
  the unverified analysis p grows toward saturation);
* ``top1``: normalised top-1, whose router the loss is invariant to (`onset.invariant_params`): its gradient (float64)
  and its logits' change along width.

Run: ``python -m experiments.route_flips [--seeds 5] [--case duration|width|top1 ...]`` (about a minute on 4 cores).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments._context import default_dtype
from tensor_engine import ADAM, EngineOptimizer, Mono, derive_for, factor_branches, parameterize, trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import invariant_params
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.route import route
from tensor_engine.sde import TrainingScale
from tensor_engine.solve import evaluate
from tensor_engine.validate import HeldSelection

INPUTS, CLASSES, EXPERTS, TOP, SEQ = 16, 16, 8, 2, 128
BATCH, BASE_TOKENS, BETAS = 64, 1e6, (0.9, 0.99)
WEAK = TrainingScale.noise_dominated("experts", duration_exponent=Fraction(-1, 2))
ROUTER = "router.weight"                # the router's use: its output is the logits
TOKEN_RATIOS, WIDTHS = (16, 64, 256, 1024, 4096, 16384), (32, 64, 128, 256)


class MoE(nn.Module):
    """A Gaussian feature vector per position (every position distinct) -> linear -> RMSNorm -> sigmoid router -> top-k
    route over GELU experts -> residual -> RMSNorm -> head. The router's base init std is width^-1/2: logits of RMS 1 at
    the base width (the user's base constant)."""

    def __init__(self, width: int, top: int = TOP):
        super().__init__()
        self.embed = nn.Linear(INPUTS, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.router = nn.Linear(width, EXPERTS, bias=False)
        nn.init.normal_(self.router.weight, std=width ** -0.5)
        self.w_up = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(EXPERTS, width, width) / width ** 0.5)
        self.norm_f = nn.RMSNorm(width)
        self.head = nn.Linear(width, CLASSES, bias=False)
        self.top = top

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        return self.head(self.norm_f(h + route(torch.sigmoid(self.router(a)), values, self.top)))


def example(model):
    return (torch.randn(2, 8, INPUTS),)


def traced_rules(top: int = TOP, pinned: bool = False, training: TrainingScale | None = None):
    """The traced block, its Adam derivation and rules; ``pinned``: the router's effective init held at n^-1/2 and its
    norm's at 1, so the logits are Theta(1) at every width (a fixed-gap router)."""
    traced = trace(lambda width: MoE(width, top), example, (32, 64), {"x": "BTF"},
                   scale_bases={"batch": BATCH, "tokens": BASE_TOKENS}, objective=CROSS_ENTROPY)
    init = {ROUTER: Mono.of(width=-0.5), "norm.weight": Mono()} if pinned else None
    derivation = derive_for(traced.graph, ADAM, init=init)
    return traced, derivation, parameterize(derivation, ADAM, training=training)


def scheduled(derivation, rules, axis: str = "tokens", held: bool = False):
    """The engine's per-step forward and change exponents along ``axis`` when every parameter's step moves with its
    rule's lr along it (a step is linear in the lr: `solve.evaluate` with each mu shifted); ``held``: its held reading
    (`Assumptions.held_selection`)."""
    scales = {name: s if s.mu is None else replace(s, mu=s.mu + Mono.of(**{axis: rules[name].lr.get(axis)}))
              for name, s in derivation.scales.items()}      # an unstepped parameter has no step to move
    e = evaluate(derivation.graph, scales, replace(derivation.assumptions, propagation=None, grown_starts=None,
                                                   held_selection=held), derivation.evaluated_factors)
    return e.forward, e.delta


def step_over_margin(forward, delta, axis: str) -> float:
    """The derived exponent of r / G along ``axis``: the logits' change over their scale (the margin's)."""
    return float(delta[ROUTER].get(axis) - forward[ROUTER].get(axis))


def built(traced, derivation, rules, scale: dict, seed: int, base_lr: float, top: int = TOP, steps: int = 1):
    """The model at ``scale`` and its optimizer, for a run of ``steps`` steps at every build (as `step` runs)."""
    torch.manual_seed(seed)
    model = MoE(scale["width"], top)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation),
                             derivation=derivation)
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, base_lr=base_lr, base_eps=1e-8, base_betas=BETAS,
                                 optimizer=ADAM, reference=traced.bases, base_steps=(steps, steps))
    return model, EngineOptimizer(groups)


def data(seed: int):
    generator = torch.Generator().manual_seed(10_000 + seed)
    return (torch.randn(BATCH, SEQ, INPUTS, generator=generator),
            torch.randint(0, CLASSES, (BATCH, SEQ), generator=generator))


@dataclass(frozen=True)
class Step:
    delta: float          # ||Delta y||
    held: float           # ||H||
    flips: float          # ||J||
    flip_fraction: float  # p
    contrast: float       # ||J|| / sqrt(p)
    score_step: float     # r
    gap: float            # G


def router_weight(model) -> torch.Tensor:
    """The router's stored weight (the leaf under a parametrization)."""
    return next(p for name, p in model.named_parameters() if name.startswith("router."))


def rms(t: torch.Tensor) -> float:
    return t.square().mean().sqrt().item()


def step(model, opt, x, targets, top: int = TOP, warmup: int = 3) -> Step:
    """``warmup`` steps, then one measured step, all on the same batch."""
    def loss():
        return F.cross_entropy(model(x).flatten(0, 1), targets.flatten())

    for _ in range(warmup):
        opt.zero_grad()
        loss().backward()
        opt.step()
    seen = {}
    hooks = [model.router.register_forward_hook(lambda m, i, o: seen.__setitem__("logits", o.detach())),
             model.embed.register_forward_hook(lambda m, i, o: seen.__setitem__("h", o.detach())),
             model.norm_f.register_forward_pre_hook(lambda m, i: seen.__setitem__("stream", i[0].detach()))]

    def measured():         # the logits and the routed output (the final norm's input minus the residual)
        return seen["logits"], seen["stream"] - seen["h"]

    try:
        with HeldSelection() as held:
            opt.zero_grad()
            value = loss()
            l0, y0 = measured()
            value.backward()
            opt.step()
            held.rewind()
            with torch.no_grad():
                model(x)
            y_held = measured()[1]
        with torch.no_grad():
            model(x)
        l1, y1 = measured()
    finally:
        for hook in hooks:
            hook.remove()
    selected = lambda logits: logits.topk(top, dim=-1).indices.sort(-1).values      # noqa: E731
    p = (selected(l0) != selected(l1)).any(-1).float().mean().item()
    dl = l1 - l0
    ranked = l0.sort(-1, descending=True).values
    jump = rms(y1 - y_held)
    return Step(rms(y1 - y0), rms(y_held - y0), jump, p, jump / p ** 0.5 if p else float("nan"),
                rms(dl.amax(-1) - dl.amin(-1)), rms(ranked[..., top - 1] - ranked[..., top]))


def sweep(traced, derivation, rules, scales, seeds, base_lr: float, top: int = TOP, warmup: int = 3):
    """{field: seeds x points array}, one point per scale, one row per seed of ``seeds``."""
    table = [[step(*built(traced, derivation, rules, scale, seed, base_lr, top, warmup + 1), *data(seed), top, warmup)
              for scale in scales] for seed in seeds]
    return {f.name: np.array([[getattr(s, f.name) for s in row] for row in table]) for f in fields(Step)}


def fit(sizes, values, correction: float | None = None) -> np.ndarray:
    """Per-seed least squares of log v (values: seeds x sizes) on (1, log s), and with ``correction`` also s^correction
    (the law's first relative correction, its exponent derived by the caller): coefficients x seeds, row 1 the slope."""
    values = np.asarray(values)
    if not (values > 0).all():
        raise ValueError("a zero measurement: too few positions at this point")
    s = np.asarray(sizes, float)
    terms = [np.ones_like(s), np.log(s)] + ([] if correction is None else [s ** correction])
    return np.linalg.lstsq(np.stack(terms, 1), np.log(values).T, rcond=None)[0]


def duration_case(seeds, ratios=TOKEN_RATIOS, base_lr: float = 1e-2):
    """Along tokens at fixed batch and width 64, under the engine's schedule, on the pinned router: (the engine's
    forward and change exponents along tokens, its held reading's, the table)."""
    traced, derivation, rules = traced_rules(pinned=True, training=WEAK)
    scales = [{"width": 64, "batch": BATCH, "tokens": BASE_TOKENS * ratio} for ratio in ratios]
    return (scheduled(derivation, rules), scheduled(derivation, rules, held=True),
            sweep(traced, derivation, rules, scales, seeds, base_lr))


def width_case(seeds, widths=WIDTHS, base_lr: float = 1e-2, top: int = TOP):
    """Along width, first step at init, the engine's own rules: (derivation, table)."""
    traced, derivation, rules = traced_rules(top)
    scales = [{"width": w, "batch": BATCH, "tokens": BASE_TOKENS} for w in widths]
    return derivation, sweep(traced, derivation, rules, scales, seeds, base_lr, top, warmup=0)


def router_gradients(seed: int = 0, width: int = 64) -> dict[int, float]:
    """max |gradient| of the router's stored weight at k = 1 and k = 2 in float64, by k."""
    out = {}
    for top in (1, 2):
        traced, derivation, rules = traced_rules(top)
        with default_dtype(torch.float64):
            model, _ = built(traced, derivation, rules, {"width": width, "batch": BATCH, "tokens": BASE_TOKENS}, seed,
                             1e-2, top)
            x, targets = data(seed)
            F.cross_entropy(model(x.double()).flatten(0, 1), targets.flatten()).backward()
        out[top] = router_weight(model).grad.abs().max().item()
    return out


def report(name: str, sizes, table, correction: float | None = None):
    print(f"\n{name}: sizes {sizes}" + ("" if correction is None else f", slopes corrected by s^{correction:g}"))
    for f, values in table.items():
        s = fit(sizes, values, correction)[1]
        print(f"  {f:14s} " + " ".join(f"{m:9.3g}" for m in values.mean(0))
              + f"   slope {s.mean():+.3f} (se {s.std(ddof=1) / len(s) ** 0.5:.3f})")
    print("  J/H            " + " ".join(f"{m:9.3g}" for m in (table["flips"] / table["held"]).mean(0)))
    local = {f: np.diff(np.log(table[f].mean(0))) / np.diff(np.log(sizes)) for f in ("score_step", "held", "flips")}
    print("  local slopes   " + "; ".join(f"{f} " + " ".join(f"{s:+.2f}" for s in v) for f, v in local.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--case", choices=("duration", "width", "top1"), action="append")
    args = parser.parse_args()
    cases = args.case or ("duration", "width", "top1")
    if "duration" in cases:
        (forward, delta), (_, held), table = duration_case(range(args.seeds))
        print("engine along tokens: logits forward", forward[ROUTER], " logits delta", delta[ROUTER],
              " routed delta", delta["route"], " held", held["route"])
        report("duration (tokens / base)", TOKEN_RATIOS, table, step_over_margin(forward, delta, "tokens"))
    for top in (2, 1) if "width" in cases or "top1" in cases else ():
        if top == 2 and "width" not in cases or top == 1 and "top1" not in cases:
            continue
        derivation, table = width_case(range(args.seeds), top=top)
        print(f"\nengine along width, k = {top}: logits forward", derivation.forward[ROUTER], " logits delta",
              derivation.delta[ROUTER], " routed delta", derivation.delta["route"])
        report(f"width, k = {top}", WIDTHS, table)
    if "top1" in cases:
        traced, _, rules = traced_rules(1)
        print("\ntop1: loss-invariant parameters", sorted(invariant_params(traced.graph)), " router rule: lr",
              rules[ROUTER].lr, " eps", rules[ROUTER].eps)
        print("float64 router max |grad| by k:", router_gradients())


if __name__ == "__main__":
    main()
