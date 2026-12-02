"""Stochastic-rounding noise against the batch diffusion of a step (validation of `precision.rounding`).

The shipped path (derive_for -> parameterize with the weak-force batch / duration schedule -> GraphModel ->
EngineOptimizer, Adam, slow memory) trains a tanh MLP on a fixed random teacher at a fixed token budget, its weights
stored in bf16 by `rounding.stochastic_round` after every step. Halfway through the run (the same normalised time at
every batch), from one saved state, J fresh minibatches each take one step; per parameter:

  - SR variance: Monte Carlo over K roundings of each stepped value x = w + Δ against the exact law (z test);
  - its level against `expected_variance` (Gaussian weights, Gaussian steps, at the measured RMS values) and the bound;
  - step diffusion: the per-entry variance of Δ over the J minibatches times (lifetime / h_0)^2, from the executed
    filter (`Transform.momentum_filter`, geometric: h_0 = a, lifetime a + c r/(1 - r), claim sde_step_diffusion) and its bias
    correction 1 - beta1^t when the transform divides it out;
  - the measured ratio Var_SR / diffusion^2 against `RoundingNoise.ratio(law=GAUSSIAN)`, with base values measured at
    the smallest width and largest batch of the same seed (the API's caller-supplied base values), and the log-log
    slopes of the ratio and of its three inputs against the engine's exponents.

Null: J replays of one batch from the saved state must give step diffusion exactly 0. Slope checks use 3 SE over
seeds (plus 0.05 for the fit over finitely many sizes); failures are printed and set the exit code.

    python -m experiments.precision_rounding [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.reporting import rms, slope

from tensor_engine.calculus import ADAM
from tensor_engine.claims import SDE_STEP_DIFFUSION
from tensor_engine.formats import BF16
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import parameterize
from tensor_engine.precision.rounding import (expected_variance, grid, rounding_noise, rounding_variance,
                                              stochastic_round)
from tensor_engine.precision.stagnation import StepLaw
from tensor_engine.sde import TrainingScale
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer

D_IN, D_OUT, BASE_WIDTH = 32, 10, 64
BASE_LR, BASE_EPS = 3e-3, 1e-8
TEACHER_SEED = 1234
OUT = Path("results") / "precision_rounding"
U = float(BF16.unit_roundoff)
LAW = StepLaw.GAUSSIAN


def task(batch: int, seed: int, label_noise: float):
    teacher = torch.Generator().manual_seed(TEACHER_SEED)
    a = torch.randn(D_IN, 64, generator=teacher) / math.sqrt(D_IN)
    b = torch.randn(64, D_OUT, generator=teacher) / 8
    gen = torch.Generator().manual_seed(1000 + seed)

    def draw():
        x = torch.randn(batch, 1, D_IN, generator=gen)
        labels = (torch.tanh(x @ a) @ b).argmax(-1)
        flip = torch.rand(labels.shape, generator=gen) < label_noise
        return {"x": x}, torch.where(flip, torch.randint(0, D_OUT, labels.shape, generator=gen), labels)
    return draw


def store(model, gen):
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(stochastic_round(p, BF16, gen).float())


def step(model, opt, batch):
    (y,), _ = model(None, inputs=batch[0])
    loss = F.cross_entropy(y.flatten(0, 1), batch[1].flatten(), reduction="sum") / y.shape[0]
    opt.zero_grad()
    loss.backward()
    opt.step()


def run(graph, d, rules, width, batch, max_batch, steps_at_max, seed, draws, roundings, label_noise):
    torch.manual_seed(seed)
    ratios = {"width": width / BASE_WIDTH, "batch": batch / max_batch, "tokens": 1.0}
    model = GraphModel(graph, d, rules, Shape({"in": D_IN, "hidden": BASE_WIDTH, "out": D_OUT}, ratios, {}))
    groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)
    opt = EngineOptimizer(groups)
    gen = torch.Generator().manual_seed(seed)
    store(model, gen)
    draw = task(batch, seed, label_noise)
    total = steps_at_max * max_batch // batch
    for _ in range(total // 2):
        step(model, opt, draw())
        store(model, gen)
    t = total // 2 + 1
    saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
    before = {name: p.detach().clone() for name, p in model.params.items()}

    def stepped(batches):
        out = []
        for batch_ in batches:
            model.load_state_dict(saved[0])
            opt.load_state_dict(copy.deepcopy(saved[1]))
            step(model, opt, batch_)
            out.append({name: (p.detach().clone(), p.grad.clone()) for name, p in model.params.items()})
        return out

    fresh = stepped([draw() for _ in range(draws)])
    replay = draw()
    replayed = stepped([replay] * draws)
    out = {}
    for group in groups:
        key = group["name"]
        beta1 = group["betas"][0]
        transform = group["transform"]
        (a,), ((c, r),) = (f := transform.momentum_filter(group["betas"])).taps, f.tails     # geometric
        correction = 1 - beta1 ** t if transform.bias_corrected else 1.0
        w = before[key]
        xs = torch.stack([s[key][0] for s in fresh])
        grads = torch.stack([s[key][1] for s in fresh]).double()
        noise = grads.var(0)     # per entry, over the minibatches
        mean_square = (grads.mean(0).square() - noise / draws).mean().item()     # unbiased |A|^2 per entry
        deltas = xs - w
        exact = rounding_variance(xs, BF16)
        mc = torch.stack([stochastic_round(xs, BF16, gen) for _ in range(roundings)]).var(0)
        lifetime = (SDE_STEP_DIFFUSION.evaluate(a=a, c=c, r=r) * correction / a) ** 2
        diffusion = deltas.var(0).mean().item() * lifetime
        null = (torch.stack([s[key][0] for s in replayed]) - w).var(0).max().item() * lifetime
        weight, update = rms(xs), rms(deltas)
        # unbiased sample variance of K draws of a two-point law: mu4 / K - var^2 (K - 3) / (K (K - 1)),
        # mu4 = var (ulp^2 - 3 var)
        spacing = grid(xs, BF16)[2]
        k = roundings
        spread = exact * (spacing ** 2 - 3 * exact) / k - exact ** 2 * (k - 3) / (k * (k - 1))
        mc_z = (mc - exact).sum().item() / math.sqrt(spread.sum().item())
        out[key.rsplit("__", 1)[0]] = {
            "sr_exact": exact.mean().item(), "mc_z": mc_z,
            "sr_expected": expected_variance(BF16, weight, update, LAW),
            "sr_bound": min(2 * U * weight * update, (U * weight) ** 2),
            "weight": weight, "update": update, "diffusion": math.sqrt(diffusion), "null": null,
            "ratio": exact.mean().item() / diffusion,
            "mean_to_noise": math.sqrt(max(mean_square, 0.0) / noise.mean().item()),
            "regime": "small" if update < U * weight / 2 else "large",
            "kurtosis": (xs.double() ** 4).mean().item() / weight ** 4,
            "step_abs": deltas.double().abs().mean().item() / update}
    return out


def cell_check(key, sel) -> list[str]:
    """One (param, width, batch) cell's failures over its seeds: the Monte Carlo SR variance off the exact law, a
    nonzero replayed-batch diffusion, the SR variance above its bound."""
    z = float(np.max(np.abs([r["mc_z"] for r in sel])))     # a NaN propagates: Python's max can skip it
    gates = ((z < 5, f"{key}: Monte Carlo SR variance off the exact law (|z| = {z:.1f})"),
             (all(r["null"] == 0 for r in sel), f"{key}: replayed batch has nonzero step diffusion"),
             (all(r["sr_exact"] <= r["sr_bound"] for r in sel), f"{key}: SR variance above the bound"))
    return [what for ok, what in gates if not ok]


def level_check(n, label, mean, se, kurtosis, step_abs) -> str | None:
    """A level's failure: its mean log(measured / predicted) beyond 3 SE of 0."""
    if abs(mean) <= 3 * se:
        return None
    return (f"{n} {label} level: log {mean:+.3f} +- {se:.3f}; stated Gaussian laws vs measured weight kurtosis "
            f"{kurtosis:.2f}, step mean|Δ|/RMS {step_abs:.2f}")


def slope_check(n, axis, measured, top, mean_to_noise) -> str | None:
    """A ratio slope's failure: off its prediction by more than 3 SE plus 0.05 (``measured``: quantity -> (slope, se,
    predicted); ``mean_to_noise`` at the axis' ``top`` value)."""
    got, se, pred = measured["ratio"]
    if abs(got - pred) <= 3 * se + 0.05:
        return None
    return (f"{n} ratio slope along {axis}: {got:+.2f} +- {se:.2f} vs {pred:+.2f}; measured slopes of its inputs "
            + ", ".join(f"{q} {measured[q][0]:+.2f} vs {measured[q][2]:+.2f}"
                        for q in ("weight", "update", "diffusion"))
            + f"; |A|/sigma_B at {axis} {top}: {mean_to_noise:.2f}")


def main(quick: bool, sweep: str, label_noise: float) -> int:
    sizes = {"full": ((64, 128, 256, 512), (16, 64, 256)), "batch": ((128,), (4, 16, 64)),
             "width": ((64, 128, 256, 512), (64,))}
    widths, batches = ((64, 128), (32, 128)) if quick else sizes[sweep]
    seeds = 2 if quick else 3
    steps_at_max, draws, roundings = (16, 4, 16) if quick else (64, 8, 64)
    graph = mlp(act="tanh")
    d = derive_for(graph, ADAM)
    scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    rules = parameterize(d, ADAM, training=scale, base_betas=DEFAULT_BETAS, base_eps=BASE_EPS)
    names = [n for n, r in d.params.items() if r.mu is not None]
    max_batch = max(batches)
    rows, records = [], {}
    for seed in range(seeds):
        for width in widths:
            for batch in batches:
                cell = run(graph, d, rules, width, batch, max_batch, steps_at_max, seed, draws, roundings,
                           label_noise)
                if width == widths[0] and batch == max_batch:
                    records[seed] = rounding_noise(d, ADAM, scale, BF16, {
                        n: (cell[n]["weight"], cell[n]["update"], cell[n]["diffusion"]) for n in names})
                rows += [{"seed": seed, "width": width, "batch": batch, "param": n, **cell[n]} for n in names]
    for r in rows:
        ratios = {"width": r["width"] / widths[0], "batch": r["batch"] / max_batch, "tokens": 1.0}
        r["predicted"] = records[r["seed"]][r["param"]].ratio(ratios, law=LAW)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rows_{sweep}_noise{label_noise:g}.json").write_text(json.dumps(rows, indent=1))
    failures = []
    print("constant-lr ratio exponents (small-update, large-update):",
          {n: tuple(map(str, records[0][n].exponents)) for n in names})
    print(f"{'param':6s} {'width':>5s} {'batch':>5s} {'regime':>6s} {'max|MC z|':>9s} {'exact/expected':>14s} "
          f"{'exact/bound':>11s} {'ratio':>9s} {'meas/pred':>9s} {'null':>5s} {'|A|/sigma_B':>11s}")
    for key in sorted({(r["param"], r["width"], r["batch"]) for r in rows}):
        sel = [r for r in rows if (r["param"], r["width"], r["batch"]) == key]
        mean = lambda f: float(np.mean([f(r) for r in sel]))
        z = float(np.max(np.abs([r["mc_z"] for r in sel])))
        failures += cell_check(key, sel)
        print(f"{key[0]:6s} {key[1]:5d} {key[2]:5d} {sel[0]['regime']:>6s} {z:9.2f} "
              f"{mean(lambda r: r['sr_exact'] / r['sr_expected']):14.3f} "
              f"{mean(lambda r: r['sr_exact'] / r['sr_bound']):11.3f} "
              f"{mean(lambda r: r['ratio']):9.3g} {mean(lambda r: r['ratio'] / r['predicted']):9.3f} "
              f"{max(r['null'] for r in sel):5.0g} {mean(lambda r: r['mean_to_noise']):11.3f}")
    print("\nlevels: mean over cells of log(measured / predicted), mean +- SE over seeds; Gaussian laws: "
          "weight kurtosis 3, step mean|Δ|/RMS 0.80")
    for n in names:
        for label, field in (("exact/expected", lambda r: r["sr_exact"] / r["sr_expected"]),
                             ("meas/pred", lambda r: r["ratio"] / r["predicted"])):
            per_seed = [np.mean([math.log(field(r)) for r in rows if r["param"] == n and r["seed"] == seed])
                        for seed in range(seeds)]
            mean, se = float(np.mean(per_seed)), float(np.std(per_seed, ddof=1) / math.sqrt(seeds))
            kurtosis = np.mean([r["kurtosis"] for r in rows if r["param"] == n])
            step_abs = np.mean([r["step_abs"] for r in rows if r["param"] == n])
            print(f"  {n:6s} {label:14s} {mean:+.3f} +- {se:.3f}  (weight kurtosis {kurtosis:.2f}, "
                  f"step mean|Δ|/RMS {step_abs:.2f})")
            if failure := level_check(n, label, mean, se, kurtosis, step_abs):
                failures.append(failure)
    exponent = {"weight": lambda rec: rec.weight.exponent, "update": lambda rec: rec.update.exponent,
                "diffusion": lambda rec: rec.diffusion.exponent}
    for axis, values, fixed in (("width", widths, ("batch", max_batch)), ("batch", batches, ("width", widths[-1]))):
        if len(values) < 2:
            print(f"\n{axis}: not swept")
            continue
        print(f"\nlog-log slopes along {axis} ({fixed[0]}={fixed[1]}): measured mean +- SE over seeds | predicted")
        for n in names:
            parts, measured = [], {}
            for quantity in ("ratio", "weight", "update", "diffusion"):
                slopes, predicted = [], []
                for seed in range(seeds):
                    sel = sorted((r for r in rows if r["param"] == n and r["seed"] == seed and r[fixed[0]] == fixed[1]),
                                 key=lambda r: r[axis])
                    if quantity == "ratio":
                        slopes.append(slope(values, [r["ratio"] for r in sel]))
                        predicted.append(slope(values, [r["predicted"] for r in sel]))
                    else:
                        power = 2 if quantity == "diffusion" else 1    # report the diffusion as a variance
                        slopes.append(power * slope(values, [r[quantity] for r in sel]))
                        predicted.append(power * float(exponent[quantity](records[seed][n]).get(axis)))
                se = float(np.std(slopes, ddof=1) / math.sqrt(seeds))
                pred = float(np.mean(predicted))
                measured[quantity] = (float(np.mean(slopes)), se, pred)
                parts.append(f"{quantity} {np.mean(slopes):+.2f}+-{se:.2f} | {pred:+.2f}")
            print(f"  {n:6s} " + "   ".join(parts))
            top = [r["mean_to_noise"] for r in rows if r["param"] == n and r[fixed[0]] == fixed[1]
                   and r[axis] == values[-1]]
            if failure := slope_check(n, axis, measured, values[-1], float(np.mean(top))):
                failures.append(failure)
    print("\nFAILED:" if failures else "\nall checks passed")
    for failure in failures:
        print("  " + failure)
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--sweep", choices=("full", "batch", "width"), default="full")
    parser.add_argument("--label-noise", type=float, default=0.0, help="probability of a uniformly random label")
    args = parser.parse_args()
    sys.exit(main(args.quick, args.sweep, args.label_noise))
