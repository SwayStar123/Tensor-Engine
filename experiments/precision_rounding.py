"""Stochastic-rounding noise against the update's batch noise (validation of `precision.rounding`).

The shipped path (derive_for -> parameterize with the weak-force batch / duration schedule -> GraphModel ->
EngineOptimizer, Adam) trains a tanh MLP on a fixed random teacher at a fixed token budget, with weights stored in bf16
by stochastic rounding after every step (the SR arm) or in fp32 (the null arm). Halfway through the run (the same
normalised time at every batch), from one state, J fresh minibatches each take one step; per parameter:

  - SR variance: Monte Carlo over K roundings of each stepped value x = w + Δ, against the exact law (|x| - a)(b - |x|)
    and against the bound min(2u|x||Δ|, u^2 x^2) evaluated on the RMS values;
  - batch noise: the per-entry variance of Δ over the J minibatches, integrated over Adam's momentum filter (times
    (1 - beta1^t) / (1 - beta1): the executed filter's bias correction and unit DC gain);
  - the measured ratio Var_SR / σ^2 against the engine's prediction `RoundingNoise.ratio`, with base values measured at
    the smallest width and largest batch of the same seed (the caller-supplied base values of the API).

Three seeds. Null arm: fp32 storage has no rounding noise (SR variance exactly 0 at fp32 inputs).

    python -m experiments.precision_rounding [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine.calculus import ADAM
from tensor_engine.formats import BF16, FP32
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterize import parameterize
from tensor_engine.precision.rounding import rounding_noise
from tensor_engine.sde import TrainingScale
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.test_precision_rounding import sr_variance_torch, stochastic_round

D_IN, D_OUT, BASE_WIDTH = 32, 10, 64
BASE_LR, BASE_EPS = 3e-3, 1e-8
TEACHER_SEED = 1234
OUT = Path("results") / "precision_rounding"
U = float(BF16.unit_roundoff)


def task(batch: int, seed: int):
    teacher = torch.Generator().manual_seed(TEACHER_SEED)
    a = torch.randn(D_IN, 64, generator=teacher) / math.sqrt(D_IN)
    b = torch.randn(64, D_OUT, generator=teacher) / 8
    gen = torch.Generator().manual_seed(1000 + seed)

    def draw():
        x = torch.randn(batch, 1, D_IN, generator=gen)
        return {"x": x}, (torch.tanh(x @ a) @ b).argmax(-1)
    return draw


def loss_on(model, inputs, targets):
    (y,), _ = model(None, inputs=inputs)
    return F.cross_entropy(y.flatten(0, 1), targets.flatten(), reduction="sum") / y.shape[0]


def step(model, opt, batch, store, gen):
    opt.zero_grad()
    loss = loss_on(model, *batch)
    loss.backward()
    opt.step()
    if store:
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(stochastic_round(p, BF16, gen).float())
    return float(loss.detach())


def run(graph, d, rules, width, batch, max_batch, steps_at_max, seed, store, draws, roundings):
    torch.manual_seed(seed)
    ratios = {"width": width / BASE_WIDTH, "batch": batch / max_batch, "tokens": 1.0}
    model = GraphModel(graph, d, rules, Shape({"in": D_IN, "hidden": BASE_WIDTH, "out": D_OUT}, ratios, {}))
    groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM)
    opt = EngineOptimizer(groups)
    gen = torch.Generator().manual_seed(seed)
    if store:
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(stochastic_round(p, BF16, gen).float())
    draw = task(batch, seed)
    total = steps_at_max * max_batch // batch
    for _ in range(total // 2):
        step(model, opt, draw(), store, gen)
    t = total // 2 + 1
    saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
    before = {name: p.detach().clone() for name, p in model.params.items()}
    stepped = []
    replay = draw()     # null arm: every draw replays this batch, so the measured batch noise must be exactly 0
    for _ in range(draws):
        model.load_state_dict(saved[0])
        opt.load_state_dict(copy.deepcopy(saved[1]))
        step(model, opt, draw() if store else replay, False, gen)
        stepped.append({name: (before[name], p.detach().clone()) for name, p in model.params.items()})
    out = {}
    for group in groups:
        key = group["name"]
        name = key.rsplit("__", 1)[0]
        beta1 = group["betas"][0]
        w = stepped[0][key][0]
        xs = torch.stack([s[key][1] for s in stepped])
        deltas = xs - w
        fmt = BF16 if store else FP32     # null arm: fp32 values on the fp32 grid have no rounding variance
        exact = sr_variance_torch(xs, fmt)
        mc = torch.stack([stochastic_round(xs, fmt, gen) for _ in range(roundings)]).var(0).mean()
        realized = deltas.var(0).mean().item()
        noise = realized * ((1 - beta1 ** t) / (1 - beta1)) ** 2
        rms = lambda v: v.double().square().mean().sqrt().item()
        weight, update = rms(xs), rms(deltas)
        out[name] = {"sr_exact": exact.mean().item(), "sr_mc": mc.item(),
                     "sr_bound": min(2 * U * weight * update, (U * weight) ** 2),
                     "weight": weight, "update": update, "noise": math.sqrt(noise),
                     "ratio": exact.mean().item() / noise if store else None, "regime": "small" if update < U * weight / 2 else "large"}
    test = task(1024, 10_000 + seed)()
    with torch.no_grad():
        out["loss"] = float(loss_on(model, *test))
    return out


def main(quick: bool):
    widths = (64, 128) if quick else (64, 128, 256, 512)
    batches = (32, 128) if quick else (16, 64, 256)
    seeds = 1 if quick else 3
    steps_at_max, draws, roundings = (16, 4, 16) if quick else (64, 8, 64)
    graph = mlp(act="tanh")
    d = derive_for(graph, ADAM)
    scale = TrainingScale.weak_force()
    rules = parameterize(d, ADAM, training=scale)
    names = [n for n, r in d.params.items() if r.mu is not None]
    max_batch = max(batches)
    rows = []
    for seed in range(seeds):
        base = run(graph, d, rules, widths[0], max_batch, max_batch, steps_at_max, seed, True, draws, roundings)
        records = rounding_noise(d, ADAM, scale, BF16,
                                 {n: (base[n]["weight"], base[n]["update"], base[n]["noise"]) for n in names})
        for width in widths:
            for batch in batches:
                sr = run(graph, d, rules, width, batch, max_batch, steps_at_max, seed, True, draws, roundings)
                null = run(graph, d, rules, width, batch, max_batch, steps_at_max, seed, False, draws, roundings)
                for n in names:
                    ratios = {"width": width / widths[0], "batch": batch / max_batch, "tokens": 1.0}
                    rows.append({"seed": seed, "width": width, "batch": batch, "param": n, **sr[n],
                                 "predicted_ratio": records[n].ratio(ratios), "null_sr": null[n]["sr_mc"],
                                 "null_noise": null[n]["noise"],
                                 "loss_sr": sr["loss"], "loss_fp32": null["loss"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1))
    print("exponents (small-update, large-update):",
          {n: tuple(map(str, records[n].exponents)) for n in names})
    print(f"{'param':6s} {'width':>5s} {'batch':>5s} {'regime':>6s} {'MC/exact':>9s} {'exact/bound':>11s} "
          f"{'ratio':>9s} {'predicted':>9s} {'meas/pred':>9s} {'null SR, noise':>14s}")
    for key in sorted({(r["param"], r["width"], r["batch"]) for r in rows}):
        sel = [r for r in rows if (r["param"], r["width"], r["batch"]) == key]
        mean = lambda f: float(np.mean([f(r) for r in sel]))
        print(f"{key[0]:6s} {key[1]:5d} {key[2]:5d} {sel[0]['regime']:>6s} {mean(lambda r: r['sr_mc'] / r['sr_exact']):9.3f} "
              f"{mean(lambda r: r['sr_exact'] / r['sr_bound']):11.3f} {mean(lambda r: r['ratio']):9.3g} "
              f"{mean(lambda r: r['predicted_ratio']):9.3g} "
              f"{math.exp(mean(lambda r: math.log(r['ratio'] / r['predicted_ratio']))):9.3f} "
              f"{max(r['null_sr'] for r in sel):6.0g} {max(r['null_noise'] for r in sel):6.0g}")
    for axis, values, fixed in (("width", widths, ("batch", max_batch)), ("batch", batches, ("width", widths[-1]))):
        print(f"\nlog-log slope of the measured ratio along {axis} ({fixed[0]}={fixed[1]}), mean [min,max] over seeds")
        for n in names:
            slopes = []
            for seed in range(seeds):
                sel = sorted((r for r in rows if r["param"] == n and r["seed"] == seed and r[fixed[0]] == fixed[1]),
                             key=lambda r: r[axis])
                slopes.append(np.polyfit(np.log(values), np.log([r["ratio"] for r in sel]), 1)[0])
                pred = np.polyfit(np.log(values), np.log([r["predicted_ratio"] for r in sel]), 1)[0]
            print(f"  {n:6s} measured {np.mean(slopes):+.2f} [{min(slopes):+.2f},{max(slopes):+.2f}]  predicted {pred:+.2f}")
    print("\nfinal test loss SR-bf16 vs fp32 (mean over seeds, widths, batches):",
          f"{np.mean([r['loss_sr'] for r in rows]):.4f} vs {np.mean([r['loss_fp32'] for r in rows]):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
