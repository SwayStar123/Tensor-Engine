"""Compounding rounding bias in low-precision Adam states (validation of `tensor_engine.compounding`).

Sections (each a few CPU minutes; three seeds where a statistic is sampled; the null is an fp64 EMA of the very same
gradients, so it isolates the state rounding at the operating point):
* kernels: a constant gradient into every torch / engine Adam path: v's stall level vs `constant_level`.
* noise: stationary Gaussian gradients: E[v] / E[v_null] and the step ratio over time vs `ratchet_path`; entries
  whose v ever decreased (frozen: none).
* shift: the gradient variance drops 100x (or spikes once 30x): frozen v keeps its level, the null forgets it.
* update: the engine-parametrised MLP trained full-batch (structured steps) with bf16 weights, across widths:
  realised over intended fc2 displacement vs `update_bias`, the loss, and the stall / quantise onsets; the null is fp32
  master weights.
* flush: one fp16 Adam step on the engine-parametrised MLP across widths: v entries left zero vs `flush_gradient`,
  non-finite parameters vs the window (m nonzero, v zero, eps vanishing), and eps at the flush gradient.
* accumulate: micro-batch gradients summed by autograd into bf16 .grad: identical ones vs `constant_level`,
  independent ones vs `accumulation_path` (per entry, from the increments' mean and sd); the late micro-batches' share.
* train: the MLP trained with bf16 / fp16 / fp32 parameters (torch Adam) and with fp32 parameters but bf16 states
  (EngineOptimizer): v / v_null, the step ratio and the loss.

    python -m experiments.compounding_bias --section all
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.precision_emulation import FORMAT_OF
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.compounding import (Base, Execution, accumulation_path, constant_level, exponents,
                                       flush_gradient, flushed_fraction, freezes, onsets, ratchet_path, update_bias,
                                       vanishes)
from tensor_engine.formats import FP32
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.torch_optim import EngineOptimizer

SEEDS = (0, 1, 2)
BETAS = (0.9, 0.999)
D_IN = 16


def f32(x: float) -> Fraction:
    return Fraction(float(np.float32(x)))


def _rebased(rules, eps):
    """``rules`` executed at base betas `BETAS` and ``eps`` (each arm's), on rules derived without batch / duration
    clocks (whose records would read the base)."""
    base = ADAM.with_base(betas=BETAS, eps=eps).base
    return {name: replace(rule, base=base) if rule.base else rule for name, rule in rules.items()}


def adam(p, path: str, beta2: float = BETAS[1], lr: float = 1e-3, eps: float = 1e-8):
    if path == "engine":
        return EngineOptimizer([dict(params=[p], direction="adam", lr=lr, betas=(BETAS[0], beta2),
                                     eps=eps)])
    return torch.optim.Adam([p], lr=lr, betas=(BETAS[0], beta2), eps=eps, foreach=path == "foreach",
                            fused=True if path == "fused" else None)


def v_of(opt, p) -> torch.Tensor:
    s = opt.state[p]
    return (s["exp_avg_sq"] if "exp_avg_sq" in s else s["v"]).reshape(-1).double()


def kernels():
    """foreach's ``_foreach_mul_`` casts beta2 to the state's dtype; the for-loop path and EngineOptimizer keep fp32."""
    steps = 3000
    print("constant g = 1, 3000 steps: v / (1 - beta2^t) (fp32: 1) and the predicted stall level")
    for dtype in (torch.bfloat16, torch.float16):
        for beta2 in (0.999, 0.99):
            for path in ("for-loop", "foreach", "fused", "engine"):
                p = torch.zeros(64, dtype=dtype, requires_grad=True)
                opt = adam(p, path, beta2)
                for _ in range(steps):
                    p.grad = torch.ones_like(p)
                    opt.step()
                measured = float(v_of(opt, p)[0]) / (1 - beta2 ** steps)
                state = opt.state[p]
                m = float((state["exp_avg"] if "exp_avg" in state else state["m"]).reshape(-1)[0])
                m /= 1 - BETAS[0] ** steps
                execution = Execution.ONE_STEP if path == "fused" else Execution.TWO_STEP
                decay = Fraction(float(torch.tensor(beta2, dtype=dtype))) if path == "foreach" else f32(beta2)
                level, stop = constant_level(1, decay, f32(1 - beta2), FORMAT_OF[dtype], FP32, execution, steps)
                print(f"  {str(dtype)[6:]:9s} beta2 {beta2} {path:9s} measured {measured:.4f}  model ({execution}) "
                      f"{float(level) / (1 - beta2 ** steps):.4f} (stops at step {stop})  step ratio "
                      f"{1 / math.sqrt(measured):.3f}  m / (1 - beta1^t) {m:.4f}")


def stream(variances, dtype, beta2, seed, n=16384):
    """torch Adam (for-loop) fed Gaussian gradients of the given per-step variances; the fp64 EMA is the null."""
    gen = torch.Generator().manual_seed(seed)
    p = torch.zeros(n, dtype=dtype, requires_grad=True)
    opt = adam(p, "for-loop", beta2, lr=0.0)
    null = torch.zeros(n, dtype=torch.float64)
    previous, decreased, out = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.bool), []
    for variance in variances:
        grad = (torch.randn(n, generator=gen) * math.sqrt(variance)).to(dtype)
        p.grad = grad
        opt.step()
        null.mul_(beta2).add_(grad.double() ** 2, alpha=1 - beta2)
        v = v_of(opt, p)
        decreased |= v < previous
        previous = v
        out.append((float(v.mean() / null.mean()), float((1 / v.sqrt()).mean() / (1 / null.sqrt()).mean())))
    return out, float(decreased.double().mean())


def noise():
    steps, marks = 30000, (300, 1000, 3000, 10000, 30000)
    for dtype, beta2 in ((torch.bfloat16, 0.999), (torch.bfloat16, 0.99), (torch.float16, 0.999)):
        store = FORMAT_OF[dtype]
        frozen = freezes(f32(beta2), store.unit_roundoff)
        path = ratchet_path([1.0] * steps, beta2, 1 - beta2, store) if frozen else None
        runs = [stream([1.0] * steps, dtype, beta2, seed) for seed in SEEDS]
        print(f"{str(dtype)[6:]} beta2 {beta2}: frozen {frozen}; entries whose v ever decreased "
              f"{[f'{d:.3f}' for _, d in runs]}")
        for t in marks:
            ratios = [r[t - 1][0] for r, _ in runs]
            steps_ratio = [r[t - 1][1] for r, _ in runs]
            predicted = f"{path[t - 1] / (1 - beta2 ** t):.3f}" if path else "-"
            print(f"  t {t:6d}  E[v]/E[v_null] {np.mean(ratios):.3f} +- {np.std(ratios):.3f} (mean-field "
                  f"{predicted})  E[v^-1/2] ratio {np.mean(steps_ratio):.3f}")


def shift():
    before, after = 3000, 6000
    store = FORMAT_OF[torch.bfloat16]
    for name, variances in (("drop 100x", [1.0] * before + [0.01] * after),
                            ("spike 30x once", [1.0] * before + [900.0] + [1.0] * (after - 1))):
        path = ratchet_path(variances, 0.999, 0.001, store)
        v32, trace32 = 0.0, []
        for variance in variances:
            v32 = 0.999 * v32 + 0.001 * variance
            trace32.append(v32)
        runs = [stream(variances, torch.bfloat16, 0.999, seed)[0] for seed in SEEDS]
        print(f"{name}: E[v]/E[v_null] measured (mean over seeds) vs mean-field; E[v^-1/2] ratio (step ratio)")
        for t in (before, before + 300, before + 1000, before + 3000, before + after):
            measured = np.mean([r[t - 1][0] for r in runs])
            print(f"  t {t:5d}  {measured:.3f} vs {path[t - 1] / trace32[t - 1]:.3f}  step ratio "
                  f"{np.mean([r[t - 1][1] for r in runs]):.3f}")


def mlp(width: int) -> nn.Module:
    return MLP(width, D_IN, 1)


def engine_mlp():
    traced = trace(mlp, lambda m: (torch.randn(4, D_IN),), (64, 128), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def teacher(seed: int, noise: float = 0.1):
    """x ~ N(0, I), y = tanh(x W1) W2 + noise: draw(gen, batch) -> (x, y)."""
    gen = torch.Generator().manual_seed(1000 + seed)
    w1, w2 = torch.randn(D_IN, 64, generator=gen) / 4, torch.randn(64, 1, generator=gen) / 2

    def draw(g, batch):
        x = torch.randn(batch, D_IN, generator=g)
        return x, torch.tanh(x @ w1) @ w2 + noise * torch.randn(batch, 1, generator=g)
    return draw


UPDATE_ARMS = ("fp32 master", "bf16 weights", "bf16 params")
DECILES = np.linspace(0.05, 0.95, 10)


def update_run(seed: int, width: int, arm: str, steps: int, short: int, lr: float, traced, rules) -> dict:
    """Full-batch training, forward and backward in bf16 from one bf16 init. "fp32 master" (null): fp32 weights and
    Adam states, a bf16 copy for the forward. "bf16 weights": the same with the weights rounded to bf16 after each step
    (the stored add alone). "bf16 params": torch Adam on the bf16 parameters (weights and states bf16, shipped).
    Over the first ``short`` steps of fc2 (lr, init RMS): its displacement and, for the master arms, the deciles of the
    intended step |dW| / lr (mean over steps) and the realised step projected on the intended one,
    sum(realised sign(dW)) / sum |dW|; the held-out loss after ``steps``."""
    torch.manual_seed(seed)
    master = mlp(width)
    traced.init_(master, rules, {"width": width})
    model = copy.deepcopy(master).bfloat16()
    with torch.no_grad():
        for pm, pb in zip(master.parameters(), model.parameters()):
            pm.copy_(pb)
    stepped = model if arm == "bf16 params" else master
    groups = traced.param_groups(stepped, _rebased(rules, 1e-8), {"width": width}, lr)
    opt = torch.optim.Adam(groups, foreach=False)
    fc2 = stepped.fc2.weight
    out = {"lr": next(g["lr"] for g in opt.param_groups if g["params"][0] is fc2),
           "rms": float(fc2.detach().double().pow(2).mean().sqrt())}
    x, y = teacher(seed)(torch.Generator().manual_seed(seed), 256)
    w0 = fc2.detach().double().clone()
    deciles, realised, intended = np.zeros(len(DECILES)), 0.0, 0.0
    for t in range(1, steps + 1):
        opt.zero_grad()
        model.zero_grad()
        ((model(x.bfloat16()).float() - y) ** 2).mean().backward()
        if stepped is master:
            for pm, pb in zip(master.parameters(), model.parameters()):
                pm.grad = pb.grad.float()
        before = fc2.detach().double().clone()
        opt.step()
        if stepped is master:
            with torch.no_grad():
                step = fc2.detach().double() - before
                for pm, pb in zip(master.parameters(), model.parameters()):
                    if arm == "bf16 weights":
                        pm.copy_(pm.bfloat16())
                    pb.copy_(pm)
            if t <= short:
                deciles += np.quantile((step.abs() / out["lr"]).reshape(-1).numpy(), DECILES) / short
                realised += float(((fc2.detach().double() - before) * step.sign()).sum())
                intended += float(step.abs().sum())
        if t == short:
            out["moved"] = (fc2.detach().double() - w0).reshape(-1)
    out["deciles"], out["one step"] = deciles, realised / intended if intended else math.nan
    x_eval, y_eval = teacher(seed, noise=0.0)(torch.Generator().manual_seed(10_000 + seed), 2048)
    with torch.no_grad():
        out["loss"] = float(((model(x_eval.bfloat16()).float() - y_eval) ** 2).mean())
    return out


def update():
    """fc2 (lr n^-1, init n^-1/2: update ratio n^-1/2) under full-batch Adam. The rounding law: in the bf16-weights
    arm, each step's realised over intended step (projected) vs `update_bias` averaged over that arm's own step
    deciles (weighted by size). The feedback: each arm's ``short``-step displacement projected on the null's,
    sum(dW sign(dW_null)) / sum |dW_null|, and the held-out loss after ``steps``."""
    traced, d, rules = engine_mlp()
    store, lr, short, steps = FORMAT_OF[torch.bfloat16], 1e-3, 20, 200
    torch.manual_seed(0)
    probe = mlp(64)
    traced.init_(probe, rules, {"width": 64})
    x, y = teacher(0)(torch.Generator().manual_seed(0), 256)
    ((probe(x) - y) ** 2).mean().backward()
    w, g = probe.fc2.weight.detach(), probe.fc2.weight.grad
    base = Base(update=lr / float(w.pow(2).mean().sqrt()), micro_batches=1, one_minus_beta2=1 - BETAS[1],
                gradient_rms=float(g.pow(2).mean().sqrt()), eps=1e-8)
    e = exponents(d, ADAM)["fc2.weight"]
    out = onsets(e, base, {"width": 64.0}, store, level=0.5)
    print(f"fc2 update ratio {e.update}, {base.update / float(store.unit_roundoff):.2f} u at width 64 (|step| = 1): onsets along "
          f"width stall {out['stall']['width']:.0f}, quantise {out['quantise']['width']:.0f}")
    for width in (64, 256, 1024, 2048):
        rows = []
        for seed in SEEDS:
            runs = {arm: update_run(seed, width, arm, steps, short, lr, traced, rules) for arm in UPDATE_ARMS}
            null, rounded = runs["fp32 master"], runs["bf16 weights"]
            q = rounded["deciles"]
            predicted = sum(qi * update_bias(rounded["lr"] * qi, rounded["rms"], store) for qi in q) / q.sum()
            feedback = [float(runs[arm]["moved"] @ null["moved"].sign() / null["moved"].abs().sum())
                        for arm in UPDATE_ARMS[1:]]
            rows.append([rounded["lr"] / rounded["rms"] / float(store.unit_roundoff), float(np.median(q)), predicted,
                         rounded["one step"], *feedback, *[runs[arm]["loss"] for arm in UPDATE_ARMS]])
        r, sd = np.array(rows).mean(0), np.array(rows).std(0)
        print(f"width {width:5d} lr/rms {r[0]:.2f} u  median |step| {r[1]:.2f}  one step: update_bias {r[2]:.3f} "
              f"measured {r[3]:.3f} +- {sd[3]:.3f}  {short}-step displacement / null: bf16 weights {r[4]:.3f} +- "
              f"{sd[4]:.3f}  bf16 params {r[5]:.3f} +- {sd[5]:.3f}  loss "
              + "  ".join(f"{arm} {r[6 + i]:.3e} +- {sd[6 + i]:.1e}" for i, arm in enumerate(UPDATE_ARMS)), flush=True)


def flush():
    """Non-finite iff the group's eps vanishes and some entry flushes (m / 0, or 0 / 0 where g is zero); otherwise a
    flushed entry steps |m_hat| / eps ~ |g| / eps per unit lr. The engine's eps scales like the gradient (width^-1 for
    the hidden layers), so a fixed base eps vanishes, or drops below the flush gradient, past a width."""
    traced, d, rules = engine_mlp()
    store = FORMAT_OF[torch.float16]
    edge = flush_gradient(f32(1 - BETAS[1]), store.min_subnormal)
    print(f"fp16 beta2 {BETAS[1]}: flush gradient {edge:.3e}; eps vanishes below {float(store.min_subnormal) / 2:.3e}; "
          f"exponents (flush, eps) {[(n, str(e.flush), str(e.eps)) for n, e in exponents(d, ADAM).items()]}")
    for width in (64, 256, 1024):
        for base_eps in (1e-8, 1e-7, edge):
            stats = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = mlp(width)
                traced.init_(model, rules, {"width": width})
                model = model.half()
                groups = traced.param_groups(model, _rebased(rules, base_eps), {"width": width}, 1e-3)
                opt = torch.optim.Adam(groups, foreach=False)
                x, y = teacher(seed)(torch.Generator().manual_seed(seed), 64)
                ((model(x.half()) - y.half()) ** 2).mean().backward()
                before = {n: p.detach().double().clone() for n, p in model.named_parameters()}
                grads = {n: p.grad.double().abs() for n, p in model.named_parameters()}
                opt.step()
                for group in opt.param_groups:
                    (p,) = group["params"]
                    n = next(k for k, q in model.named_parameters() if q is p)
                    g, eps = grads[n], float(torch.tensor(group["eps"], dtype=torch.float16))
                    flushed = g <= edge
                    move = (p.detach().double() - before[n]).abs() / group["lr"]
                    finite = torch.isfinite(move)
                    bound = float((g[flushed] / eps).max()) if eps and bool(flushed.any()) else 0.0
                    stats.append((n, float((opt.state[p]["exp_avg_sq"] == 0).double().mean()),
                                  float(flushed.double().mean()),
                                  flushed_fraction(float(g.pow(2).mean().sqrt()), f32(1 - BETAS[1]), store.min_subnormal),
                                  group["eps"], vanishes(group["eps"], store.min_subnormal) and bool(flushed.any()),
                                  not bool(finite.all()), float(move[finite].max()) if bool(finite.any()) else math.nan,
                                  max(1.0, bound)))
            print(f"width {width} base eps {base_eps:.3g}")
            for name in ("fc1.weight", "fc2.weight", "head.weight"):
                rows = [s for s in stats if s[0] == name]
                print(f"  {name:10s} eps {rows[0][4]:.2e}  v==0 {np.mean([r[1] for r in rows]):.4f} "
                      f"(|g|<=edge {np.mean([r[2] for r in rows]):.4f}, Gaussian {np.mean([r[3] for r in rows]):.4f})  "
                      f"non-finite predicted {[r[5] for r in rows]} measured {[r[6] for r in rows]}  "
                      f"max finite step/lr {np.nanmax([r[7] for r in rows]):.3g} (bound {max(r[8] for r in rows):.3g})")


def accumulate():
    """Micro-batch gradients (loss / K) summed by autograd into bf16 .grad (the shipped accumulation) vs their fp64 sum.
    Identical micro-batches repeat one increment per entry: `constant_level` with decay = gain = 1 predicts each entry
    exactly (it stops once the increment is below half the spacing of the sum: after [1/u, 2/u) increments).
    Independent ones: `accumulation_path` per entry from its increments' mean and sd; the bias and the last quarter's
    realised share are signal-weighted, sum sign(mu) (S - S_exact) / sum |K mu|."""
    traced, _, rules = engine_mlp()
    store = FORMAT_OF[torch.bfloat16]
    for k in (16, 256, 1024):
        for repeat in (True, False):
            rows = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = mlp(256)
                traced.init_(model, rules, {"width": 256})
                model = model.bfloat16()
                gen, draw = torch.Generator().manual_seed(seed), teacher(seed)
                batches = [draw(gen, 8)] * k if repeat else [draw(gen, 8) for _ in range(k)]
                increments = []
                for x, y in batches:
                    model.zero_grad()
                    (((model(x.bfloat16()) - y.bfloat16()) ** 2).mean() / k).backward()
                    increments.append(model.fc2.weight.grad.double().reshape(-1))
                increments = torch.stack(increments)
                total = increments.sum(0)
                model.zero_grad()
                for i, (x, y) in enumerate(batches, 1):
                    (((model(x.bfloat16()) - y.bfloat16()) ** 2).mean() / k).backward()
                    if i == 3 * k // 4:
                        early = model.fc2.weight.grad.double().reshape(-1).clone()
                stored = model.fc2.weight.grad.double().reshape(-1)
                err = stored - total
                row = [float(err.norm() / total.norm()), float(err @ total / total.norm() ** 2)]
                picks = torch.nonzero(increments[0] != 0).flatten()[:200]
                if repeat:
                    model_sum = [float(constant_level(abs(Fraction(float(increments[0, i]))), 1, 1, store, FP32,
                                                      Execution.TWO_STEP, k)[0]) for i in picks]
                    row.append(float(np.mean(np.array(model_sum) == stored[picks].abs().numpy())))
                else:
                    mean, sd = increments[:, picks].mean(0), increments[:, picks].std(0)
                    paths = np.array([accumulation_path(float(m), float(v), k, store) for m, v in zip(mean, sd)])
                    sign, signal = mean.sign().numpy(), float((mean.abs() * k).sum())
                    late = (stored - early - increments[3 * k // 4:].sum(0))[picks].numpy()
                    row += [float(sign @ (stored - total)[picks].numpy()) / signal,
                            float(sign @ (paths[:, -1] - k * mean.numpy())) / signal,
                            1 + 4 * float(sign @ late) / signal,
                            1 + 4 * float(sign @ (paths[:, -1] - paths[:, 3 * k // 4 - 1] - k / 4 * mean.numpy()))
                            / signal,
                            float(np.median((mean.abs() / sd).numpy()))]
                rows.append(row)
            rows = np.array(rows)
            mean_row = rows.mean(0)
            line = (f"  K {k:5d} {'identical' if repeat else 'independent':11s} |S - S_exact| / |S_exact| "
                    f"{mean_row[0]:.4f}  shrink <S - S_exact, S_exact> / |S_exact|^2 {mean_row[1]:+.4f}")
            if repeat:
                line += f"  entries matching constant_level {mean_row[2]:.3f}"
            else:
                line += (f"  signal bias {mean_row[2]:+.4f} +- {rows[:, 2].std():.4f} (mean field {mean_row[3]:+.4f})"
                         f"  last quarter's share {mean_row[4]:.3f} +- {rows[:, 4].std():.3f} (mean field "
                         f"{mean_row[5]:.3f})  median micro-batch |mu| / sd {mean_row[6]:.2f}")
            print(line)


ARMS = {    # parameter dtype, optimizer, base eps, bf16 states on fp32 parameters
    "fp32": (torch.float32, "torch", 1e-8, False),
    "bf16": (torch.bfloat16, "torch", 1e-8, False),
    "fp16": (torch.float16, "torch", 1e-8, False),
    "fp16 eps at flush gradient": (torch.float16, "torch", flush_gradient(f32(1 - BETAS[1]), FORMAT_OF[torch.float16].min_subnormal),
                                   False),
    "engine fp32": (torch.float32, "engine", 1e-8, False),
    "engine bf16 states": (torch.float32, "engine", 1e-8, True),
}


def train_run(seed: int, arm: str, width: int, steps: int, traced, rules):
    dtype, path, base_eps, bf16_states = ARMS[arm]
    torch.manual_seed(seed)
    model = mlp(width)
    traced.init_(model, rules, {"width": width})
    model = model.to(dtype)
    groups = traced.param_groups(model, _rebased(rules, base_eps), {"width": width}, 3e-3,
                                 optimizer=ADAM.with_base(betas=BETAS, eps=base_eps) if path == "engine" else None)
    if path == "engine":
        opt = EngineOptimizer(groups)
        for p in model.parameters() if bf16_states else ():     # no dtype option: states are allocated like the grad
            shape = (p.shape[0], p.numel() // p.shape[0]) if p.dim() > 1 else (1, p.numel())
            opt.state[p] = {"t": 0, "m": torch.zeros(shape, dtype=torch.bfloat16),
                            "v": torch.zeros(shape, dtype=torch.bfloat16)}
    else:
        opt = torch.optim.Adam(groups, foreach=False)
    hid = model.fc2.weight
    null = torch.zeros(hid.numel(), dtype=torch.float64)
    draw, gen, out = teacher(seed, noise=0.01), torch.Generator().manual_seed(seed), []
    x_eval, y_eval = teacher(seed, noise=0.0)(torch.Generator().manual_seed(10_000 + seed), 2048)
    for t in range(1, steps + 1):
        x, y = draw(gen, 64)
        opt.zero_grad()
        ((model(x.to(dtype)).float() - y) ** 2).mean().backward()
        null.mul_(BETAS[1]).add_(hid.grad.double().reshape(-1) ** 2, alpha=1 - BETAS[1])
        opt.step()
        if t % (steps // 6) == 0:
            with torch.no_grad():
                loss = float(((model(x_eval.to(dtype)).float() - y_eval) ** 2).mean())
            v = v_of(opt, hid)
            live = (null > 0) & (v > 0)
            out.append((t, loss, float(v.mean() / null.mean()), float((null[live] / v[live]).sqrt().median())))
    return out


def train():
    """Held-out MSE; the hidden matrix's E[v] / E[v_null] and median per-entry step ratio sqrt(v_null / v)."""
    traced, _, rules = engine_mlp()
    steps, width = 6000, 256
    for arm in ARMS:
        runs = [train_run(seed, arm, width, steps, traced, rules) for seed in SEEDS]
        print(arm)
        for i, (t, *_) in enumerate(runs[0]):
            cols = np.array([r[i][1:] for r in runs])
            print(f"  t {t:5d} eval loss {cols[:, 0].mean():.2e} +- {cols[:, 0].std():.1e}  hid E[v]/E[v_null] "
                  f"{cols[:, 1].mean():.3f}  median step ratio {cols[:, 2].mean():.3f}")


SECTIONS = {"kernels": kernels, "noise": noise, "shift": shift, "update": update, "flush": flush,
            "accumulate": accumulate, "train": train}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="all", choices=[*SECTIONS, "all"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name, section in SECTIONS.items():
        if args.section in (name, "all"):
            print(f"== {name}")
            section()
