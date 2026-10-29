"""Compounding rounding bias in low-precision Adam states (validation of `tensor_engine.compounding`).

Sections (each a few CPU minutes; three seeds where a statistic is sampled; the null is an fp64 EMA of the very same
gradients, so it isolates the state rounding at the operating point):
* kernels: a constant gradient into every torch / engine Adam path: v's stall level vs `constant_level`.
* noise: stationary Gaussian gradients: E[v] / E[v_null] and the step ratio over time vs `ratchet_path`; entries
  whose v ever decreased (frozen: none).
* shift: the gradient variance drops 100x (or spikes once 30x): frozen v keeps its level, the null forgets it.
* flush: one fp16 Adam step on the engine-parametrised MLP across widths: v entries left zero vs `flush_gradient`,
  non-finite parameters vs the window (m nonzero, v zero, eps vanishing), and eps at the flush gradient.
* train: the MLP trained with bf16 / fp16 / fp32 parameters (torch Adam) and with fp32 parameters but bf16 states
  (EngineOptimizer): v / v_null, the step ratio and the loss.

    python -m experiments.compounding_bias --section all
"""
from __future__ import annotations

import argparse
import math
from fractions import Fraction

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.compounding import (Execution, Grid, constant_level, exponents, flush_gradient, flushed_fraction,
                                       freezes, ratchet_path, vanishes)
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import EngineOptimizer

SEEDS = (0, 1, 2)
BETAS = (0.9, 0.999)


def grid(dtype) -> Grid:
    info = torch.finfo(dtype)
    return Grid(Fraction(info.eps) / 2, Fraction(info.smallest_normal) * Fraction(info.eps))


def f32(x: float) -> Fraction:
    return Fraction(float(np.float32(x)))


FP32 = grid(torch.float32)


def adam(p, path: str, beta2: float = BETAS[1], lr: float = 1e-3, eps: float = 1e-8):
    if path == "engine":
        return EngineOptimizer([dict(params=[p], direction="adam", lr=lr)], betas=(BETAS[0], beta2), eps=eps)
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
                level, stop = constant_level(1, decay, f32(1 - beta2), grid(dtype), FP32, execution, steps)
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
        store = grid(dtype)
        frozen = freezes(f32(beta2), store.u)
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
    store = grid(torch.bfloat16)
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


class MLP(nn.Module):
    def __init__(self, width: int, d_in: int = 16):
        super().__init__()
        self.inp, self.hid, self.out = nn.Linear(d_in, width), nn.Linear(width, width), nn.Linear(width, 1)

    def forward(self, x):
        return self.out(torch.relu(self.hid(torch.relu(self.inp(x)))))


def engine_mlp():
    traced = trace(MLP, lambda m: (torch.randn(4, 16),), (64, 128), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


def teacher(seed: int, noise: float = 0.1):
    """x ~ N(0, I), y = tanh(x W1) W2 + noise: draw(gen, batch) -> (x, y)."""
    gen = torch.Generator().manual_seed(1000 + seed)
    w1, w2 = torch.randn(16, 64, generator=gen) / 4, torch.randn(64, 1, generator=gen) / 2

    def draw(g, batch):
        x = torch.randn(batch, 16, generator=g)
        return x, torch.tanh(x @ w1) @ w2 + noise * torch.randn(batch, 1, generator=g)
    return draw


def flush():
    """Non-finite iff the group's eps vanishes and some entry flushes (m / 0, or 0 / 0 where g is zero); otherwise a
    flushed entry steps |m_hat| / eps ~ |g| / eps per unit lr. The engine's eps scales like the gradient (width^-1 for
    the hidden layers), so a fixed base eps vanishes, or drops below the flush gradient, past a width."""
    traced, d, rules = engine_mlp()
    store = grid(torch.float16)
    edge = flush_gradient(f32(1 - BETAS[1]), store.tiny)
    print(f"fp16 beta2 {BETAS[1]}: flush gradient {edge:.3e}; eps vanishes below {float(store.tiny) / 2:.3e}; "
          f"exponents (flush, eps) {[(n, str(e.flush), str(e.eps)) for n, e in exponents(d, ADAM).items()]}")
    for width in (64, 256, 1024):
        for base_eps in (1e-8, 1e-7, edge):
            stats = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = MLP(width)
                traced.init_(model, rules, {"width": width})
                model = model.half()
                groups = traced.param_groups(model, rules, {"width": width}, 1e-3, base_eps=base_eps,
                                             base_betas=BETAS)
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
                                  flushed_fraction(float(g.pow(2).mean().sqrt()), f32(1 - BETAS[1]), store.tiny),
                                  group["eps"], vanishes(group["eps"], store.tiny) and bool(flushed.any()),
                                  not bool(finite.all()), float(move[finite].max()) if bool(finite.any()) else math.nan,
                                  max(1.0, bound)))
            print(f"width {width} base eps {base_eps:.3g}")
            for name in ("inp.weight", "hid.weight", "out.weight"):
                rows = [s for s in stats if s[0] == name]
                print(f"  {name:10s} eps {rows[0][4]:.2e}  v==0 {np.mean([r[1] for r in rows]):.4f} "
                      f"(|g|<=edge {np.mean([r[2] for r in rows]):.4f}, Gaussian {np.mean([r[3] for r in rows]):.4f})  "
                      f"non-finite predicted {[r[5] for r in rows]} measured {[r[6] for r in rows]}  "
                      f"max finite step/lr {np.nanmax([r[7] for r in rows]):.3g} (bound {max(r[8] for r in rows):.3g})")


def accumulate():
    """Micro-batch gradients summed by autograd into bf16 .grad (the shipped accumulation) vs their fp64 sum. Identical
    micro-batches repeat one increment per entry: `constant_level` with decay = gain = 1 predicts each entry exactly
    (it stops once the increment is below half the spacing of the sum: after [1/u, 2/u) increments); independent ones
    are the null."""
    traced, _, rules = engine_mlp()
    store = grid(torch.bfloat16)
    for k in (16, 256, 1024):
        for repeat in (True, False):
            rows = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = MLP(256)
                traced.init_(model, rules, {"width": 256})
                model = model.bfloat16()
                gen, draw = torch.Generator().manual_seed(seed), teacher(seed)
                batches = [draw(gen, 8)] * k if repeat else [draw(gen, 8) for _ in range(k)]
                exact = torch.zeros(256 * 256, dtype=torch.float64)
                for x, y in batches:
                    model.zero_grad()
                    (((model(x.bfloat16()) - y.bfloat16()) ** 2).mean() / k).backward()
                    exact += model.hid.weight.grad.double().reshape(-1)
                    single = model.hid.weight.grad.double().reshape(-1)
                model.zero_grad()
                for x, y in batches:
                    (((model(x.bfloat16()) - y.bfloat16()) ** 2).mean() / k).backward()
                stored = model.hid.weight.grad.double().reshape(-1)
                err = stored - exact
                row = [float(err.norm() / exact.norm()), float(err @ exact / exact.norm() ** 2)]
                if repeat:
                    picks = torch.nonzero(single != 0).flatten()[:200]
                    model_sum = [float(constant_level(abs(Fraction(float(single[i]))), 1, 1, store, FP32,
                                                      Execution.TWO_STEP, k)[0]) for i in picks]
                    row.append(float(np.mean(np.array(model_sum) == stored[picks].abs().numpy())))
                rows.append(row)
            rows = np.array(rows)
            print(f"  K {k:5d} {'identical' if repeat else 'independent':11s} |S - S_exact| / |S_exact| "
                  f"{rows[:, 0].mean():.4f}  shrink <S - S_exact, S_exact> / |S_exact|^2 {rows[:, 1].mean():+.4f}"
                  + (f"  entries matching constant_level {rows[:, 2].mean():.3f}" if repeat else ""))


ARMS = {    # parameter dtype, optimizer, base eps, bf16 states on fp32 parameters
    "fp32": (torch.float32, "torch", 1e-8, False),
    "bf16": (torch.bfloat16, "torch", 1e-8, False),
    "fp16": (torch.float16, "torch", 1e-8, False),
    "fp16 eps at flush gradient": (torch.float16, "torch", flush_gradient(f32(1 - BETAS[1]), grid(torch.float16).tiny),
                                   False),
    "engine fp32": (torch.float32, "engine", 1e-8, False),
    "engine bf16 states": (torch.float32, "engine", 1e-8, True),
}


def train_run(seed: int, arm: str, width: int, steps: int, traced, rules):
    dtype, path, base_eps, bf16_states = ARMS[arm]
    torch.manual_seed(seed)
    model = MLP(width)
    traced.init_(model, rules, {"width": width})
    model = model.to(dtype)
    groups = traced.param_groups(model, rules, {"width": width}, 3e-3, base_eps=base_eps, base_betas=BETAS,
                                 optimizer=ADAM if path == "engine" else None)
    if path == "engine":
        opt = EngineOptimizer(groups, betas=BETAS)
        for p in model.parameters() if bf16_states else ():
            shape = (p.shape[0], p.numel() // p.shape[0]) if p.dim() > 1 else (1, p.numel())
            opt.state[p] = {"t": 0, "m": torch.zeros(shape, dtype=torch.bfloat16),
                            "v": torch.zeros(shape, dtype=torch.bfloat16)}
    else:
        opt = torch.optim.Adam(groups, foreach=False)
    hid = model.hid.weight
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


SECTIONS = {"kernels": kernels, "noise": noise, "shift": shift, "flush": flush, "accumulate": accumulate,
            "train": train}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="all", choices=[*SECTIONS, "all"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name, section in SECTIONS.items():
        if args.section in (name, "all"):
            print(f"== {name}")
            section()
