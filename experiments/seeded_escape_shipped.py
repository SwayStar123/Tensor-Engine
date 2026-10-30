"""Seeded escape on the shipped path: `GraphModel` + `EngineOptimizer` (SGD) with the engine's rules at each width.

The graph (`bottleneck`): x -> W_0 (frozen) -> expand into copies -> per-copy gain W_1 -> sum over the width ->
W_2 (zero init) over the copies, where `seeded.symmetric_pairs` finds (W_1, W_2, copies). Each copy is one rank-1
path, so identical copies fit only the top singular pair of the teacher A = s1 u1 v1^T + s2 u2 v2^T: the run starts
at that symmetric rank-1 optimum (balanced, |W|^2 / lr equal across the two factors), a saddle whose only unstable
mode is the copies' zero-sum difference (a, b) along (u2, M0 v2). Under plain GD it grows by 1 + x per step,
x = kappa sqrt(lr_1 lr_2) s2 |M0 v2| (kappa the executed multipliers, M0 the frozen map), read off the shipped lrs and
the task, not fitted; the executed SGD is heavy ball (`seeded.momentum_log_growth`). The engine's exponents: x ~ n^0
(`seeded.coupling`, from the cross block), seed ~ max(B, n)^(1/2) u (`seeded.reduction_seed`: the width sum between
the factors). Escape: u2^T E[f xi^T] v2 >= THRESHOLD s2.

Seeds: weights stored on a p-bit grid by stochastic rounding after each step (fp32 compute; p = 8 is bf16's grid);
every reduction of the step (the width sum, the batch sums of both weight gradients, the copies / outputs sums) in a
per-entry random fp32 order (emulated atomics, `exact_arithmetic.shuffled_matmul`). Null: fixed-order fp32 and
native bf16 (torch's CPU kernels keep these copies bitwise identical) never split them. Calibration: a mode coordinate
injected in fixed-order float64 escapes at `mode_steps`.

    python -m experiments.seeded_escape_shipped [--seeds 3] [--widths 64 128 256 512]
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import math
from dataclasses import dataclass

import torch

from experiments.exact_arithmetic import shuffled_matmul
from tensor_engine import SGD, Graph, derive_for, torch_ops
from tensor_engine.parameterize import parameterize
from tensor_engine.primitives.feature_reduce import FeatureReduce
from tensor_engine.seeded import (coupling, escape_steps, momentum_log_growth, reduction_seed,
                                  stochastic_rounding_seed)
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

IN, OUT, COPIES, BATCH, BASE = 4, 2, 2, 32, 64
S1, S2, THRESHOLD, BASE_LR = 1.0, 0.5, 0.25, 0.2
LOG_ABS_NORMAL = -0.5 * (0.5772156649 + math.log(2))     # E ln|Z|, Z ~ N(0, 1)


def bottleneck(operation: str = "sum") -> Graph:
    """``operation``: the width reduction's ("mean": the same graph with a 1 / n multiplier)."""
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    x = g.linear(g.input("x", d_in, encoding="dense"), d, "W_0")
    g.freeze("W_0")
    h = g.gain(g.expand(x, (copies, d), "h"), "W_1", (copies, d))
    g.loss(g.linear(g.feature_reduce(h, d, copies, "z", operation, (-1,), False), d_out, "W_2", zero_init=True))
    return g


@functools.cache
def derived():
    graph = bottleneck()
    return graph, derive_for(graph, SGD)


@dataclass
class Saddle:
    model: GraphModel
    optimizer: EngineOptimizer
    xi: torch.Tensor            # (BATCH, 1, IN), E xi xi^T = I exactly
    y: torch.Tensor             # teacher outputs A xi
    u2: torch.Tensor
    v2: torch.Tensor
    coupling: float             # x: plain GD would grow the zero-sum mode by 1 + x per step
    momentum: float             # the executed SGD's heavy-ball beta (`param_groups` betas)
    mode_seed: float            # RMS of the mode coordinate mu after stochastic rounding at relative seed 1
    mode: tuple[torch.Tensor, torch.Tensor]     # the copies' differences of W_1 and W_2 at mu = 1


def _orthonormal(rows: int, cols: int, g: torch.Generator) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(rows, cols, generator=g, dtype=torch.float64))[0]


def saddle(width: int, seed: int, dtype=torch.float32) -> Saddle:
    """The symmetric rank-1 optimum at ``width`` under the engine's rules (init of W_0 and the teacher from ``seed``)."""
    graph, d = derived()
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": IN, "d": BASE, "copies": COPIES, "out": OUT},
                                                             {"width": width / BASE}, {})).double()
    g = torch.Generator().manual_seed(seed)
    u, v = _orthonormal(OUT, OUT, g), _orthonormal(IN, IN, g)
    xi = math.sqrt(BATCH) * _orthonormal(BATCH, IN, g)
    y = xi @ (S1 * torch.outer(u[:, 0], v[:, 0]) + S2 * torch.outer(u[:, 1], v[:, 1])).T
    xi, y = xi[:, None], y[:, None]
    w1, w2 = model.params["W_1__0"], model.params["W_2__0"]
    _, recorded = model(None, record=True, inputs={"x": xi})
    m0 = recorded["W_0"][0][:, 0].T @ xi[:, 0] / BATCH                   # x = M0 xi, (width, IN)
    p = m0 @ torch.linalg.solve(m0.T @ m0, v[:, 0])                      # p . x = v1 . xi
    with torch.no_grad():
        w1.copy_(p.expand(COPIES, -1))
        w2.copy_(u[:, :1].expand(-1, COPIES))
        (f,), _ = model(None, inputs={"x": xi})
    kappa = (u[:, 0] @ f[:, 0].T @ xi[:, 0] @ v[:, 0] / BATCH).item() / COPIES   # f = kappa sum_c W2_c (W1_c . x)
    lrs = {group["name"].rsplit("__", 1)[0]: group["lr"] for group in param_groups(model, BASE_LR, optimizer=SGD)}
    beta = (S1 ** 2 * lrs["W_1"] / (COPIES * kappa * p.norm()) ** 2 / lrs["W_2"]).item() ** 0.25
    with torch.no_grad():
        w1.mul_(beta)
        w2.mul_(S1 / (COPIES * kappa * beta))
    e = m0 @ v[:, 1]
    x = kappa * math.sqrt(lrs["W_1"] * lrs["W_2"]) * S2 * e.norm().item()
    # mode coordinate mu = (u2 . a / sqrt(lr_2) + e^ . b / sqrt(lr_1)) / 2; on the mode u2^T E[f xi^T] v2 = x mu^2 / (2 s2)
    seed_var = (((u[:, 1] * w2[:, 0]) ** 2).sum() / lrs["W_2"]
                + ((e / e.norm() * w1[0]) ** 2).sum() / lrs["W_1"]).item()
    model = model.to(dtype)
    optimizer = EngineOptimizer(param_groups(model, BASE_LR, optimizer=SGD))
    beta1 = optimizer.param_groups[0]["betas"][0]
    mode = (math.sqrt(lrs["W_1"]) * e / e.norm(), math.sqrt(lrs["W_2"]) * u[:, 1])
    return Saddle(model, optimizer, xi.to(dtype), y.to(dtype), u[:, 1], v[:, 1], x, beta1, 0.5 * math.sqrt(seed_var),
                  tuple(m.to(dtype) for m in mode))


def stochastic_round(x: torch.Tensor, bits: int, g: torch.Generator) -> torch.Tensor:
    """fp32 to a ``bits``-bit significand grid (u = 2^-bits) by stochastic rounding: random low bits added, then
    truncated (``bits`` = 8: `exact_arithmetic.sr_bf16`)."""
    drop = 24 - bits
    raw = x.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << drop, raw.shape, generator=g, dtype=torch.int32)
    return ((raw + noise) & -(1 << drop)).view(torch.float32)


def _sums(terms: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Sum over the last axis, each entry in its own random fp32 order."""
    flat = terms.reshape(-1, terms.shape[-1])
    return shuffled_matmul(flat, torch.ones(flat.shape[1], 1, dtype=flat.dtype), g).reshape(terms.shape[:-1])


def _shuffled_ops(g: torch.Generator):
    """Autograd functions for the graph's three executed kernels with every reduction in a shuffled order."""

    class Gain(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return x * w

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            terms = (dy * x).reshape(-1, *w.shape)                   # (batch * positions, *w)
            return None, _sums(terms.movedim(0, -1), g)

    class Reduce(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h):
            ctx.shape = h.shape
            return _sums(h, g)

        @staticmethod
        def backward(ctx, dz):
            return dz[..., None].expand(ctx.shape)

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, w):
            ctx.save_for_backward(z, w)
            return _sums(z[..., None, :] * w, g)                      # (..., out): over the inputs

        @staticmethod
        def backward(ctx, dy):
            z, w = ctx.saved_tensors
            dz = _sums(dy[..., None, :] * w.T, g)                     # (..., in): over the outputs
            terms = (dy[..., :, None] * z[..., None, :]).reshape(-1, *w.shape)
            return dz, _sums(terms.movedim(0, -1), g)

    return Gain, Reduce, Linear


@contextlib.contextmanager
def shuffled_reductions(g: torch.Generator):
    """Run the graph's gain, width sum and linear map with per-entry shuffled reduction orders (CPU atomics)."""
    gain, reduce, linear = _shuffled_ops(g)

    def run_linear(x, w, n_out, n_in, factor=1.0, transpose=False):
        if (n_out, n_in, transpose) != (1, 1, False):
            raise ValueError("the shuffled linear covers a plain (out, in) matrix")
        return linear.apply(x, w) * factor

    def run_reduce(self, op, xs, w, ctx):
        if (op.attrs["operation"], op.attrs["keepdim"], tuple(op.attrs["reduce_axes"])) != ("sum", False, (-1,)):
            raise ValueError("the shuffled reduction covers a sum over the last axis")
        return reduce.apply(xs[0])

    saved = torch_ops.gain, torch_ops.linear, FeatureReduce.run
    torch_ops.gain, torch_ops.linear, FeatureReduce.run = gain.apply, run_linear, run_reduce
    try:
        yield
    finally:
        torch_ops.gain, torch_ops.linear, FeatureReduce.run = saved


def escape_metric(s: Saddle, f: torch.Tensor) -> float:
    """u2^T E[f xi^T] v2 / s2: the second singular pair the copies have learned."""
    return (s.u2 @ f[:, 0].double().T @ s.xi[:, 0].double() @ s.v2).item() / BATCH / S2


def run(s: Saddle, horizon: int, stochastic: int | None = None, g: torch.Generator | None = None):
    """(escape step or None, whether the copies stayed bitwise identical) for SGD from the saddle; ``stochastic``:
    weights stochastically rounded to that many bits after each step."""
    w1, w2 = s.model.params["W_1__0"], s.model.params["W_2__0"]
    identical = True
    for step in range(horizon + 1):
        identical = identical and bool(torch.equal(w1[0], w1[1]) and torch.equal(w2[:, 0], w2[:, 1]))
        (f,), _ = s.model(None, inputs={"x": s.xi})
        if escape_metric(s, f) >= THRESHOLD:
            return step, identical
        (0.5 * ((f - s.y) ** 2).sum(-1).mean()).backward()
        s.optimizer.step()
        s.optimizer.zero_grad()
        if stochastic:
            with torch.no_grad():
                for w in (w1, w2):
                    w.copy_(stochastic_round(w, stochastic, g))
    return None, identical


def stochastic_escape(width: int, seed: int, bits: int, horizon: int):
    s = saddle(width, seed)
    return s, run(s, horizon, bits, torch.Generator().manual_seed(1000 + seed))


def injected_escape(width: int, seed: int, mu: float, horizon: int):
    """Fixed-order float64 SGD from the saddle with the mode set to coordinate ``mu`` (copies split by +-mu/2)."""
    s = saddle(width, seed, torch.float64)
    with torch.no_grad():
        for w, half in zip((s.model.params["W_1__0"], s.model.params["W_2__0"].T), s.mode):
            w[0] += mu / 2 * half
            w[1] -= mu / 2 * half
    return s, run(s, horizon)


def shuffled_escape(width: int, seed: int, horizon: int):
    s = saddle(width, seed)
    with shuffled_reductions(torch.Generator().manual_seed(1000 + seed)):
        return s, run(s, horizon)


def log_growth(s: Saddle, coupling: float | None = None) -> float:
    """lambda of the executed heavy ball (`seeded.momentum_log_growth`) at the saddle's or the given coupling x."""
    return momentum_log_growth(math.log1p(s.coupling if coupling is None else coupling), s.momentum)


def mode_steps(s: Saddle, mu: float, coupling: float | None = None) -> float:
    """Steps for the mode from coordinate ``mu`` with an empty momentum buffer to the escape threshold: its
    growing-root amplitude A = mu (1 + x - r2) / (r1 - r2), then `escape_steps` to x mu^2 / (2 s2) = THRESHOLD.
    ``coupling``: x in place of the saddle's (e.g. the engine exponent's)."""
    x = s.coupling if coupling is None else coupling
    r1 = math.exp(log_growth(s, x))
    r2 = s.momentum / r1
    return escape_steps(math.log(r1), mu * (1 + x - r2) / (r1 - r2), math.sqrt(2 * THRESHOLD / x) * S2)


def predicted_steps(s: Saddle, u: float, coupling: float | None = None) -> float:
    """Mean escape step of one stochastic-rounding seed entering at step 1 with an empty momentum buffer (the saddle
    state is off the grid; later steps add only the rounding of sub-spacing updates): `mode_steps` at
    E ln|mu_0| = ln RMS + E ln|Z|, plus half a step for the first step at or after the crossing."""
    return 1.5 + mode_steps(s, stochastic_rounding_seed(u) * s.mode_seed * math.exp(LOG_ABS_NORMAL), coupling)


def mean(xs) -> float:
    return sum(xs) / len(xs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--widths", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--bits", type=int, nargs="+", default=[8, 11, 14])
    parser.add_argument("--horizon", type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, d = derived()
    exponent = coupling(d, SGD, "W_1", "W_2")
    seeds = range(args.seeds)
    base = {seed: saddle(BASE, seed).coupling for seed in seeds}
    print(f"engine coupling exponent {exponent}; x at base width {BASE}: {[round(x, 4) for x in base.values()]}")

    print("\ninjected mode coordinate mu, fixed-order float64: escape step vs mode_steps")
    for width in args.widths[:: len(args.widths) - 1]:
        for mu in (1e-3, 1e-6, 1e-9):
            runs = [injected_escape(width, seed, mu, args.horizon) for seed in seeds]
            print(f"  n={width} mu={mu:g}: measured {[t for _, (t, _) in runs]}, mode_steps "
                  f"{[round(mode_steps(s, mu), 2) for s, _ in runs]}")

    print("\nnull: fixed order (copies must stay identical, no escape)")
    for width in args.widths[:: len(args.widths) - 1]:
        for dtype in (torch.float32, torch.bfloat16):
            out = [run(saddle(width, seed, dtype), args.horizon) for seed in seeds]
            print(f"  n={width} {dtype!s:14s}: {out}")

    print("\nstochastic rounding of the stored weights: escape step, measured vs predicted from x read off the shipped "
          "lrs, and from x(n0) n^coupling (the engine exponent, anchored per seed at the base width)")
    for bits in args.bits:
        means, inverse = [], []
        for width in args.widths:
            runs = [stochastic_escape(width, seed, bits, args.horizon) for seed in seeds]
            steps = [t for _, (t, _) in runs]
            engine = [base[seed] * exponent.value({"width": width / BASE}) for seed in seeds]
            means.append(mean(steps))
            inverse.append(mean([1 / log_growth(s) for s, _ in runs]))
            print(f"  p={bits} n={width}: measured {steps} (mean {mean(steps):.1f}), predicted "
                  f"{mean([predicted_steps(s, 2.0 ** -bits) for s, _ in runs]):.1f} at x "
                  f"{[round(s.coupling, 3) for s, _ in runs]}, engine exponent "
                  f"{mean([predicted_steps(s, 2.0 ** -bits, x) for (s, _), x in zip(runs, engine)]):.1f} at x "
                  f"{[round(x, 3) for x in engine]}")
        print(f"  p={bits}: mean over widths {mean(means):.2f}, 1/lambda {mean(inverse):.3f}")

    engine_seed = reduction_seed(d.graph, "W_1", "W_2")
    print(f"\nshuffled fp32 reductions: escape step per width vs the engine seed u {engine_seed} (`reduction_seed`), "
          "anchored at the first width (the seed's O(1) projection on the mode is not derived): "
          "-ln(seed(n) / seed(n0)) / lambda")
    anchor = None
    for width in args.widths:
        runs = [shuffled_escape(width, seed, args.horizon) for seed in seeds]
        steps = [t for _, (t, _) in runs]
        anchor = mean(steps) if anchor is None else anchor
        lam = mean([log_growth(s) for s, _ in runs])
        grown = engine_seed.value({"width": width / args.widths[0], "batch": 1.0})
        print(f"  n={width}: measured {steps} (mean {mean(steps):.1f}), copies identical {[i for _, (_, i) in runs]}, "
              f"engine seed {anchor - math.log(grown) / lam:.1f}")

if __name__ == "__main__":
    main()
