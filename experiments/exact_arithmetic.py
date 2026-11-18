"""What floating point does to the engine's exact-arithmetic results (`onset.exact_arithmetic`), measured on CPU.

    python -m experiments.exact_arithmetic

* kernels: does torch's CPU matmul keep identical copies bitwise identical? Identical rows of X in X @ W (copies along a
  batch-like axis, the engine's `copies.computed`), identical columns of W (identical neurons), and the weight gradient
  dY^T X with identical columns of dY, over a grid of shapes, fp32 and bf16;
* breaking: copies through one linear map under a per-copy random summation order (GPU atomics, emulated) in fp32 and
  with fp32 accumulation rounded to bf16, and under stochastic rounding to bf16: the fraction of entries that differ from
  the first copy and the largest difference in units of u sum_k |x_k w_k|;
* cancellation: gpt's key bias (softmax shift invariance, untrained) and mHC's first-block gates (stepped), their
  gradient and first Adam / Lion step relative to a live parameter's in fp32 / fp64 (three seeds).
"""
from __future__ import annotations

import functools
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

U = {torch.float32: 2.0 ** -24, torch.float64: 2.0 ** -53, torch.bfloat16: 2.0 ** -8}   # unit roundoff (round to nearest)


def stochastic_round(x: torch.Tensor, bits: int, generator: torch.Generator) -> torch.Tensor:
    """fp32 to a ``bits``-bit significand grid (u = 2^-bits; bf16 at 8) by stochastic rounding: uniform random bits
    added below the kept significand, then truncated."""
    drop = 24 - bits
    raw = x.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << drop, raw.shape, generator=generator, dtype=torch.int32)
    return ((raw + noise) & -(1 << drop)).view(torch.float32)


def shuffled_matmul(x: torch.Tensor, w: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """x @ w accumulated in fp32, every output row summed in its own random order (a nondeterministic reduction)."""
    m, k = x.shape
    order = torch.argsort(torch.rand(m, k, generator=generator), dim=1)
    rows = torch.arange(m)
    acc = torch.zeros(m, w.shape[1])
    for j in range(k):
        idx = order[:, j]
        acc = acc + x[rows, idx, None].float() * w[idx].float()
    return acc.to(x.dtype)


SIZES = list(itertools.product([2, 3, 17, 64, 129, 1000], [1, 7, 64, 255, 1025, 4097], [2, 3, 17, 64, 129, 1000]))


def kernel_case(dtype, m, k, n, mode) -> tuple[bool, float, int]:
    """(copies differ, max |dy| / (u sum|terms|), reduction length): identical rows / columns of an (m, k) @ (k, n)
    product (``mode`` "rows" / "cols"), or identical neurons in the weight gradient dY^T X (``"grad"``, length m)."""
    g = torch.Generator().manual_seed(m * 1000003 + k * 101 + n)
    if mode == "rows":
        a, b = torch.randn(1, k, generator=g).expand(m, k).to(dtype), torch.randn(k, n, generator=g).to(dtype)
        ref, length = slice(0, 1), k
    elif mode == "cols":
        a, b = torch.randn(m, k, generator=g).to(dtype), torch.randn(k, 1, generator=g).expand(k, n).to(dtype)
        ref, length = (slice(None), slice(0, 1)), k
    else:
        a = torch.randn(m, 1, generator=g).expand(m, n).contiguous().to(dtype).t()
        b = torch.randn(m, k, generator=g).to(dtype)
        ref, length = slice(0, 1), m
    y, terms = a @ b, a.abs().float() @ b.abs().float()
    spread = (y.float() - y[ref].float()).abs()
    return bool((y != y[ref]).any()), (spread / terms.clamp_min(1e-30)).max().item() / U[dtype], length


def kernels():
    for dtype, mode in itertools.product((torch.float32, torch.bfloat16), ("rows", "cols", "grad")):
        cases = [(m, k, n, *kernel_case(dtype, m, k, n, mode)) for m, k, n in SIZES]
        broken = [(m, k, n, rel) for m, k, n, differ, rel, _ in cases if differ]
        worst = max((rel for *_, rel in broken), default=0.0)
        print(f"kernel {mode:4s} {str(dtype):14s} broken {len(broken):3d}/{len(SIZES)} worst |dy|/(u sum|terms|) "
              f"{worst:.2f} shapes {[(m, k, n) for m, k, n, _ in broken][:6]}")


def breaking(seeds=(0, 1, 2), m=64, k=256, n=48):
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(1, k, generator=g).expand(m, k)
        w = torch.randn(k, n, generator=g)
        y = x @ w
        terms = x.abs() @ w.abs()           # sum_k |x_k w_k|: what a summation's rounding error scales with
        cases = {"shuffled fp32": (shuffled_matmul(x, w, g), torch.float32),
                 "shuffled fp32 -> bf16": (shuffled_matmul(x, w, g).bfloat16().float(), torch.bfloat16),
                 "stochastic rounding bf16": (stochastic_round(y, 8, g), torch.bfloat16)}
        for name, (value, dtype) in cases.items():
            spread = (value - value[:1]).abs()
            print(f"breaking seed {seed} {name:24s} differ {(spread > 0).float().mean().item():.3f} "
                  f"max |dy|/(u sum|xw|) {(spread / terms).max().item() / U[dtype]:.2f}")


@functools.cache
def derived(model_name: str, optimizer):
    """The (graph, derivation) of a zoo model or mHC's conformance graph under ``optimizer``: derived once per run."""
    from tensor_engine import derive_for
    from tensor_engine.model_zoo.models import gpt
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = gpt(2) if model_name == "gpt" else conformance_graph(eps=0.0)
    return graph, derive_for(graph, optimizer)


def key_bias_step(dtype, seed: int, eps: float, optimizer) -> tuple[float, float]:
    """One step of gpt(2) under the engine's rules for ``optimizer`` (base lr 1e-2, base ``eps``), the key bias (a
    cancelled gradient, which the rules do not step) stepped as the live query bias is: its largest gradient and step
    entry relative to the query bias's."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_ops import ENCODINGS
    from tensor_engine.torch_optim import EngineOptimizer
    optimizer = optimizer.with_base(optimizer.base.betas, eps)
    graph, d = derived("gpt", optimizer)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape(
        {"vocab": 16, "ctx": 8, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, {"width": 1.0}, {})).to(dtype)
    groups = param_groups(model, 1e-2, optimizer=optimizer)
    live = next(group for group in groups if group["name"] == "b_q0__0")
    executor = EngineOptimizer(groups + [{**live, "params": [model.params["b_k0__0"]], "name": "b_k0__0"}])
    ids = torch.randint(0, 16, (3, 8))
    inputs = {"tokens": ENCODINGS["one_hot"].build(ids, 16).to(dtype),
              "positions": ENCODINGS["position_index"].build(torch.zeros(3, 8, dtype=torch.long), 8).to(dtype)}
    (logits,), _ = model(None, inputs=inputs)
    torch.nn.functional.cross_entropy(logits.reshape(-1, 16), torch.randint(0, 16, (24,))).backward()
    grads, steps = _step(model, executor, ("b_k0__0", "b_q0__0"))
    return grads["b_k0__0"] / grads["b_q0__0"], steps["b_k0__0"] / steps["b_q0__0"]


def first_block_step(dtype, seed: int, eps: float, optimizer) -> tuple[dict[str, float], dict[str, float]]:
    """One step of mHC (base lr 1e-2, base ``eps``): its stepped first-block gates' (`onset.block_null`) largest
    gradient and step entries relative to the live write gate's, by name."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    optimizer = optimizer.with_base(optimizer.base.betas, eps)
    graph, d = derived("mhc", optimizer)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape({"vocab": 8, "d": 16, "n": 4, "d_ff": 32},
                                                                  {"width": 1.0, "depth": 1}, {"stream": 1})).to(dtype)
    executor = EngineOptimizer(param_groups(model, 1e-2, optimizer=optimizer))
    (logits,), _ = model(None, inputs={"tokens": torch.eye(8, dtype=dtype)})
    torch.nn.functional.cross_entropy(logits, torch.arange(8)).backward()
    grads, steps = _step(model, executor, ("W_pre__0", "W_res__0", "W_post__0"))
    return ({name: grads[f"{name}__0"] / grads["W_post__0"] for name in ("W_pre", "W_res")},
            {name: steps[f"{name}__0"] / steps["W_post__0"] for name in ("W_pre", "W_res")})


def _step(model, executor, keys) -> tuple[dict[str, float], dict[str, float]]:
    """The largest gradient entry of each of ``keys`` (after a backward), then its largest change in one ``executor``
    step."""
    before = {k: model.params[k].detach().clone() for k in keys}
    grads = {k: model.params[k].grad.abs().max().item() for k in keys}
    executor.step()
    return grads, {k: (model.params[k].detach() - before[k]).abs().max().item() for k in keys}


def cancellation(seeds=(0, 1, 2)):
    from tensor_engine import ADAM, LION
    for seed in seeds:
        for label, optimizer, dtype, eps in (("adam", ADAM, torch.float32, 1e-30), ("adam", ADAM, torch.float32, 1e-8),
                                             ("adam", ADAM, torch.float32, 1e-3), ("lion", LION, torch.float32, 1e-30),
                                             ("adam", ADAM, torch.float64, 1e-30)):
            grad, step = key_bias_step(dtype, seed, eps, optimizer)
            print(f"key bias seed {seed} {str(dtype):13s} {label} base eps {eps:g}: |g_bk|/|g_bq| = {grad:.3g} "
                  f"({grad / U[dtype]:.3g} u), step ratio {step:.3g}")
            grads, steps = first_block_step(dtype, seed, eps, optimizer)
            print(f"mHC first block seed {seed} {str(dtype):13s} {label} base eps {eps:g}: " + ", ".join(
                f"|g_{name}|/|g_W_post| = {r:.3g} ({r / U[dtype]:.3g} u), step ratio {steps[name]:.3g}"
                for name, r in grads.items()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    kernels()
    breaking()
    cancellation()
