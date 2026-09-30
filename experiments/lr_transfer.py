"""Learning-rate transfer across width for real PyTorch models (validation, small runs).

The classic muTransfer check. For each width, sweep the Adam learning rate over a log grid
with several seeds and report the median final eval loss:
  * engine: rules derived by tracing the model (tensor_engine.frontend), applied as param
    groups + re-initialisation relative to the smallest width;
  * standard: PyTorch's default init and one global learning rate (SP).
With correct rules the best learning rate stays put as width grows and loss improves
monotonically with width; under SP the best learning rate drifts.

Tasks: gpt (TinyStories bytes, next-byte prediction), cnn (CIFAR-10 classification),
hdit (CIFAR-10 denoising diffusion, epsilon prediction at log-normal noise levels).

    python -m experiments.lr_transfer --arch gpt
    python -m experiments.lr_transfer --arch hdit --widths 32,64,128
"""
from __future__ import annotations

import argparse
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import Adam, derive, parameterize
from tensor_engine.frontend import trace
from tests.hdit import HDiT
from tests.torch_models import CNN, GPT
from experiments.position_correlation import DATA, windows


@dataclass
class Task:
    build: Callable[[int], torch.nn.Module]
    example: Callable[[torch.nn.Module], tuple]
    layouts: dict
    batch: Callable[[np.random.Generator, bool], tuple]   # (rng, eval) -> (inputs tuple, target)
    loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    batch_size: int
    steps: int


def gpt_task(steps: int) -> Task:
    seq = 128
    raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
    split = int(len(raw) * 0.9)
    data = {False: raw[:split], True: raw[split:]}

    def batch(rng, evaluating):
        s = windows(data[evaluating], 32 if evaluating else 16, seq, rng)
        return (s[:, :-1],), s[:, 1:]

    return Task(build=lambda w: GPT(w, n_layer=2, vocab=256, block_size=seq, head_dim=16),
                example=lambda m: (torch.randint(0, 256, (2, seq)),), layouts={"idx": "BT"}, batch=batch,
                loss=lambda out, y: F.cross_entropy(out.flatten(0, 1), y.flatten()), batch_size=16, steps=steps)


def cifar(root="data"):
    folder = Path(root) / "cifar-10-batches-py"
    parts = [pickle.load(open(folder / f"data_batch_{i}", "rb"), encoding="bytes") for i in range(1, 6)]
    test = pickle.load(open(folder / "test_batch", "rb"), encoding="bytes")
    to_tensor = lambda d: (torch.tensor(d[b"data"]).view(-1, 3, 32, 32), torch.tensor(d[b"labels"]))  # noqa: E731
    xs, ys = zip(*(to_tensor(p) for p in parts))
    train = (torch.cat(xs).cuda(), torch.cat(ys).cuda())
    return {False: train, True: tuple(t.cuda() for t in to_tensor(test))}


def images(data, rng, evaluating, n):
    x, y = data[evaluating]
    idx = torch.as_tensor(rng.integers(0, len(x), n), device="cuda")
    return x[idx].float() / 127.5 - 1, y[idx]


def cnn_task(steps: int) -> Task:
    data = cifar()

    def batch(rng, evaluating):
        x, y = images(data, rng, evaluating, 512 if evaluating else 128)
        return (x,), y

    return Task(build=CNN, example=lambda m: (torch.randn(2, 3, 32, 32),), layouts={"x": "BCHW"}, batch=batch,
                loss=F.cross_entropy, batch_size=128, steps=steps)


def hdit_task(steps: int) -> Task:
    data = cifar()

    def batch(rng, evaluating):
        x0, _ = images(data, rng, evaluating, 256 if evaluating else 32)
        g = torch.Generator(device="cuda").manual_seed(int(rng.integers(1 << 31)))
        sigma = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), 1, generator=g, device="cuda"))
        eps = torch.randn(x0.shape, generator=g, device="cuda")
        noisy = (x0 + sigma[:, :, None, None] * eps) / torch.sqrt(1 + sigma[:, :, None, None] ** 2)
        return (noisy, torch.log(sigma) / 4), eps

    return Task(build=HDiT, example=lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)),
                layouts={"x": "BCHW", "c_noise": "BF"}, batch=batch, loss=F.mse_loss, batch_size=32, steps=steps)


TASKS = {"gpt": gpt_task, "cnn": cnn_task, "hdit": hdit_task}


def fit_optimum(log2_lrs, losses):
    """Sub-grid optimum: vertex of a parabola in (log2 lr, log loss) through the minimum and its
    neighbours (up to two each side). None if the minimum is at the edge of the grid or the fit is
    not convex."""
    x, y = np.asarray(log2_lrs, float), np.log(np.asarray(losses, float))
    finite = np.isfinite(y)
    if not finite.any():
        return None
    i = int(np.nanargmin(np.where(finite, y, np.inf)))
    if i == 0 or i == len(x) - 1 or not (finite[i - 1] and finite[i + 1]):
        return None
    lo, hi = max(0, i - 2), min(len(x), i + 3)
    keep = [k for k in range(lo, hi) if finite[k]]
    a, b, _ = np.polyfit(x[keep], y[keep], 2)
    return float(-b / (2 * a)) if a > 0 else None


def train(task, traced, rules, width, lr, seed, param):
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    if param == "engine":
        traced.init_(model, rules, width)
        opt = torch.optim.Adam(traced.param_groups(model, rules, width, lr, base_eps=1e-12), betas=(0.9, 0.99))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)
    rng = np.random.default_rng(seed)
    warmup = max(1, task.steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(task.steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        losses = []
        for _ in range(8):
            inputs, target = task.batch(eval_rng, True)
            losses.append(task.loss(model(*inputs), target).item())
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpt", choices=sorted(TASKS))
    ap.add_argument("--widths", default="64,128,256,512")
    ap.add_argument("--log2-lrs", default="-12,-11,-10,-9,-8,-7")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=488)      # gpt: 1M tokens at 16x128
    ap.add_argument("--params", default="engine,standard")
    args = ap.parse_args()

    task = TASKS[args.arch](args.steps)
    widths = [int(w) for w in args.widths.split(",")]
    lrs = [2.0 ** float(e) for e in args.log2_lrs.split(",")]
    traced = trace(task.build, task.example, (widths[0], 2 * widths[0]), task.layouts)
    derivation = derive(traced.graph)
    assert not derivation.issues, derivation.issues
    rules = parameterize(derivation, Adam())

    for param in args.params.split(","):
        print(f"\n{param}: median eval loss over {args.seeds} seeds, {args.arch}, {args.steps} steps"
              f" (lr = base lr for engine: the value at width {widths[0]})")
        print("width   " + "  ".join(f"2^{math.log2(lr):<5g}" for lr in lrs) + "   best")
        for w in widths:
            t0 = time.time()
            per_seed = np.array([[train(task, traced, rules, w, lr, s, param) for s in range(args.seeds)] for lr in lrs])
            row = [float(np.median(r)) if np.all(np.isfinite(r)) else float("nan") for r in per_seed]
            log2_lrs = [math.log2(lr) for lr in lrs]
            fits = [fit_optimum(log2_lrs, per_seed[:, k]) for k in range(args.seeds)]
            fits = [f for f in fits if f is not None]
            fitted = (f"fit 2^{np.median(fits):.2f} [{min(fits):.2f}, {max(fits):.2f}]" if len(fits) == args.seeds
                      else f"fit: optimum at grid edge for {args.seeds - len(fits)} seed(s)")
            print(f"{w:<7} " + "  ".join(f"{v:7.4f}" for v in row) + f"   {fitted}   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
