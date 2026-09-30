"""Learning-rate transfer across width for real PyTorch models (validation, small runs).

The classic muTransfer check. For each width, sweep the Adam learning rate over a log grid
with several seeds and report the median final eval loss:
  * engine: rules derived by tracing the model (tensor_engine.frontend), applied as param
    groups + re-initialisation relative to the smallest width;
  * standard: PyTorch's default init and one global learning rate (SP).
With correct rules the best learning rate stays put as width grows and loss improves
monotonically with width; under SP the best learning rate drifts.

    python -m experiments.lr_transfer --arch gpt
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import Adam, derive, parameterize
from tensor_engine.frontend import trace
from tests.torch_models import GPT
from experiments.position_correlation import DATA, windows

SEQ, BATCH = 128, 16


def gpt_setup():
    raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
    split = int(len(raw) * 0.9)
    data = {"train": raw[:split], "eval": raw[split:]}
    build = lambda w: GPT(w, n_layer=2, vocab=256, block_size=SEQ, head_dim=16)  # noqa: E731
    example = lambda m: (torch.randint(0, 256, (2, SEQ)),)  # noqa: E731
    return data, build, example, {"idx": "BT"}


def batch(data, n, rng):
    seq = windows(data, n, SEQ, rng)
    return seq[:, :-1], seq[:, 1:]


def train(build, traced, rules, data, width, lr, seed, tokens, param):
    torch.manual_seed(seed)
    model = build(width).cuda()
    if param == "engine":
        traced.init_(model, rules, width)
        groups = traced.param_groups(model, rules, width, lr, base_eps=1e-12)
        opt = torch.optim.Adam(groups, betas=(0.9, 0.99))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)
    rng = np.random.default_rng(seed)
    steps = tokens // (BATCH * SEQ)
    warmup = max(1, steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        x, y = batch(data["train"], BATCH, rng)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                  for x, y in (batch(data["eval"], 32, eval_rng) for _ in range(16))]
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gpt", choices=["gpt"])
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--log2-lrs", default="-12,-11,-10,-9,-8,-7")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--params", default="engine,standard")
    args = ap.parse_args()

    data, build, example, layouts = gpt_setup()
    widths = [int(w) for w in args.widths.split(",")]
    lrs = [2.0 ** float(e) for e in args.log2_lrs.split(",")]
    traced = trace(build, example, (widths[0], 2 * widths[0]), layouts)
    derivation = derive(traced.graph)
    assert not derivation.issues, derivation.issues
    rules = parameterize(derivation, Adam())

    for param in args.params.split(","):
        print(f"\n{param}: median eval loss over {args.seeds} seeds, {args.tokens:,} tokens"
              f" (lr = base lr for engine: the value at width {widths[0]})")
        print("width   " + "  ".join(f"2^{math.log2(lr):<5g}" for lr in lrs) + "   best")
        for w in widths:
            t0 = time.time()
            row = []
            for lr in lrs:
                runs = [train(build, traced, rules, data, w, lr, s, args.tokens, param) for s in range(args.seeds)]
                row.append(float(np.median(runs)) if all(np.isfinite(runs)) else float("nan"))
            best = lrs[int(np.nanargmin(row))] if any(np.isfinite(row)) else float("nan")
            print(f"{w:<7} " + "  ".join(f"{v:7.4f}" for v in row) + f"   2^{math.log2(best):g}   ({time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
