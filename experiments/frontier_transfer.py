"""Learning-rate transfer along width on a frontier replica: the engine's rules vs the published practice, with the
same optimizer (validation; small, sequential on the shared GPU).

Arms (both the model's published optimizer assignment, `geometry.MOONLIGHT`: update-RMS-matched Muon, gamma 0.2, on the
matrices whose fans both grow, AdamW elsewhere, as Moonlight / Kimi and, with gamma 0.18, DeepSeek-V4):
* ``engine``: the engine's init and per-parameter lr / eps exponents for that optimizer (`Traced.init_`,
  `Traced.param_groups`): RMS-matched Muon's hidden lr goes as width^-1/2;
* ``published``: one lr for every parameter at every width and PyTorch's default init (the published recipes give one
  global lr and no width rule).
Per width, a log2-spaced lr grid; per (width, lr), 3 seeds; constant lr after a 5% warmup, cosine to 0. The best lr per
width is chosen on the validation split, the reported loss is on the held-out test split (never the batches it is
selected on). Transfer = how much the best lr moves with width, and the test loss at each width's best lr.

    python -m experiments.frontier_transfer --model deepseek_v4 --arm engine --widths 64,128,256 --out results/...
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from experiments.frontier_check import DEVICE, text
from tensor_engine import derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import MOONLIGHT, PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.torch_optim import EngineOptimizer

EPS = 1e-8
WARMUP = 0.05


def engine(model: str):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    d = derive_for(traced.graph, MOONLIGHT)
    assert not d.issues, d.issues
    return traced, parameterize(d, MOONLIGHT, PRESETS["mup"].gauge)


def build(model: str, arm: str, width: int, seed: int, lr: float, traced, rules):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    sizes = {**rep.defaults, "width": width}
    torch.manual_seed(seed)
    net = rep.build(**sizes)
    widths = {a: sizes[a] for a in traced.bases}
    depths = {a: sizes[a] for a in rep.trace_axes if a not in traced.bases}
    if arm == "engine":
        traced.init_(net, rules, widths, depths)
    net = net.to(DEVICE)
    groups = traced.param_groups(net, rules, widths, lr, EPS, depths, optimizer=MOONLIGHT)
    if arm == "published":
        for g in groups:
            g["lr"], g["eps"] = lr, EPS
    groups = [g for g in groups if g["params"][0].requires_grad]
    opt = EngineOptimizer(groups)
    return net, opt, [g["lr"] for g in opt.param_groups]


def schedule(t: int, steps: int) -> float:
    w = max(1, int(WARMUP * steps))
    return (t + 1) / w if t < w else 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w)))


@torch.no_grad()
def evaluate(net, data, split: str, windows: int = 256) -> float:
    total, count = 0.0, 0
    old = data.eval_windows
    data.eval_windows = windows
    for (x,), y in data.eval_batches(split, size=64):
        total += F.cross_entropy(net(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        count += y.numel()
    data.eval_windows = old
    return total / count


def run_one(model, arm, width, lr, seed, steps, batch, data, traced, rules) -> dict:
    net, opt, base = build(model, arm, width, seed, lr, traced, rules)
    gen = torch.Generator().manual_seed(1000 + seed)
    loss = float("nan")
    for t in range(steps):
        f = schedule(t, steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return {"val": float("inf"), "test": float("inf"), "train": float("inf")}
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"val": evaluate(net, data, "val"), "test": evaluate(net, data, "test"), "train": loss.item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek_v4")
    ap.add_argument("--arm", choices=("engine", "published"), required=True)
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--lrs", default="-10,-9,-8,-7,-6,-5,-4")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from experiments.models.frontier import REPLICAS
    data = text(REPLICAS[args.model].seq)
    traced, rules = engine(args.model)
    for width in [int(w) for w in args.widths.split(",")]:
        for e in [float(v) for v in args.lrs.split(",")]:
            for seed in range(args.seeds):
                t0 = time.time()
                res = run_one(args.model, args.arm, width, 2.0 ** e, seed, args.steps, args.batch, data, traced, rules)
                rec = {"model": args.model, "arm": args.arm, "width": width, "log2_lr": e, "seed": seed,
                       "steps": args.steps, **res, "seconds": round(time.time() - t0, 1)}
                print(json.dumps(rec), flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
