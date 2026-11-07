"""Pretrained frozen base + zero-init adapters at finite width: per-step changes against width (validation).

The adapter graph and the candidate parameterizations of `experiments.tp_frozen_order` (engine, upstream-first,
LoRA+ rates), plus the engine's rules for a *fresh* frozen base on a fresh base and the all-trained null. Each run goes
through the shipped path (`GraphModel` + `EngineOptimizer`, Adam): for a pretrained base, a GraphModel of the
pretraining graph trains the base (its pretraining derivation's rules) for ``--pre-steps`` steps on a pretraining
batch; its base weights are copied into a GraphModel of the fine-tuning graph, whose adapters are then trained on a
second batch. Recorded per fine-tuning step: the RMS change of every tensor (adapters per block: block 0's input
does not move, later blocks' inputs do). Reported: the log-log slope against width (64 .. 1024) of each change,
mean and spread over seeds, next to the engine's exponent.

    python -m experiments.frozen_adapter_widths --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.tp_frozen_order import OUT, adapters, candidates, pretraining_rules
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

BASE = {"vocab": 32, "d_model": 16, "rank": 4}
BASE_DEPTH = {"stream": 3}
WATCH = ("unembed", "res", "u", "W_up_A", "W_up_B", "W_up_sum", "W_down_A", "W_down_B", "W_down_sum")


def runs(opt):
    out = dict(candidates("adapters", opt))
    out["fresh base"] = derive_for(adapters(pretrained=False), opt)
    out["all trained"] = derive_for(adapters(pretrained=None), opt)      # the null: muP, every slope ~ 0
    return out


def data(seed: int, vocab: int, batch: int = 32):
    gen = torch.Generator().manual_seed(1000 + seed)
    tokens = torch.randint(0, vocab, (batch, 1), generator=gen)
    return tokens, torch.randint(0, vocab, (batch, 1), generator=gen), torch.randint(0, vocab, (batch, 1), generator=gen)


def fine_tune(d, opt, ratio: float, seed: int, steps: int, pre_steps: int, lr: float, pre_lr: float):
    """Per fine-tuning step: {(tensor, layer): RMS of its change}."""
    rules = parameterize(d, opt)
    shape = Shape(BASE, {"width": ratio, "depth": 1.0}, BASE_DEPTH)
    tokens, targets, pre_targets = data(seed, BASE["vocab"])
    torch.manual_seed(seed)
    model = GraphModel(d.graph, d, rules, shape)
    if d.pretraining:
        pretrained, pre, d_pre, rules_pre = pretraining_rules(d, opt)
        torch.manual_seed(seed)
        merged = {name: rules_pre[name] if name in pretrained else rules[name] for name in d.graph.params}
        base_model = GraphModel(pre, d_pre, merged, shape)
        groups = [g for g in param_groups(base_model, pre_lr, 1e-12, optimizer=opt, base_betas=(0.9, 0.99))
                  if g["name"].rsplit("__", 1)[0] in pretrained]
        o = EngineOptimizer(groups)
        for _ in range(pre_steps):
            o.zero_grad()
            loss_fn(base_model(tokens)[0], pre_targets).backward()
            o.step()
        with torch.no_grad():
            for key, p in model.params.items():
                if key.rsplit("__", 1)[0] in pretrained:
                    p.copy_(base_model.params[key])
    o = EngineOptimizer(param_groups(model, lr, 1e-12, optimizer=opt, base_betas=(0.9, 0.99)))
    changes = []
    with torch.no_grad():
        _, prev = model(tokens, record=True)
    for _ in range(steps):
        o.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        o.step()
        with torch.no_grad():
            _, cur = model(tokens, record=True)
        changes.append({(name, i): (b - a).double().pow(2).mean().sqrt().item()
                        for name, xs in cur.items() for i, (a, b) in enumerate(zip(prev[name], xs))})
        prev = cur
    return changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", nargs="+", type=float, default=[4, 8, 16, 32, 64])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--report", nargs="+", type=int, default=[1, 2, 4, 8, 12], help="steps whose slopes are printed")
    ap.add_argument("--only", nargs="+", default=None, help="candidate labels to run")
    ap.add_argument("--pre-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--pre-lr", type=float, default=0.02)
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    opt = ADAM
    widths = [BASE["d_model"] * r for r in args.ratios]
    lw = np.log2(widths)
    record = {}
    for label, d in runs(opt).items():
        if args.only and label not in args.only:
            continue
        res = {s: {r: fine_tune(d, opt, r, s, args.steps, args.pre_steps, args.lr, args.pre_lr) for r in args.ratios}
               for s in args.seeds}
        record[label] = {str(s): {str(r): [{f"{k[0]}@{k[1]}": v for k, v in step.items()} for step in steps]
                                  for r, steps in by_r.items()} for s, by_r in res.items()}
        print(f"\n=== {label}: engine issues {d.issues or 'none'}")
        print("  params (sigma, mu): " + ", ".join(f"{k} {r.sigma} {r.mu}" for k, r in d.params.items()
                                                   if r.mu is not None or k == "unembed"))
        keys = sorted({k for k in res[args.seeds[0]][args.ratios[0]][0] if k[0] in WATCH},
                      key=lambda k: (WATCH.index(k[0]), k[1]))
        report = [t - 1 for t in args.report if t <= args.steps]
        print(f"  {'tensor@block':16s} {'engine':>8s}  " + "  ".join(f"slope s{t + 1:<5d}" for t in report)
              + f"   RMS change at step {report[-1] + 1}, per width")
        for key in keys:
            e = d.delta.get(key[0])
            engine = "-" if e is None else f"{float(e.get('width')):+.2f}"
            slopes = []
            for t in report:
                per_seed = []
                for s in args.seeds:
                    ys = [res[s][r][t][key] for r in args.ratios]
                    per_seed.append(np.polyfit(lw, np.log2(ys), 1)[0] if min(ys) > 0 else math.nan)
                slopes.append(f"{np.mean(per_seed):+.2f}±{np.std(per_seed):.2f}")
            first = [np.mean([res[s][r][report[-1]][key] for s in args.seeds]) for r in args.ratios]
            print(f"  {key[0] + '@' + str(key[1]):16s} {engine:>8s}  " + "  ".join(slopes) + "   "
                  + " ".join(f"{x:.2e}" for x in first))
    (OUT / "frozen_adapter_widths.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
