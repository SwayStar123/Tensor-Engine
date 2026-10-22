"""GPU coordinate check for Muon/HyperP pretraining followed by Adam fine-tuning.  It measures coordinatewise hidden
and parameter changes across width after the shipped frontend and EngineOptimizer paths.  Prediction: median coordinate
slopes match the Adam engine exponent within 0.25; the null is an absolute discrepancy above 0.25, half the log2-width
spacing, and acceptance requires all three seeds.  Expected runtime is 3--5 hours per pretraining arm on one 24 GB GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.lora_coord_check import CodeBytes, DEPTH, EPS, LR, SEQ, build
from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_optim import EngineOptimizer


def setup(optimizer):
    traced = trace(lambda w: build(w, 1, True), lambda m: (torch.randint(0, 256, (2, SEQ)),), (32, 64),
                   {"idx": "BT"}, stacks={"h": "depth"})
    derivation = derive_for(traced.graph, optimizer)
    if derivation.issues:
        raise RuntimeError(f"derivation issues: {derivation.issues}")
    gauge = PRESETS["hyperp"].gauge if optimizer == PRESETS["hyperp"].optimizer else PRESETS["mup"].gauge
    return traced, parameterize(derivation, optimizer, gauge)


def groups(traced, rules, model, width, optimizer, lr, depth=DEPTH):
    result = traced.param_groups(model, rules, width, lr, EPS, {"depth": depth}, optimizer=optimizer)
    return [group for group in result if group["params"][0].requires_grad]


def train(model, opt, data, seed, steps, batch):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def run(arm, width, seed, pretrain_steps, finetune_steps, batch):
    pre_optimizer = MUON if arm == "muon" else PRESETS["hyperp"].optimizer
    pre_traced, pre_rules = setup(pre_optimizer)
    torch.manual_seed(seed)
    model = build(width, DEPTH, True)
    pre_traced.init_(model, pre_rules, width, {"depth": DEPTH})
    data = CodeBytes()
    train(model, EngineOptimizer(groups(pre_traced, pre_rules, model, width, pre_optimizer, 2.0 ** -7)),
          data, seed, pretrain_steps, batch)

    adam_traced, adam_rules = setup(ADAM)
    opt = EngineOptimizer(groups(adam_traced, adam_rules, model, width, ADAM, LR))
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    train(model, opt, data, 1000 + seed, finetune_steps, batch)
    records = {}
    for name, value in model.named_parameters():
        delta = (value.detach() - before[name]).double()
        if delta.ndim >= 2:
            coordinate = delta.flatten(0, -2).pow(2).mean(0).sqrt()
            records[name] = {"rms": delta.pow(2).mean().sqrt().item(), "coordinate_median": coordinate.median().item(),
                             "coordinate_max": coordinate.max().item()}
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("muon", "hyperp"), required=True)
    parser.add_argument("--widths", default="64,128,256,512")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--finetune-steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        from experiments._gpu_smoke import shipped_path_step
        result = {"smoke": {"arm": args.arm, **shipped_path_step()}}
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
        print(f"wrote {path}")
        return
    result = {seed: {width: run(args.arm, width, seed, args.pretrain_steps, args.finetune_steps, args.batch)
                     for width in map(int, args.widths.split(","))}
              for seed in map(int, args.seeds.split(","))}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
