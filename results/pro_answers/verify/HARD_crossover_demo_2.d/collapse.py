"""Focus 2: the trained collapse on the shipped Engine arm (torch.optim.AdamW on the engine's groups, as release/train.py),
float64, real text. Per step: the mean share s and top eigen-share of the head's and block-2 w1's inputs, the executed
sign count of the batch gradient, and the rate bound T2.1: max_i |(dW a)_i| / (lr c_A(t) |a|_1) over the batch's positions
for every nn.Linear (weight decay's part removed).
Usage: collapse.py width log2_lr seed batch seq steps [law]"""
import json
import sys

import numpy as np
import torch

import common
from adam_bound import bound

width, log2_lr, seed, batch, seq, steps = (int(a) for a in sys.argv[1:7])
law = sys.argv[7] if len(sys.argv) > 7 else "real"
torch.set_default_dtype(torch.float64)
model, groups, info, cfg = common.build(width, log2_lr, seed, batch, 512, seq)
model.double()
base = [g["lr"] for g in groups]
by_param = {id(p): g for g in groups for p in g["params"]}
optimizer = torch.optim.AdamW(groups)
rng = np.random.default_rng(1000 + seed)
watch = {"head": "out", "b2.w1": "blocks.2.mlp.w1", "b0.w1": "blocks.0.mlp.w1", "b0.wq": "blocks.0.mixer.wq"}
linears = common.linears(model)
fan = {name: (g["lr"] * mod.in_features, tuple(g["betas"])) for name, mod in linears.items()
       for g in [by_param[id(mod.weight)]]}
out = {"config": dict(width=width, log2_lr=log2_lr, seed=seed, batch=batch, seq=seq, law=law),
       "lr_times_fan_in_over_base": {k: v[0] / 2.0**log2_lr for k, v in fan.items()},
       "betas": sorted({v[1] for v in fan.values()}), "tok_lr_over_base": by_param[id(model.tok.weight)]["lr"] / 2.0**log2_lr,
       "steps": []}
inputs = {}
hooks = [mod.register_forward_hook(lambda _m, i, _o, name=name: inputs.__setitem__(name, i[0].detach().reshape(-1, i[0].shape[-1])))
         for name, mod in linears.items()]
for step in range(steps):
    x, y = common.windows(rng, batch, seq, law)
    scale = common.schedule(cfg, step, 512)
    for g, lr in zip(optimizer.param_groups, base):
        g["lr"] = lr * scale
    loss = common.batch_gradient(model, x, y, batch)
    row = {"t": step, "loss": loss, "sched": scale}
    for label, name in watch.items():
        a = inputs[name]
        mean = a.mean(0)
        cov = a.T @ a / len(a)
        eig = torch.linalg.eigvalsh(cov)
        row[label] = {"mean_share": float(mean @ mean / cov.trace()), "eig_top": float(eig[-1] / eig.sum()),
                      "P_x": float(eig.sum() ** 2 / (eig**2).sum()),
                      "P_eff": common.sign_count(torch.sign(linears[name].weight.grad), a.T @ a)}
    before = {name: mod.weight.detach().clone() for name, mod in linears.items()}
    optimizer.step()
    worst = {}
    for name, mod in linears.items():
        g = by_param[id(mod.weight)]
        delta = mod.weight.detach() - before[name] * (1 - g["lr"] * g["weight_decay"])
        a = inputs[name]
        moved = (a @ delta.T).abs().amax(1) / (g["lr"] * bound(step + 1, *g["betas"]) * a.abs().sum(1))
        worst[name] = float(moved.max())
    row["rate_max"] = max(worst.values())
    row["rate_max_name"] = max(worst, key=worst.get)
    row["rate_head"] = worst["out"]
    out["steps"].append(row)
    print(json.dumps(row), file=sys.stderr, flush=True)
print(json.dumps(out))
