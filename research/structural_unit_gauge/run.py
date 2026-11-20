"""One unit-arm training run (`unit_arm`): the variant's engine `GraphModel` in the unit gauge, AdamW groups at base lr
c (`unit_arm.groups`), the harness's data order, schedule (2% warmup, cosine to 10%) and validation (256 windows).
``plant`` multiplies every group's lr (the planted control: its true optimum shift is -log2(plant) exactly).
Prints one JSON line."""
import argparse
import json
import math
import time

import torch

import common
import unit_arm
from demo_common import batch, ce, val_set

# controls: name -> (the variant it trains, lr multiplier)
CONTROLS = {"dense_plant": ("dense", 2 ** 1.25)}


def run(variant, c, seed):
    torch.set_num_threads(1)
    trained, plant = CONTROLS.get(variant, (variant, 1.0))
    sp = common.spec(trained)
    model = unit_arm.graph_model(trained, seed)
    groups = unit_arm.groups(model, c * plant)
    opt = torch.optim.AdamW(groups)
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(seed)
    xv, yv = val_set()
    out = dict(kind="U", arch=variant, lr=c, seed=seed)
    t0 = time.time()
    for s in range(sp["steps"]):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * common.lr_at(s, 1.0, sp["steps"])
        x, y = batch(gen, sp["batch"])
        loss = ce(model(x)[0][0], y)
        if not torch.isfinite(loss):
            return dict(out, val=float("inf"), diverged=True, step=s, secs=time.time() - t0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        val = sum(ce(model(xv[i:i + 64])[0][0], yv[i:i + 64]).item() for i in range(0, len(xv), 64)) / (len(xv) // 64)
    return dict(out, val=val, diverged=not math.isfinite(val), secs=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    ap.add_argument("lr", type=float)
    ap.add_argument("seed", type=int)
    a = ap.parse_args()
    print(json.dumps(run(a.arch, a.lr, a.seed)), flush=True)
