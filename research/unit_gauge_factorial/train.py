"""One factorial run: #356's `run.run` loop (data order, schedule, validation) on the cell's model and groups, plus the
§9 diagnostics. Prints one JSON line. Usage: python train.py CELL VARIANT H SEED"""
import argparse
import json
import math
import time

import torch

import cells
import common
from demo_common import batch, ce, val_set

DIAG_STEPS = (1, 40, 400)


def eps_share(opt):
    """Per group: the update-weighted mean of eps / (sqrt(v_hat) + eps) (torch AdamW's bias-corrected denominator)."""
    out = {}
    for g in opt.param_groups:
        (p,) = g["params"]
        st = opt.state[p]
        t = float(st["step"])
        b1, b2 = g["betas"]
        denom = (st["exp_avg_sq"] / (1 - b2 ** t)).sqrt() + g["eps"]
        u = (st["exp_avg"] / (1 - b1 ** t) / denom).abs()
        out[g["name"]] = float((u * g["eps"] / denom).sum() / u.sum())
    return out


def run(cell, variant, h, seed):
    torch.set_num_threads(1)
    cpu0 = time.process_time()
    trained, plant = cells.PLANTS.get(variant, (variant, 1.0))
    steps = common.spec(trained)["steps"]
    model = cells.model(cell, trained, seed)
    opt = torch.optim.AdamW(cells.groups(cell, model, trained, h, plant))
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(seed)
    xv, yv = val_set()
    out = dict(cell=cell, arch=variant, h=h, lr=2.0 ** h, seed=seed)
    diag = {}
    t0 = time.time()
    for s in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * common.lr_at(s, 1.0, steps)
        x, y = batch(gen, common.spec(trained)["batch"])
        loss = ce(model(x)[0][0], y)
        if not torch.isfinite(loss):
            return dict(out, val=float("inf"), diverged=True, step=s, diag=diag, secs=time.time() - t0,
                        cpu=time.process_time() - cpu0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s + 1 in DIAG_STEPS:
            diag[f"eps_share@{s + 1}"] = eps_share(opt)
    with torch.no_grad():
        val = sum(ce(model(xv[i:i + 64])[0][0], yv[i:i + 64]).item() for i in range(0, len(xv), 64)) / (len(xv) // 64)
        diag["norm_mean"] = float(model.params[model.key("norm.weight", 0)].mean())
        diag["head_w_eff_rms"] = float(model.params[model.key("out.weight", 0)].pow(2).mean().sqrt()
                                       * model.multiplier("out.weight"))
    return dict(out, val=val, diverged=not math.isfinite(val), diag=diag, secs=time.time() - t0,
                cpu=time.process_time() - cpu0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("arch")
    ap.add_argument("h", type=float)
    ap.add_argument("seed", type=int)
    a = ap.parse_args()
    print(json.dumps(run(a.cell, a.arch, a.h, a.seed)), flush=True)
