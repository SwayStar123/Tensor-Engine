"""E0 (PREREG.md): the stream gauge swap. Run A: wo / w2 init and lr x LAM (the scan's k + log2 LAM). Run B: the
scan's k, embedding init and lr x 1 / LAM. Both are trained in lockstep on the same batches; prints, per variant, the
largest relative train-loss difference over the run, the final val and probe-logit relative differences, and the
largest deviation of the stream ratio h_A / h_B from LAM over the blocks at the end.

    python research/stream_share_depth/gauge.py MODEL [--steps N]

Variants: Adam eps co-scaled with the swap (wo / w2 eps / LAM in A, embedding eps x LAM in B) or not (the scan as
run), in float64 and float32; and a non-gauge control (B without the embedding rescale), which must differ.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "attnres_depth")]

from run import BATCH, BRANCH_OUTPUTS, SEQ, build, engine, evaluate, python_source, schedule  # noqa: E402

LAM, DEPTH, SEED, PROBE = 2.0, 4, 10, 8
K0 = {"attnres": 1.0, "prenorm": -2.0}      # run A sits at the L = 4 grid centre (+2, -1)
LR = {"attnres": -8.0, "prenorm": -5.5}
EMBED = "embed.weight"


def make(model, side, coscale, dtype, traced, rules):
    attnres = model == "attnres"
    branch = K0[model] + (math.log2(LAM) if side == "A" else 0.0)
    net, opt, _ = build(traced, rules, attnres, "engine", DEPTH, LR[model], SEED, branch)
    with torch.no_grad():
        for g in opt.param_groups:
            if side == "B" and g["name"] == EMBED:
                g["params"][0].div_(LAM)
                g["lr"] /= LAM
                g["eps"] *= LAM if coscale else 1.0
            if side == "A" and g["name"].endswith(BRANCH_OUTPUTS) and coscale:
                g["eps"] /= LAM
    for q in net.parameters():
        q.data = q.data.to(dtype)
    return net, opt


def streams(net, x):
    """The stream entering each block and the final norm (pre-norm), or the stack's entries (AttnRes)."""
    out = []
    hooks = [b.register_forward_pre_hook(lambda m, a: out.append(a[0])) for b in net.blocks]
    hooks.append(net.norm.register_forward_pre_hook(lambda m, a: out.append(a[0])))
    with torch.no_grad():
        logits = net(x)
    for h in hooks:
        h.remove()
    return out, logits


def lockstep(model, steps, b_side, coscale, dtype, traced, rules, data):
    runs = [make(model, "A", coscale, dtype, traced, rules), make(model, b_side, coscale, dtype, traced, rules)]
    bases = [[g["lr"] for g in opt.param_groups] for _, opt in runs]
    gen = torch.Generator().manual_seed(1000 + SEED)
    worst = 0.0
    for t in range(steps):
        (x,), y = data.batch(gen, BATCH)
        losses = []
        for (net, opt), base in zip(runs, bases):
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * schedule(t, steps)
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        worst = max(worst, abs(losses[0] - losses[1]) / losses[1])
    (px,), _ = data.batch(torch.Generator().manual_seed(999), PROBE)
    (sa, la), (sb, lb) = (streams(net, px) for net, _ in runs)
    vals = [evaluate(net, data, "val") for net, _ in runs]
    return {"train_loss": worst, "val": abs(vals[0] - vals[1]) / vals[1],
            "logits": ((la - lb).norm() / lb.norm()).item(),
            "stream_ratio": max(((a - LAM * b).norm() / (LAM * b).norm()).item() for a, b in zip(sa, sb))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("attnres", "prenorm"))
    p.add_argument("--steps", type=int, default=400)
    a = p.parse_args()
    torch.set_num_threads(1)
    traced, rules = engine(a.model == "attnres")
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    variants = {"float64, eps co-scaled": ("B", True, torch.float64),
                "float64, eps as scanned": ("B", False, torch.float64),
                "float32, eps co-scaled": ("B", True, torch.float32),
                "float32, eps as scanned": ("B", False, torch.float32),
                "control: no embedding rescale (float64)": ("C", True, torch.float64)}
    for name, (side, coscale, dtype) in variants.items():
        r = lockstep(a.model, a.steps, side, coscale, dtype, traced, rules, data)
        print(json.dumps({"model": a.model, "variant": name, **r}), flush=True)


if __name__ == "__main__":
    main()
