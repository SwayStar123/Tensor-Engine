"""Per group, eps / RMS sqrt(v) after a full run (groups whose gradient is identically zero skipped: the first block's
q_mixer reads a one-source stack). Small ratios mean the arms' eps factors (engine vs mup on attnres) are inert.

    python research/attnres_depth/eps_check.py MODEL ARM DEPTH LOG2_LR
"""
import sys

import torch
import torch.nn.functional as F

from run import BATCH, build, engine, python_source, schedule, second_moment, SEQ

STEPS = 400

if __name__ == "__main__":
    model, arm, depth, log2_lr = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    torch.set_num_threads(1)
    traced, rules = engine(model == "attnres")
    data = python_source()
    data.seq = SEQ
    net, opt, _ = build(traced, rules, model == "attnres", arm, depth, log2_lr, 0)
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000)
    for t in range(STEPS):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * schedule(t, STEPS)
        (x,), y = data.batch(gen, BATCH)
        opt.zero_grad()
        F.cross_entropy(net(x).flatten(0, 1), y.flatten()).backward()
        opt.step()
    ratios = {}
    for g in opt.param_groups:
        rms = second_moment(opt.state[g["params"][0]]).mean().sqrt().item()
        if rms > 0:
            ratios[g["name"]] = g["eps"] / rms
    for name, r in sorted(ratios.items(), key=lambda kv: -kv[1])[:5]:
        print(f"{name}: eps / RMS sqrt(v) = {r:.2e}")
    print(f"max over {len(ratios)} groups: {max(ratios.values()):.2e}")
