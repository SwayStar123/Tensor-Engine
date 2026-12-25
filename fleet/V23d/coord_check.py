"""Coordinate check: train GCN / GAT at several widths under per-parameter width exponents (multiplier 1 gauge:
init std ∝ n^init, lr ∝ n^lr, both relative to width 64) and fit the width slope of each layer's output change.

A rule is right when every layer's change is Θ(1) in width (slope ≈ 0) and none blows up; a wrong lr shows as a
slope of the exponent error. Usage: python coord_check.py <GCN|GAT> <SGD|AdamW|sign|Muon> <spec json>."""
import json
import math
import sys
import torch
torch.set_num_threads(1)
from models import D_IN, GAT, GCN

WIDTHS, SEEDS, STEPS, NODES, BASE = (64, 128, 256, 512, 1024), (0, 1, 2), 10, 64, 64
BASE_LR = {"SGD": 0.05, "AdamW": 3e-3, "sign": 1e-3, "Muon": 0.02}
FAN_IN = {"fc1": "in", "fc2": "hid", "att_src": "out", "att_dst": "out", "head": "out"}


def orthogonalise(g):
    """Exact polar factor U V^T (Muon's idealised step); a vector is normalised."""
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    return u @ vh


def outputs(model, x):
    """Each parameter's layer output (the pre-aggregation linear map) on the fixed input, via hooks."""
    seen = {}
    hooks = [m.register_forward_hook(lambda m, i, o, k=k: seen.setdefault(k, o.detach().clone()))
             for k, m in model.named_children()]
    logits = model(x).detach()
    for h in hooks:
        h.remove()
    return seen, logits


def run(cls, opt, spec, width, seed):
    torch.manual_seed(seed)
    model = cls(width, NODES)
    ratio = width / BASE
    lrs = {}
    for name, p in model.named_parameters():
        layer = name.split(".")[0]
        init, lr = spec[layer]
        std = (1.0 if layer == "fc1" else BASE ** -0.5) * ratio ** init     # base std at width 64
        with torch.no_grad():
            p.normal_(0, std)
        lrs[name] = BASE_LR[opt] * ratio ** lr
    g = torch.Generator().manual_seed(100 + seed)
    x = torch.randn(*(1,) * (len(cls.layout) - 2), NODES, D_IN, generator=g)
    y = torch.randint(0, 4, (NODES,), generator=g)
    params = dict(model.named_parameters())
    adam = torch.optim.AdamW([{"params": [p], "lr": lrs[k]} for k, p in params.items()], weight_decay=0.0) \
        if opt == "AdamW" else None
    before, logits0 = outputs(model, x)
    for _ in range(STEPS):
        model.zero_grad()
        torch.nn.functional.cross_entropy(model(x).reshape(NODES, -1), y).backward()
        if adam:
            adam.step()
            continue
        with torch.no_grad():
            for k, p in params.items():
                step = {"SGD": p.grad, "sign": p.grad.sign(), "Muon": orthogonalise(p.grad)}[opt]
                p -= lrs[k] * step
    after, logits1 = outputs(model, x)
    rms = lambda t: t.pow(2).mean().sqrt().item()
    out = {k: rms(after[k] - before[k]) for k in before}
    out["logits"] = rms(logits1 - logits0)
    out["logits0"] = rms(logits0)
    return out


def slope(xs, ys):
    lx, ly = [math.log(v) for v in xs], [math.log(max(v, 1e-30)) for v in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    cls, opt, spec = {"GCN": GCN, "GAT": GAT}[sys.argv[1]], sys.argv[2], json.loads(sys.argv[3])
    per_seed = [[run(cls, opt, spec, w, s) for w in WIDTHS] for s in SEEDS]
    keys = per_seed[0][0].keys()
    report = {k: [round(slope(WIDTHS, [r[k] for r in rows]), 3) for rows in per_seed] for k in keys}
    report["values@max"] = {k: round(sum(rows[-1][k] for rows in per_seed) / 3, 4) for k in keys}
    print(json.dumps({"model": sys.argv[1], "opt": opt, "spec": spec, "slopes(3 seeds)": report}))


if __name__ == "__main__":
    main()
