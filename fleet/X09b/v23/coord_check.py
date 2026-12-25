"""3-seed coordinate check of a per-parameter width rule on the V23b ConvNeXt.

A rule maps each parameter role to (init std exponent, lr exponent) in the multiplier-1 gauge. For widths n we train T
steps on one fixed batch and fit the log-log slope of rms(h_T - h_0) per layer output (and of rms(h_0) at init) against n.
Θ(1) means |slope| < TOL. Usage: python coord_check.py <rules.json> <optimizer> [out.json]."""
import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from convnext import ConvNeXt  # noqa: E402

WIDTHS = tuple(int(w) for w in __import__('os').environ.get('WIDTHS', '32,64,128,256,512').split(','))
SEEDS, STEPS, N0, TOL = (0, 1, 2), int(__import__("os").environ.get("STEPS", 5)), 32, 0.15
BASE_LR = {"sgd": float(__import__("os").environ.get("SGD_LR", 0.5)), "adam": 3e-3, "sign": 3e-3, "muon": 3e-2, "muon_member": 3e-2}
OWN = ("stem", "block0.dwconv", "block0.pwconv1", "block0.pwconv2", "down", "block1.dwconv", "block1.pwconv1",
       "block1.pwconv2", "head")
PROBES = ("stem", "stem_norm", "block0.dwconv", "block0.pwconv1", "block0.pwconv2", "block0", "down", "block1.dwconv",
          "block1.pwconv1", "block1.pwconv2", "block1", "head")


def role(name, p):
    if name.startswith("stem.weight"):
        return "input"
    if name == "head.weight":
        return "output"
    if name == "head.bias":
        return "head_bias"
    if name.endswith("dwconv.weight"):
        return "depthwise"
    if p.ndim >= 2:
        return "hidden"
    return "vector"


def newton_schulz(g, steps=5):
    x = g / (g.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


def step(model, opt, lrs, state):
    for name, p in model.named_parameters():
        g, lr = p.grad, lrs[name]
        if opt == "sgd":
            u = g
        elif opt == "sign":
            u = g.sign()
        elif opt.startswith("muon") and p.ndim >= 2:
            if opt == "muon_member" and name.endswith("dwconv.weight"):    # one 1x49 matrix per channel (the engine's)
                u = torch.stack([newton_schulz(r[None]) for r in g.reshape(g.shape[0], -1)]).reshape(g.shape)
            else:
                u = newton_schulz(g.reshape(g.shape[0], -1)).reshape(g.shape)
        else:   # adam (and muon's vectors): bias-corrected, beta1=0.9, beta2=0.999, eps tiny
            m, v, t = state.setdefault(name, [torch.zeros_like(p), torch.zeros_like(p), 0])
            t += 1
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            state[name][2] = t
            u = (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-30)
        p.data.add_(u, alpha=-lr)


def run(rule, opt, width, seed):
    torch.manual_seed(seed)
    model = ConvNeXt(width).double()
    base = ConvNeXt(N0).double()     # base init std per parameter: PyTorch's default at N0
    ratio = width / N0
    lrs = {}
    for (name, p), (_, p0) in zip(model.named_parameters(), base.named_parameters()):
        init_e, lr_e = rule[opt][role(name, p)]
        if p.ndim >= 2:
            p.data.normal_(0, p0.std().item() * ratio ** init_e)
        elif name.endswith("bias"):
            p.data.zero_()
        lrs[name] = BASE_LR[opt] * ratio ** lr_e
    gen = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(16, 3, 32, 32, generator=gen, dtype=torch.float64)
    y = torch.randint(0, 10, (16,), generator=gen)
    acts, ins = {}, {}
    for probe in PROBES:
        model.get_submodule(probe).register_forward_hook(lambda m, i, o, k=probe: acts.__setitem__(k, o.detach()))
        model.get_submodule(probe).register_forward_pre_hook(lambda m, i, k=probe: None if k in ins else ins.__setitem__(k, i[0].detach()))
    with torch.no_grad():
        model(x)
    init = dict(acts)
    state = {}
    for _ in range(STEPS):
        model.zero_grad()
        F.cross_entropy(model(x), y).backward()
        step(model, opt, lrs, state)
    with torch.no_grad():
        model(x)
    rms = lambda t: t.pow(2).mean().sqrt().item()
    with torch.no_grad():   # own update: each layer re-run on its init input with its trained weights
        own = {k: rms(model.get_submodule(k)(ins[k]) - init[k]) if k in OWN else float("nan") for k in PROBES}
    return {k: (rms(init[k]), rms(acts[k] - init[k]), own[k]) for k in PROBES}


def slope(ns, vs):
    xs, ys = [math.log(n) for n in ns], [math.log(max(v, 1e-300)) for v in vs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


def main():
    rule, opt = json.load(open(sys.argv[1])), sys.argv[2]
    torch.set_num_threads(1)
    out = {}
    for probe in PROBES:
        out[probe] = {"init": [], "delta": [], "own": []}
    for seed in SEEDS:
        res = {w: run(rule, opt, w, seed) for w in WIDTHS}
        for probe in PROBES:
            out[probe]["init"].append(slope(WIDTHS, [res[w][probe][0] for w in WIDTHS]))
            out[probe]["delta"].append(slope(WIDTHS, [res[w][probe][1] for w in WIDTHS]))
            if probe in OWN:
                out[probe]["own"].append(slope(WIDTHS, [res[w][probe][2] for w in WIDTHS]))
    print(f"{opt}: slope of rms vs width (3 seeds); Θ(1) iff |slope| < {TOL}")
    for probe, s in out.items():
        fmt = lambda v: " ".join(f"{x:+.2f}" for x in v)
        flag = "ok" if all(abs(x) < TOL for x in s["delta"] + s["own"]) else "OFF"
        own = f"   own {fmt(s['own'])}" if s["own"] else ""
        print(f"  {probe:16s} init {fmt(s['init'])}   delta {fmt(s['delta'])}{own}  {flag}")
    if len(sys.argv) > 3:
        json.dump(out, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
