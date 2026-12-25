"""3-seed coordinate check of the one disagreement: init of the mHC projection hc.fn (n*d -> (2+n)n).
Engine arm: the engine's full setup (init n^-1 on hc.fn). Blind arm: identical except hc.fn init std ∝ n^-1/2
(equal at the base width 16). Reads, at each width, the RMS of every hc.fn output at init and after T steps, and the
RMS of its change. Θ(1) change with no growth = maximal-and-stable; slope > 0 = blow-up with width."""
import json
import math
import sys
import warnings

import torch
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, CROSS_ENTROPY, EngineOptimizer, derive_for, factor_branches, parameterize, trace

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import Decoder

warnings.simplefilter("ignore")
VOCAB, SEQ, BATCH, STEPS = 32, 16, 8, int(sys.argv[2]) if len(sys.argv) > 2 else 30
WIDTHS, SEEDS, BASE = (32, 64, 128, 256, 512), (0, 1, 2), 16
OPT = {"adam": ADAM, "muon": MUON}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
data = torch.Generator().manual_seed(123)
tokens = torch.randint(0, VOCAB, (BATCH, SEQ + 1), generator=data)
example = lambda model: (tokens[:, :-1],)
traced = trace(Decoder, example, None, {"ids": "BT"}, axes={"width": (16, 32), "depth": (1, 2)},
               objective=CROSS_ENTROPY)
derivation = derive_for(traced.graph, OPT)
rules = parameterize(derivation, OPT)


def run(width, seed, arm):
    torch.manual_seed(seed)
    scale = {"width": width, "depth": 1}
    model = Decoder(width, 1).double()
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
    traced.init_(model, rules, scale)
    fns = {n: m for n, m in model.named_modules() if n.endswith("hc.fn")}
    if arm == "blind":     # n^-1/2 instead of the engine's n^-1: equal at BASE, so the engine std times sqrt(w/BASE)
        with torch.no_grad():
            for m in fns.values():
                m.weight.mul_(math.sqrt(width / BASE))
    groups = traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=1e-12, optimizer=OPT,
                                 base_weight_decay=0.0, base_betas=(0.9, 0.95), reference={"width": BASE, "depth": 1})
    opt = EngineOptimizer(groups)
    outs = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: outs.__setitem__(n, o.detach().clone()))
             for n, m in fns.items()]
    x, y = tokens[:, :-1], tokens[:, 1:]
    model(x)
    init = dict(outs)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        opt.step()
    model(x)
    rms = lambda t: float(t.square().mean().sqrt())
    return {n: {"init": rms(init[n]), "final": rms(outs[n]), "delta": rms(outs[n] - init[n])} for n in fns} | \
        {"loss": float(loss)}


results = {arm: {w: [run(w, s, arm) for s in SEEDS] for w in WIDTHS} for arm in ("engine", "blind")}


def slope(arm, key, site):
    xs = [math.log(w) for w in WIDTHS]
    ys = [math.log(sum(r[site][key] for r in results[arm][w]) / len(SEEDS)) for w in WIDTHS]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


sites = [k for k in results["engine"][WIDTHS[0]][0] if k != "loss"]
print(f"optimizer {sys.argv[1] if len(sys.argv) > 1 else 'adam'}, {STEPS} steps, widths {WIDTHS}, seeds {SEEDS}")
for arm in results:
    for site in sites:
        for key in ("init", "delta", "final"):
            per_seed = [[r[site][key] for r in results[arm][w]] for w in WIDTHS]
            print(f"{arm:6s} {site:22s} {key:5s} slope {slope(arm, key, site):+.3f}  "
                  + "  ".join(f"{sum(v) / 3:.3g}" for v in per_seed))
    print(f"{arm:6s} loss " + "  ".join(f"{sum(r['loss'] for r in results[arm][w]) / 3:.3f}" for w in WIDTHS))
# per-seed slopes of delta, for the 3-seed verdict
for arm in results:
    for site in sites:
        xs = [math.log(w) for w in WIDTHS]
        for s in range(len(SEEDS)):
            ys = [math.log(results[arm][w][s][site]["delta"]) for w in WIDTHS]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
            print(f"seed {SEEDS[s]} {arm:6s} {site:22s} delta slope {b:+.3f}")
