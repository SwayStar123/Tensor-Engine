"""3 depths x 3 seeds: apply the derived Adam rules, take one EngineOptimizer step per parameter class, and fit the
depth slope of (a) the init output RMS and (b) the change of the final stream (ln_f input) each class causes.
Engine prediction: every slope 0 (each class's L blocks together move the stream Theta(1))."""
import sys, math, warnings, collections
import torch
from tensor_engine import ADAM, MSE, EngineOptimizer, derive_for, factor_branches, parameterize, trace
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from zoo import ZOO
import zoo2

warnings.simplefilter("ignore")
import os
WIDTH, DEPTHS, SEEDS = int(os.environ.get("W", 64)), (2, 4, 8), (0, 1, 2)
x, y = torch.randn(16, 8), torch.randn(16, 4)


def stream(model, inp):
    got = []
    hook = model.ln_f.register_forward_pre_hook(lambda m, a: got.append(a[0].detach().clone()))
    model(inp)
    hook.remove()
    return got[0]


def cls(name):
    parts = name.split(".")
    return ".".join(p for p in parts if not p.isdigit())


for name in sys.argv[1:]:
    traced = trace(ZOO[name], lambda m: (x,), None, {"x": "BF"}, axes={"width": (8, 16), "depth": (1, 2)}, objective=MSE)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for depth in DEPTHS:
        scale = {"width": WIDTH, "depth": depth}
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = ZOO[name](WIDTH, depth)
            traced.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
            traced.init_(model, rules, scale)
            torch.manual_seed(100 + seed)
            for p in model.parameters():      # init_ is seed-fixed: redraw at the rule's std for seed variety
                if p.dim() >= 2 and p.std() > 0:
                    p.data = torch.randn_like(p) * p.std()
            state = {k: v.clone() for k, v in model.state_dict().items()}
            before = stream(model, x)
            rows["init stream rms"][depth].append(before.square().mean().sqrt().item())
            rows["init out rms"][depth].append(model(x).square().mean().sqrt().item())
            classes = sorted({cls(n) for n, _ in model.named_parameters()})
            for c in classes + ["ALL"]:
                model.load_state_dict(state)
                groups = traced.param_groups(model, rules, scale, base_lr=1e-2, base_eps=1e-12, base_betas=(0.9, 0.99),
                                             optimizer=ADAM, reference={"width": 8, "depth": 1})
                opt = EngineOptimizer(groups)
                opt.zero_grad()
                (model(x) - y).square().mean().backward()
                if c != "ALL":
                    for n, p in model.named_parameters():
                        if cls(n) != c:
                            p.grad = None
                opt.step()
                rows["d stream | " + c][depth].append((stream(model, x) - before).square().mean().sqrt().item())
    print(f"\n== {name} (width {WIDTH}, depths {DEPTHS}, seeds {SEEDS}); slope = d log / d log L")
    for key, by in rows.items():
        means = [sum(by[L]) / len(by[L]) for L in DEPTHS]
        if min(means) <= 0:
            print(f"{key:45s} zero {means}")
            continue
        slope = (math.log(means[-1]) - math.log(means[0])) / (math.log(DEPTHS[-1]) - math.log(DEPTHS[0]))
        print(f"{key:45s} slope {slope:+.2f}   means {' '.join(f'{m:.3g}' for m in means)}")
