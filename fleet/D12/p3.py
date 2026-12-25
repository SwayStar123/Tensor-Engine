"""Width-only probes: init written after construction, checkpoints, partial zeros, small tensors, biases."""
import sys, io, warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, factor_branches, parameterize, trace
from harness import run, X
warnings.filterwarnings("ignore")

class MLP(nn.Module):
    def __init__(self, w, init=None, bias=False):
        super().__init__()
        self.fc1 = nn.Linear(8, w, bias=bias)
        self.fc2 = nn.Linear(w, w, bias=bias)
        self.head = nn.Linear(w, 2, bias=False)
        if init: init(self)
    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

def std(m): return {n: round(float(p.std()), 5) for n, p in m.named_parameters()}
only = sys.argv[1] if len(sys.argv) > 1 else None
def case(name):
    go = only is None or only == name
    if go: print(f"== {name}")
    return go

if case("post_construction_no_init_"):
    # the user traces the class, then applies their own init to the target and never calls init_
    traced = trace(MLP, lambda m: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    d = derive_for(traced.graph, ADAM); rules = parameterize(d, ADAM)
    model = MLP(64)
    for p in model.parameters(): nn.init.normal_(p, std=5.0)          # far from the rule's init
    traced.apply_multipliers(model, rules, {"width": 64}, factors=d.factors, branches=factor_branches(d))
    try:
        groups = traced.param_groups(model, rules, {"width": 64}, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                                     optimizer=ADAM, reference={"width": 8})
        print("  param_groups accepted a model whose init is", std(model), "; rule plan:",
              [(n, round(v, 4)) for n, k, v in traced.init_plan(model, rules, {"width": 64})])
    except Exception as e:
        print("  REFUSED", str(e)[:300])

if case("zero_head_after_trace"):
    # traced with a random head; the user zeroes the target's head after init_ (common "zero-init last layer" line)
    traced = trace(MLP, lambda m: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    d = derive_for(traced.graph, ADAM); rules = parameterize(d, ADAM)
    model = MLP(64)
    traced.apply_multipliers(model, rules, {"width": 64}, factors=d.factors, branches=factor_branches(d))
    traced.init_(model, rules, {"width": 64})
    nn.init.zeros_(model.head.weight)
    try:
        traced.param_groups(model, rules, {"width": 64}, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                            optimizer=ADAM, reference={"width": 8})
        print("  param_groups accepted a zeroed head; traced rule for fc2 lr:", rules["fc2.weight"].lr,
              "head init rule:", rules["head.weight"].init_std)
    except Exception as e:
        print("  REFUSED", str(e)[:300])

if case("checkpoint_in_build"):
    torch.manual_seed(5)
    ckpt = {w: MLP(w).state_dict() for w in (4, 8, 16, 64)}
    def build(w):
        m = MLP(w); m.load_state_dict(ckpt[w]); return m
    run(build)
    print("  -- declared pretrained=True")
    run(build, pretrained=True)

if case("partial_zero_rows"):
    # half of the output rows zero (BEiT-style partial zero / masked init), half random
    def init(m):
        with torch.no_grad(): m.fc2.weight[: m.fc2.weight.shape[0] // 2].zero_()
    r = run(lambda w: MLP(w, init))
    if r: print("  zero rows after init_:", int((r[3].fc2.weight.abs().sum(1) == 0).sum()), "of", r[3].fc2.weight.shape[0])

if case("const_bias"):
    def init(m):
        nn.init.constant_(m.fc1.bias, 0.5); nn.init.constant_(m.fc2.bias, -2.0)
    r = run(lambda w: MLP(w, init, bias=True))
    if r: print("  biases:", float(r[3].fc1.bias[0]), float(r[3].fc2.bias[0]))

if case("seed_dependent_classification"):
    # the same user init classified at base widths 4 and 16: U(0, 1) entries (mean 0.5)
    init = lambda m: nn.init.uniform_(m.fc2.weight, 0, 1)
    for widths in ((4, 8), (16, 32)):
        print("  widths", widths)
        run(lambda w: MLP(w, init), widths=widths, target=64)
