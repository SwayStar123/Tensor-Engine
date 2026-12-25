"""F1 end to end: the first-step change of a dense tanh MLP, limit vs finite width, at an ordinary and a small lr."""
import sys
import torch
from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
sys.path.insert(0, ".")
from tests.tp_models import dense_tanh_mlp
from tests.tp_checks import series_at

torch.set_default_dtype(torch.float64)
OPT = {"adam": ADAM, "sgd": SGD}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
BASE = {"in": 8, "hidden": 16, "out": 8}
g = dense_tanh_mlp()
d = derive_for(g, OPT, init_independent_of=("depth",))
rules = parameterize(d, OPT)
gen = torch.Generator().manual_seed(0)
x = torch.randn(4, 1, 8, generator=gen)
targets = torch.tensor([[1], [2], [4], [7]])
tokens = torch.zeros(4, 1, dtype=torch.long)
inputs = {"x": x}
SEEDS, R = 4, 64.0
for lr in (1e-2, 1e-4, 1e-6):
    lim, fin = {}, {}
    for seed in range(SEEDS):
        tr = LimitModel(g, d, rules, OPT, BASE, None, None, base_lr=lr, virtual=64, seed=seed,
                        base_eps=None).train(tokens, targets, 1, inputs)
        for key in tr.values[0]:
            delta = tr.values[1][key] - tr.values[0][key]
            v = series_at(delta, R)
            lim.setdefault(key, []).append(0.0 if v is None else v.pow(2).mean().item())
        ft = finite_trace(g, d, rules, OPT, BASE, {"width": R}, tokens, targets, 1, base_lr=lr, base_eps=None,
                          seed=seed, inputs=inputs)
        for key in ft["values"][0]:
            dv = ft["values"][1][key].double() - ft["values"][0][key].double()
            fin.setdefault(key, []).append(dv.pow(2).mean().item())
    print(f"lr={lr:g}")
    for key, v in lim.items():
        if key in fin:
            l, f = float(sum(v) / SEEDS) ** 0.5, float(sum(fin[key]) / SEEDS) ** 0.5
            print(f"  delta {key[0]:8s} limit={l:.3e} finite(r={R:g})={f:.3e} ratio={l / f if f else float('nan'):.3f}")
