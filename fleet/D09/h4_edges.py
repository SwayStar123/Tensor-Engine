"""Edge probes: a hand-built per-row sphere group with a zero row, and a tied embedding under the sphere presets."""
import sys, warnings, torch
warnings.simplefilter("ignore")
sys.path.insert(0, "fleet/D09")
from tensor_engine import ADAM, derive_for, parameterize, UnitInit
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, param_groups, loss_fn
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer

torch.manual_seed(0)
w = torch.nn.Parameter(torch.randn(4, 6))
with torch.no_grad():
    w[0].zero_()
o = EngineOptimizer([dict(params=[w], lr=0.1, eps=1e-12, betas=(0.9, 0.99), optimizer=ADAM, direction="adam",
                          sphere=True, per="row", step="raw", name="w")])
for _ in range(32):
    o.zero_grad(); (w @ torch.ones(6)).square().sum().add(w.sum()).backward(); o.step()
print("zero row on a per-row sphere after 32 steps: row norms", w.detach().norm(dim=1).tolist())

base = {"heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16, "vocab": 16, "d_model": 16}
for name in ("ngpt", "hyperp", "synthesis"):
    for gauge in (PRESETS["mup"].gauge, UnitInit()):
        try:
            opt = PRESETS[name].optimizer
            graph = deep_transformer(tied=True, stream=PRESETS[name].stream)
            d = derive_for(graph, opt)
            model = GraphModel(graph, d, parameterize(d, opt, gauge), Shape(base, {"width": 4.0, "depth": 1.0}, {"stream": 2}),
                               unit=gauge.unit, seq_len=8 if gauge.unit else None)
            groups = param_groups(model, 1e-2, 1e-12, optimizer=opt, base_betas=(0.9, 0.99))
            o = EngineOptimizer(groups)
            e = model.params["embed__0"]
            g = next(g for g in o.param_groups if g["name"] == "embed__0")
            dim = None if g["per"] != "row" else 1 if g["side"] == "in" else 0
            n0 = e.detach().double().norm(dim=dim).clone() if dim is not None else e.detach().double().norm()
            tok = torch.randint(0, 16, (8, 8))
            for _ in range(32):
                o.zero_grad(); loss_fn(model(tok)[0], tok.roll(1, 1)).backward(); o.step()
            n1 = e.detach().double().norm(dim=dim) if dim is not None else e.detach().double().norm()
            print(name, gauge.name, "tied embed", tuple(e.shape), {k: g[k] for k in ("sphere", "per", "side", "step")},
                  "max rel drift", ((n1 - n0).abs() / n0).max().item())
        except Exception as ex:
            print(name, gauge.name, "tied REFUSED", type(ex).__name__, str(ex)[:200])
