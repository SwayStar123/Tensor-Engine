"""Gauge agreement: effective init std (mult*std) and function-space step (mult*lr under Adam) must scale with width
identically in the muP and unit gauges; executed recorded-tensor RMS and 32-step change must have matching width ratios."""
import sys, math, warnings, torch
warnings.simplefilter("ignore")
from tensor_engine import ADAM, derive_for, parameterize, UnitInit
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, param_groups, loss_fn
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import mlp, deep_transformer

def build(which):
    if which == "mlp":
        return mlp(act="tanh"), {"in": 8, "hidden": 16, "out": 4}, {}
    stream = "normalized" if which == "ngpt" else "prenorm"
    return (deep_transformer(stream=stream), {"heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16, "vocab": 16, "d_model": 16},
            {"stream": 2})

def run(which, opt, gauge, ratio, steps=32, seed=0, lr=1e-2):
    graph, base, bd = build(which)
    d = derive_for(graph, opt)
    rules = parameterize(d, opt, gauge)
    shape = Shape(base, {"width": ratio, "depth": 1.0}, bd)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape, unit=gauge.unit, seq_len=8 if gauge.unit else None)
    groups = param_groups(model, lr, 1e-12, optimizer=opt, base_betas=(0.9, 0.99))
    o = EngineOptimizer(groups)
    g = torch.Generator().manual_seed(123)
    if which == "mlp":
        x = torch.randn(16, 1, 8, generator=g); tgt = torch.randint(0, 4, (16, 1), generator=g)
        fwd = lambda rec=False: model(None, record=rec, inputs={"x": x})
    else:
        tok = torch.randint(0, 16, (8, 8), generator=g); tgt = torch.randint(0, 16, (8, 8), generator=g)
        fwd = lambda rec=False: model(tok, record=rec)
    with torch.no_grad():
        _, rec0 = fwd(True)
    radii0 = {gr["name"]: [p.detach().clone() for p in gr["params"]] for gr in groups}
    for _ in range(steps):
        o.zero_grad(); loss_fn(fwd()[0], tgt).backward(); o.step()
    with torch.no_grad():
        _, rec1 = fwd(True)
    rms = lambda t: t.double().pow(2).mean().sqrt().item()
    acts = {k: rms(torch.stack([a for a in v])) for k, v in rec0.items()}
    dl = {k: rms(torch.stack(rec1[k]) - torch.stack(v)) for k, v in rec0.items()}
    return model, rules, groups, acts, dl, radii0, o

if __name__ == "__main__":
    which, optname = sys.argv[1], sys.argv[2]
    opt = PRESETS[optname].optimizer
    out = {}
    for gname, gauge in (("mup", PRESETS["mup"].gauge), ("unit", UnitInit())):
        for ratio in (1.0, 4.0, 16.0):
            out[gname, ratio] = run(which, opt, gauge, ratio)
    keys = out["mup", 1.0][3].keys()
    print(f"{'tensor':28s} act-slope mup/unit   delta-slope mup/unit   (log4 of 16x/4x)")
    for k in keys:
        sl = lambda g, i: math.log(max(out[g, 16.0][i][k], 1e-300) / max(out[g, 4.0][i][k], 1e-300), 4)
        a, b, c, e = sl("mup", 3), sl("unit", 3), sl("mup", 4), sl("unit", 4)
        flag = "  <<<" if abs(a - b) > 0.25 or abs(c - e) > 0.25 else ""
        print(f"{k:28s} {a:+.2f} {b:+.2f}   {c:+.2f} {e:+.2f}{flag}")
