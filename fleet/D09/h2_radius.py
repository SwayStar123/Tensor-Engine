"""Sphere radii over 32 executed steps: every sphere group's norm (per matrix / per row on its side) vs its init."""
import sys, warnings, torch
warnings.simplefilter("ignore")
sys.path.insert(0, "fleet/D09")
from h1_gauge import run
from tensor_engine import UnitInit
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_optim import EngineOptimizer

for which, name in (("tf", "hyperp"), ("ngpt", "ngpt"), ("ngpt", "synthesis"), ("ngpt", "hyperp"), ("tf", "ngpt"), ("mlp", "hyperp"), ("mlp", "ngpt")):
    for gauge in (PRESETS["mup"].gauge, UnitInit()):
        for lr in (1e-2, 1.0):
            try:
                model, rules, groups, acts, dl, p0, o = run(which, PRESETS[name].optimizer, gauge, 4.0, lr=lr)
            except Exception as e:
                print(which, name, gauge.name, lr, "REFUSED", type(e).__name__, str(e)[:150]); continue
            worst, n, moved = (0.0, None), 0, 1e9
            for g in o.param_groups:
                if not g["sphere"]:
                    continue
                for p, q in zip(g["params"], p0[g["name"]]):
                    members, rows = o._members(g, p)
                    a, b = p.detach().view(members, rows, -1), q.view(members, rows, -1)
                    dim = (1, 2) if g["per"] != "row" else (2,) if g["side"] == "in" else (1,)
                    na, nb = a.double().norm(dim=dim), b.double().norm(dim=dim)
                    rel = ((na - nb).abs() / nb).max().item()
                    n += 1
                    moved = min(moved, ((a - b).norm() / b.norm()).item())
                    if not rel <= worst[0]:
                        worst = (rel, g["name"], g["per"], g["side"], g["step"])
            print(f"{which:5s} {name:10s} {gauge.name:4s} lr={lr:<5} spheres={n:2d} worst rel radius drift={worst} min rel move={moved:.3g} finite={all(torch.isfinite(p).all() for p in model.parameters())}")
