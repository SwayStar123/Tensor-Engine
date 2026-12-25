"""F200-V33: joint_router's change factor F = N rms(dp) / rms(ds) along the width under Adam, CE vs value objective,
whole step vs the logits' own step, on `softmax_change_audit.measured`'s path. Also the conditional model's curve.

    PYTHONPATH=. python fleet/V33/measure.py [seeds]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.softmax_change_audit import _own_step, _rates, _trial, change_factor
from tensor_engine import ADAM, CROSS_ENTROPY, EngineOptimizer, Graph
from tensor_engine.objectives import Objective
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import BASE_EPS, _classes, _inputs, mean_loss
from tests.joint_router import JOINT_BASE, SETTINGS

RATIOS = (2, 4, 8, 16, 32, 64)          # widths 64 .. 2048 over base 32
VALUE = Objective("value", "sum", "mean", "mean")
BASE_LR = 1e-3


def router(objective) -> Graph:
    """`tests.joint_router.joint_router()` with its loss's objective swapped."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1, experts=0), "embed"), "ln")
    p = g.feature_softmax(g.linear(x, members, "W_logits"), members, "p")
    g.loss(g.linear(p, vocab, "unembed"), objective)
    return g


def one(graph, d, rules, ratio, seed, whole):
    seq, batch = SETTINGS["seq"], SETTINGS["batch"]
    shape = Shape(JOINT_BASE, _rates("width", ratio), {})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape)
    groups = _measuring_param_groups(model, BASE_LR, BASE_EPS / seq, optimizer=ADAM, base_betas=DEFAULT_BETAS)
    inputs = _inputs(graph, shape, batch, seq)
    targets = torch.randint(0, _classes(graph, shape), (batch, seq))
    logits, before = model(None, record=True, inputs=inputs)
    mean_loss(graph, logits, targets, batch, shape.ratios).backward()
    if whole == "prop":     # the logits' input alone (embed, ln): the propagated part
        EngineOptimizer([g for g in groups if g["name"].rsplit("__", 1)[0] in ("embed", "ln")]).step()
    elif whole:
        EngineOptimizer(groups).step()
    else:
        _own_step(groups, "W_logits")
    with torch.no_grad():
        _, after = model(None, record=True, inputs=inputs)
    s0, p0 = (before[n][0].detach().double() for n in ("W_logits", "p"))
    ds, dp = ((after[n][0] - before[n][0].detach()).double() for n in ("W_logits", "p"))
    rms = lambda t: t.square().mean().sqrt().item()
    pmax = p0.max(-1).values
    # corr over positions between |ds| row norm and the row's peak p: does ds carry p?
    c = np.corrcoef(ds.norm(dim=-1).flatten().numpy(), pmax.flatten().numpy())[0, 1]
    return dict(F=ds.shape[-1] * rms(dp) / rms(ds), ds=rms(ds), dp=rms(dp), s=rms(s0), pmax=pmax.mean().item(),
                corr=float(c))


def run(seeds):
    out = {}
    for oname, obj in (("ce", CROSS_ENTROPY), ("value", VALUE)):
        graph = router(obj)
        d, rules = _trial(graph, ADAM, "width", **SETTINGS)
        for whole in (True, False, "prop"):
            arm = f"{oname}_{ {True: 'whole', False: 'own', 'prop': 'prop'}[whole]}"
            out[arm] = {r: [one(graph, d, rules, r, s, whole) for s in range(seeds)] for r in RATIOS}
            print(arm, {r: round(float(np.mean([x["F"] for x in v])), 4) for r, v in out[arm].items()}, flush=True)
    return out


def model_curve():
    """The conditional model's slope over each adjacent width pair and over the sharp window (CE graph; the model
    reads neither the objective nor the propagated part)."""
    curve = {}
    for win in ((2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (2, 4, 8), RATIOS):
        curve[str(win)] = change_factor(router(CROSS_ENTROPY), ADAM, "p", "width", base=JOINT_BASE, ratios=win,
                                        batch=SETTINGS["batch"], seq=SETTINGS["seq"])
    return curve


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("fleet/V33/results.json")
    res = {"model": model_curve()} if "--no-model" not in sys.argv else {}
    print("model", res.get("model"), flush=True)
    res["measured"] = {arm: {str(r): v for r, v in d.items()} for arm, d in run(seeds).items()}
    target.write_text(json.dumps(res, indent=1))
