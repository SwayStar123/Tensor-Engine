"""F200-V07 E1 / E2a: per-group and joint first-step logit changes on a tiny MLP (shipped path, float64).

    python fleet/V07/joint_step.py e1 --widths 64,256,1024 --seeds 48
    python fleet/V07/joint_step.py e2a --widths 64,256,1024 --seeds 48
"""
import argparse
from dataclasses import replace
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensor_engine import ADAM, SGD
from tensor_engine import validate as V
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer

ETA = 1e-6
BASE = {"in": 8, "hidden": 64, "out": 8}


def changes(graph, optimizer, ratios, groups, seed, batch=1):
    """One seed: each group's logit change per unit lr (`validate.measure_first_step`'s step, keeping the vectors)."""
    model, inputs = V._model_and_inputs(graph, optimizer, BASE, ratios, batch=batch, seq=1, seed=seed, base_depth=None,
                                        data=None, derivation=None, init_independent_of=("depth",))
    outputs, rec, _ = V._record_pass(graph, model, inputs, batch=batch, seq=1, data=None)
    keys = {k: p for k, p in model.params.items() if p.grad is not None}
    before = outputs[0].detach()
    dl = rec[graph.loss_inputs[0].name][0].grad.detach()
    out = {}
    for name, params in groups.items():
        saved = {k: p.detach().clone() for k, p in keys.items()}
        pgroups = _measuring_param_groups(model, ETA, DEFAULT_EPS, optimizer=optimizer, base_betas=DEFAULT_BETAS)
        for g in pgroups:
            if g["name"].rsplit("__", 1)[0] not in params:
                g["lr"] = 0.0
        EngineOptimizer(pgroups).step()
        with torch.no_grad():
            after, _ = model(None, inputs=inputs)
            for k, p in keys.items():
                p.copy_(saved[k])
        out[name] = ((after[0].detach() - before) / ETA).flatten().numpy()
    return out, dl.flatten().numpy()


def predicted(graph, optimizer, ratios, groups, scale=None):
    """The engine's function-space reading per group; ``scale``: parameter name -> a factor on its lr (`ParamStep.lr`)."""
    d = V.derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, d, V.parameterize(d, optimizer), Shape(BASE, V._ratios_of(ratios), {}))
    sc = step_constants(model, optimizer, batch=1, seq_len=1, betas=DEFAULT_BETAS)
    if scale:
        sc = replace(sc, params={k: replace(q, lr=q.lr * scale[k[0]]) for k, q in sc.params.items()})
    return {name: sc.function_space(set(params)) for name, params in groups.items()}


def boot(fn, n, reps=400):
    rng = np.random.default_rng(0)
    return float(np.std([fn(rng.integers(0, n, n)) for _ in range(reps)]))


def e1(widths, seeds):
    graph = mlp(depth=1, act="relu", biases=False)
    groups = {"A": {"W_in"}, "B": {"W_out"}, "AB": {"W_in", "W_out"}}
    rows = {}
    for width in widths:
        ratios = {"width": width / BASE["hidden"]}
        pred = predicted(graph, SGD, ratios, groups)
        runs = [changes(graph, SGD, ratios, groups, s)[0] for s in range(seeds)]
        sq = {g: np.array([np.mean(r[g] ** 2) for r in runs]) for g in groups}
        cos = np.array([r["A"] @ r["B"] / np.linalg.norm(r["A"]) / np.linalg.norm(r["B"]) for r in runs])
        rms = lambda g, i=slice(None): math.sqrt(sq[g][i].mean())                      # noqa: E731
        J = lambda i=slice(None): rms("AB", i) / math.sqrt(rms("A", i) ** 2 + rms("B", i) ** 2)   # noqa: E731
        S = lambda i=slice(None): rms("AB", i) / (rms("A", i) + rms("B", i))          # noqa: E731
        pj = pred["AB"]["rms"] / math.hypot(pred["A"]["rms"], pred["B"]["rms"])
        rows[width] = dict(
            meas_rms={g: rms(g) for g in groups}, meas_rms_se={g: boot(lambda i, g=g: rms(g, i), seeds) for g in groups},
            pred_rms={g: pred[g]["rms"] for g in groups},
            pred_over_meas={g: pred[g]["rms"] / rms(g) for g in groups},
            pred_over_meas_se={g: boot(lambda i, g=g: pred[g]["rms"] / rms(g, i), seeds) for g in groups},
            J_meas=J(), J_se=boot(J, seeds), S_meas=S(), S_se=boot(S, seeds), J_pred=pj,
            S_pred=pred["AB"]["rms"] / (pred["A"]["rms"] + pred["B"]["rms"]),
            cos_AB_mean=float(cos.mean()), cos_AB_se=float(cos.std() / math.sqrt(seeds)))
        # balanced: each group's lr divided by the engine's own single-group rms (both predicted rms = 1); the measured
        # changes are linear in each group's lr at eta = 1e-6, so the balanced joint change is their weighted sum
        m = {"W_in": 1 / pred["A"]["rms"], "W_out": 1 / pred["B"]["rms"]}
        bal = predicted(graph, SGD, ratios, groups, m)
        a = np.array([np.mean((m["W_in"] * r["A"]) ** 2) for r in runs])
        b = np.array([np.mean((m["W_out"] * r["B"]) ** 2) for r in runs])
        ab = np.array([np.mean((m["W_in"] * r["A"] + m["W_out"] * r["B"]) ** 2) for r in runs])
        jb = lambda i=slice(None): math.sqrt(ab[i].mean() / (a[i].mean() + b[i].mean()))       # noqa: E731
        ratio = lambda i=slice(None): bal["AB"]["rms"] / math.sqrt(ab[i].mean())               # noqa: E731
        rows[width]["balanced"] = dict(
            pred_rms={g: bal[g]["rms"] for g in groups}, meas_rms=dict(A=math.sqrt(a.mean()), B=math.sqrt(b.mean()),
                                                                     AB=math.sqrt(ab.mean())),
            J_pred=bal["AB"]["rms"] / math.hypot(bal["A"]["rms"], bal["B"]["rms"]), J_meas=jb(), J_se=boot(jb, seeds),
            S_meas=math.sqrt(ab.mean()) / (math.sqrt(a.mean()) + math.sqrt(b.mean())),
            pred_over_meas_AB=ratio(), pred_over_meas_AB_se=boot(ratio, seeds))
        print(width, json.dumps(rows[width]), flush=True)
    return rows


def e2a(widths, seeds):
    graph = mlp(depth=2, act="relu", biases=False)
    names = ["W_in", "W_h1", "W_out"]
    groups = {n: {n} for n in names}
    rows = {}
    for width in widths:
        ratios = {"width": width / BASE["hidden"]}
        mats = {}
        for label, opt in (("sgd", SGD), ("sign", ADAM)):
            runs = [changes(graph, opt, ratios, groups, s)[0] for s in range(seeds)]
            dots = np.array([[[r[g] @ r[h] for h in names] for g in names] for r in runs])   # seeds x 3 x 3

            def corr(i=slice(None)):
                m = dots[i].mean(0)
                return m / np.sqrt(np.outer(np.diag(m), np.diag(m)))
            mats[label] = corr()
            mats[label + "_se"] = np.std([corr(np.random.default_rng(b).integers(0, seeds, seeds)) for b in range(300)], 0)
        arc = 2 / math.pi * np.arcsin(np.clip(mats["sgd"], -1, 1))
        rows[width] = {k: v.round(4).tolist() for k, v in dict(rho_sgd=mats["sgd"], rho_se=mats["sgd_se"], C_sign=mats["sign"],
                                                           C_se=mats["sign_se"], arcsine=arc, diff=mats["sign"] - arc).items()}
        print(width, json.dumps(rows[width]), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("e1", "e2a"))
    ap.add_argument("--widths", default="64,256,1024")
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--out")
    a = ap.parse_args()
    result = dict(e1=e1, e2a=e2a)[a.which]([int(w) for w in a.widths.split(",")], a.seeds)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
