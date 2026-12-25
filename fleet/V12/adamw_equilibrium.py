"""F200-V12: AdamW equilibrium under the engine's decay coefficients (see PREREG.md).

    python fleet/V12/adamw_equilibrium.py speed          # one small run, timing
    python fleet/V12/adamw_equilibrium.py run [--procs N]   # every arm, to results/fleet_V12/runs.jsonl
"""
import argparse
from functools import cache
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tensor_engine import ADAM, Sphere, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, _ratios_of

OUT = ROOT / "results" / "fleet_V12"
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
WIDTHS, DEPTHS, SEEDS = (1, 2, 4), (1, 2), (0, 1, 2)
BATCH, SUCCESSORS, CHECKPOINTS = 16, 4, 100
INIT_CAP = 2400

_LAW = np.random.default_rng(0)
_SUCC = np.stack([_LAW.choice(BASE["vocab"], SUCCESSORS, replace=False) for _ in range(BASE["vocab"])])
_CUM = _LAW.dirichlet(np.ones(SUCCESSORS), BASE["vocab"]).cumsum(1)


def sequences(seed, count):
    rng = np.random.default_rng(seed)
    tokens = np.empty((count, BASE["ctx"] + 1), dtype=np.int64)
    tokens[:, 0] = rng.integers(BASE["vocab"], size=count)
    for t in range(1, BASE["ctx"] + 1):
        pick = (rng.random(count)[:, None] > _CUM[tokens[:, t - 1]]).sum(1).clip(max=SUCCESSORS - 1)
        tokens[:, t] = _SUCC[tokens[:, t - 1], pick]
    return torch.from_numpy(tokens)


@cache
def derived(sphere):
    optimizer = Sphere(ADAM) if sphere else ADAM
    graph = M.deep_transformer()
    return graph, derive_for(graph, optimizer), optimizer


def build(arm, width, depth, lr, wd, seed):
    """(model, groups): the engine's rules for ``arm`` (default / plant / init / sphere) at one size."""
    graph, d, optimizer = derived(arm == "sphere")
    rules = parameterize(d, optimizer, decay_radius="init" if arm == "init" else "update")
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, _ratios_of({"width": float(width), "depth": float(depth)}),
                                              {"stream": 2}))
    groups = param_groups(model, lr, BASE_EPS, optimizer=optimizer, base_weight_decay=wd, base_betas=DEFAULT_BETAS)
    if arm == "plant":
        for g in groups:
            if g.get("weight_decay"):
                g["weight_decay"] *= width ** 0.5
    return model, groups


def linear_reads(model):
    """Parameter name -> (input tensor name, output tensor name) of the op applying it."""
    reads = {}
    for op in model.graph.ops:
        if op.param is not None and op.inputs:
            reads[op.param.name] = (op.inputs[0].name, op.output.name)
    return reads


def shares(model, matrices, tokens):
    """||W x|| / (||W|| ||x||) per matrix key on the model's own activations."""
    with torch.no_grad():
        _, recorded = model(None, record=True, inputs={"tokens": F.one_hot(tokens, BASE["vocab"]).float()})
    reads, out = linear_reads(model), {}
    for key in matrices:
        name, layer = key.rsplit("__", 1)
        if name not in reads or reads[name][0] not in recorded:    # a graph input (one-hot) is not recorded
            continue
        x, y = (recorded[t][int(layer)] for t in reads[name])
        norm = float(model.params[key].norm())
        out[key] = float(y.norm()) / (norm * float(x.norm())) if norm > 0 else math.nan
    return out


def random_shares(model, matrices, tokens):
    """`shares` with every matrix replaced by Gaussian noise: the unaligned reference (multipliers included)."""
    saved = {k: model.params[k].detach().clone() for k in matrices}
    generator = torch.Generator().manual_seed(12345)
    with torch.no_grad():
        for k in matrices:
            model.params[k].copy_(torch.randn(saved[k].shape, generator=generator) * 0.1)
    out = shares(model, matrices, tokens)
    with torch.no_grad():
        for k in matrices:
            model.params[k].copy_(saved[k])
    return out


def train(arm, width, depth, lr, wd, seed, steps=None, tag=""):
    torch.set_num_threads(1)
    model, groups = build(arm, width, depth, lr, wd, seed)
    matrices = [g["name"] for g in groups if model.params[g["name"]].dim() >= 2]
    coeff = {g["name"]: (g["lr"], g.get("weight_decay") or 0.0) for g in groups if g["name"] in matrices}
    if steps is None:    # 8 horizons of the slowest decayed matrix group, capped
        slowest = min(a * b for a, b in coeff.values() if a * b > 0)
        steps = int(min(INIT_CAP, math.ceil(8 / slowest)))
    optimizer = EngineOptimizer(groups)
    data = sequences(1000 + seed, steps * BATCH).reshape(steps, BATCH, -1)
    probe = sequences(7, 64)[:, :-1]
    reference = random_shares(model, matrices, probe)
    w0 = {k: model.params[k].detach().clone() for k in matrices}
    n0 = {k: float(w0[k].norm()) for k in matrices}
    every = max(1, steps // CHECKPOINTS)
    series = {k: {"theta": [], "norm": [], "overlap": []} for k in matrices}
    ts, losses = [], []
    for t in range(steps):
        tokens = data[t]
        measured = t % every == 0 or t == steps - 1
        before = {k: model.params[k].detach().clone() for k in matrices} if measured else None
        optimizer.zero_grad()
        (y,) = model(None, inputs={"tokens": F.one_hot(tokens[:, :-1], BASE["vocab"]).float()})[0]
        loss = F.cross_entropy(y.reshape(-1, BASE["vocab"]), tokens[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        if not measured:
            continue
        ts.append(t)
        losses.append(float(loss))
        for k in matrices:
            a, b = before[k].double().flatten(), model.params[k].detach().double().flatten()
            na, nb = float(a.norm()), float(b.norm())
            if na > 0 and nb > 0:    # angle from the component of the new weight orthogonal to the old
                perp = b - a * (float(a @ b) / na ** 2)
                theta = math.atan2(float(perp.norm()), float(a @ b) / na)
            else:
                theta = math.nan
            series[k]["theta"].append(theta)
            series[k]["norm"].append(nb)
            series[k]["overlap"].append(float(b @ w0[k].double().flatten()) / n0[k] ** 2 if n0[k] > 0 else math.nan)
    final = shares(model, matrices, probe)
    return {"arm": arm, "tag": tag, "width": width, "depth": depth, "lr": lr, "wd": wd, "seed": seed, "steps": steps,
            "t": ts, "loss": losses,
            "groups": {k: {"lr": coeff[k][0], "wd": coeff[k][1], "shape": list(w0[k].shape), "norm0": n0[k],
                           "share": final.get(k), "share_random": reference.get(k), **series[k]} for k in matrices}}


def job(args):
    start = time.time()
    try:
        out = train(*args)
    except Exception as e:    # a refusal is a result, recorded with its arm and size
        out = {"arm": args[0], "width": args[1], "depth": args[2], "lr": args[3], "wd": args[4], "seed": args[5],
               "tag": args[7] if len(args) > 7 else "", "error": f"{type(e).__name__}: {e}"}
    out["seconds"] = time.time() - start
    return out


def jobs():
    sizes = [(w, d) for w in WIDTHS for d in DEPTHS]
    out = []
    for seed in SEEDS:
        for w, d in sizes:
            out.append(("default", w, d, 1e-2, 1.0, seed, 1000, "main"))
            if d == 1:
                out.append(("plant", w, d, 1e-2, 1.0, seed, 1000, "main"))
            out.append(("sphere", w, d, 1e-2, 1.0, seed, 300, "main"))
            out.append(("init", w, d, 1e-2, 1.0, seed, None, "main"))
        for w, d in ((1, 1), (4, 2)):
            for lr, wd in ((1e-2, 4.0), (1e-2, 0.25), (2e-2, 0.5)):
                out.append(("default", w, d, lr, wd, seed, int(round(10 / (lr * wd))), "horizon"))
    return sorted(out, key=lambda j: -(j[1] ** 2 * j[2] * (j[6] or INIT_CAP)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("speed", "run"))
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "speed":
        for arm, w, d in (("default", 1, 1), ("default", 4, 2), ("init", 4, 2), ("sphere", 2, 1)):
            r = job((arm, w, d, 1e-2, 4.0 if arm == "init" else 1.0, 0, 100 if arm != "init" else None, "speed"))
            if "error" in r:
                print(arm, w, d, r["error"])
                continue
            print(arm, w, d, "steps", r["steps"], f"{r['seconds']:.1f}s", "loss", r["loss"][0], r["loss"][-1])
            for k, g in r["groups"].items():
                print("  ", k, g["shape"], f"lr {g['lr']:.3g} wd {g['wd']:.3g} lrwd {g['lr'] * g['wd']:.3g}",
                      f"theta {g['theta'][0]:.3g}->{g['theta'][-1]:.3g} F {g['norm'][-1] / g['norm0'] if g['norm0'] else math.nan:.3g}",
                      f"share {g['share']} rand {g['share_random']}")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with mp.Pool(args.procs) as pool, open(OUT / "runs.jsonl", "w") as f:
            for i, r in enumerate(pool.imap_unordered(job, jobs())):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(i, r["arm"], r.get("tag"), r["width"], r["depth"], r["seed"], r.get("steps"),
                      f"{r['seconds']:.0f}s", r.get("error", ""), flush=True)
