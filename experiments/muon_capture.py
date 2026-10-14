"""Muon input capture on the shipped path of the frontier replicas, against the engine's capture certificates.

For every Muon-trained single-matrix `nn.Linear` weight (raw-parameter and stacked uses are not measured) the executed direction U (the
`EngineOptimizer` step's quintic output, recorded, not changed) and the module's inputs X give
kappa_in = ||X U^T||_F^2 / ||X||_F^2 on the step's own batch and on a fixed fresh probe batch, at the first update and
at step ``steps``. The diffuse reference is min(rank, fan_out) / fan_in (rule C, rank = tokens per step). Log-log
slopes over the widths, three seeds; the certificate (`Derivation.capture`) is printed next to them.

    python -m experiments.muon_capture --model kimi_k3 --values 64,128,256
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.frontier_check import _replicas, engine, make, text
from tensor_engine.torch_optim import EngineOptimizer


def _kappa(x: torch.Tensor, u: torch.Tensor) -> float:
    x = x.reshape(-1, x.shape[-1]).double()
    return float((x @ u.double().T).pow(2).sum() / x.pow(2).sum())


def measure(model: str, sizes: dict, seed: int, steps: int, batch: int, data, lr: float) -> dict:
    net, opt = make(model, "muon", sizes, seed, lr)
    linears = {m.weight: name for name, m in net.named_modules() if isinstance(m, nn.Linear)}
    groups = {p: g for g in opt.param_groups for p in g["params"]}
    tracked = {p: n for p, n in linears.items() if p in groups and groups[p]["transform"].name == "muon"}
    inputs: dict[str, torch.Tensor] = {}
    hooks = [m.register_forward_pre_hook(lambda mod, args, name=name: inputs.__setitem__(name, args[0].detach()))
             for name, m in net.named_modules() if isinstance(m, nn.Linear) and m.weight in tracked]
    directions: dict[int, torch.Tensor] = {}
    executed = EngineOptimizer._direction

    def record(self, group, state, g):
        u = executed(self, group, state, g)
        directions[id(state)] = u.detach().clone()
        return u

    (probe,), _ = data.batch(torch.Generator().manual_seed(7), batch)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    EngineOptimizer._direction = record
    try:
        for step in range(1, steps + 1):
            with torch.no_grad():
                net(probe)
            fresh = dict(inputs)
            (x,), y = data.batch(gen, batch)
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
            own = dict(inputs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (1, steps):
                for p, name in tracked.items():
                    if id(opt.state[p]) not in directions:      # a stacked parameter: one state per member
                        continue
                    u = directions[id(opt.state[p])]
                    tokens = own[name].reshape(-1, own[name].shape[-1]).shape[0]
                    rank = min(tokens, u.shape[0], u.shape[1])
                    out[(name, step)] = (_kappa(own[name], u), _kappa(fresh[name], u), rank / u.shape[1])
    finally:
        EngineOptimizer._direction = executed
        for h in hooks:
            h.remove()
    return out


def run(model: str, values: list[int], seeds: int, steps: int, batch: int, lr: float, out=None):
    rep = _replicas()[model]
    data = text(rep.seq)
    traced, _, d = engine(model, "muon")
    table: dict = {}
    for v in values:
        for seed in range(seeds):
            for key, kappas in measure(model, {**rep.defaults, "width": v}, seed, steps, batch, data, lr).items():
                table.setdefault(key, {}).setdefault(v, []).append(kappas)
    x = np.log(np.array(values, dtype=float))
    rows = []
    for (name, step), per in sorted(table.items()):
        if len(per) != len(values):
            continue
        cap = d.capture.get(traced.engine_name(name + ".weight"))
        fits = []
        for i in range(3):
            ys = np.array([[per[v][s][i] for v in values] for s in range(seeds)])
            slopes = [float(np.polyfit(x, np.log(y), 1)[0]) for y in ys]
            fits.append((float(ys.mean(0)[-1]), float(np.mean(slopes)), float(np.std(slopes))))
        rows.append({"param": name, "step": step, "own": fits[0], "fresh": fits[1], "diffuse": fits[2],
                     "certificate": None if cap is None else {"law": str(cap.law), "null": cap.position_null,
                                                              "own": str(cap.own.outcome),
                                                              "population": str(cap.population.outcome)}})
        c = rows[-1]["certificate"] or {}
        print(f"{name:44s} step {step}: own {fits[0][0]:.3f} ({fits[0][1]:+.2f}+-{fits[0][2]:.2f})  fresh "
              f"{fits[1][0]:.3f} ({fits[1][1]:+.2f}+-{fits[1][2]:.2f})  diffuse {fits[2][0]:.3f} "
              f"({fits[2][1]:+.2f})  [{c.get('law')}, own {c.get('own')}, population {c.get('population')}]",
              flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "values": values, "seeds": seeds, "steps": steps, "batch": batch,
                                "lr": lr, "rows": rows}) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--values", default="64,128,256")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0 ** -6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args.model, [int(v) for v in args.values.split(",")], args.seeds, args.steps, args.batch, args.lr, args.out)


if __name__ == "__main__":
    main()
