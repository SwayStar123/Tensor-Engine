"""mHC depth checks on the shipped engine: consensus leakage of the executed Sinkhorn mixing (fixed eps vs the
engine's eps * L), one-block consensus, and one Adam step per parameter group (mixing-only, branch-only, all).

    python -m experiments.mhc_depth_checks --out results/mhc_depth_checks.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_ops import mix_streams
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from tensor_engine.validate import _draw_inputs, _model_and_inputs, _ratios, _record_pass

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
L0, BATCH, SEQ, ETA, ITERS = 4, 2, 4, 1e-4, 20
GROUPS = {"mixing": {"W_res", "S_res"}, "branch": {"W_up", "W_down"}, "all": None}
_derived = {}


def derived(eps):
    if eps not in _derived:
        graph = conformance_graph(eps=eps)
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        _derived[eps] = graph, d, parameterize(d, ADAM)
    return _derived[eps]


def rms(x):
    return x.pow(2).mean().sqrt().item()


def init_forward(eps, L, seed, fixed):
    """Model at depth L and its recording; ``fixed``: the graph's eps is raised by L / L0 so the engine's scale
    leaves ``eps`` at every depth, otherwise the engine's own transfer applies (eps_L = eps * L0 / L)."""
    graph, d, rules = derived(eps * L / L0 if fixed else eps)
    shape = Shape(BASE, _ratios("depth", L / L0), {"stream": L0})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape).double()
    with torch.no_grad():
        _, rec = model(None, record=True, inputs=_draw_inputs(model, BATCH, SEQ))
    return model, rec


def leakage(eps, L, seed, fixed):
    model, rec = init_forward(eps, L, seed, fixed)
    y = rec["copies"][0]
    for B in rec["B"]:
        y = mix_streams(B, y)
    eps_eff = eps if fixed else eps * L0 / L
    s = (1 - eps_eff) / (1 - (BASE["n"] + 1) * eps_eff ** (2 * ITERS) / (1 + BASE["n"] * eps_eff))
    start = rec["copies"][0].mean(-2)
    column = [B.sum(-2).mean().item() for B in rec["B"]]
    return {"retention": rms(y.mean(-2)) / rms(start), "s_pow_L": s ** L, "column_sum_product": float(np.prod(column))}


def one_block(eps, L, seed):
    model, rec = init_forward(eps, L, seed, False)
    factor = model.factors["res"]
    prev, ratios = rec["copies"][0], []
    for l, (B, C, b, X) in enumerate(zip(rec["B"], rec["C"], rec["W_down"], rec["res"])):
        write = factor * (C - C.mean(-1, keepdim=True)).unsqueeze(-1) * b.unsqueeze(-2)
        assert torch.allclose(X, mix_streams(B, prev) + factor * C.unsqueeze(-1) * b.unsqueeze(-2))
        if l:
            ratios.append(rms(X - X.mean(-2, keepdim=True)) / rms(write))
        prev = X
    return {"mean": float(np.mean(ratios)), "last": ratios[-1]}


def step_change(eps, L, seed, active):
    """Relative RMS change of the logits and of the final stream after one Adam step of the ``active`` groups."""
    graph, d, rules = derived(eps)
    model, inputs = _model_and_inputs(graph, ADAM, BASE, {"depth": L / L0}, batch=BATCH, seq=SEQ, seed=seed,
                                      base_depth={"stream": L0}, data=None, derivation=d,
                                      init_independent_of=("depth",))
    logits, rec, _ = _record_pass(graph, model, inputs, batch=BATCH, seq=SEQ, data=None)
    before, stream = logits.detach(), rec["res"][-1].detach()
    groups = param_groups(model, ETA, DEFAULT_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)
    for g in groups:
        if active is not None and g["name"].rsplit("__", 1)[0] not in active:
            g["lr"] = 0.0
    EngineOptimizer(groups).step()
    with torch.no_grad():
        (after,), rec2 = model(None, record=True, inputs=inputs)
    return {"logits": rms(after - before) / rms(before), "stream": rms(rec2["res"][-1] - stream) / rms(stream)}


def slope(depths, values):
    return float(np.polyfit(np.log(depths), np.log(values), 1)[0])


def spread(depths, table, key):
    """Per-seed log-log slope of ``table[L][seed][key]`` over depth: (mean, std over seeds)."""
    per_seed = [slope(depths, [table[L][s][key] for L in depths]) for s in range(len(table[depths[0]]))]
    return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/mhc_depth_checks.json")
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eps", type=float, default=1e-3)
    args = p.parse_args()
    depths, seeds = args.depths, range(args.seeds)
    out = {}

    print("(a) consensus retention, mean over seeds   [slope: -log(retention) vs L, mean +- seed std]")
    for fixed in (True, False):
        table = {L: [leakage(args.eps, L, s, fixed) for s in seeds] for L in depths}
        name = "fixed eps" if fixed else "transferred eps"
        for L in depths:
            print(f"  {name:16s} L={L:3d} " + "  ".join(f"{k}={np.mean([r[k] for r in table[L]]):.5f}" for k in table[L][0]))
        fits = [np.polyfit(depths, [-np.log(table[L][s]["retention"]) for L in depths], 1)[0] for s in seeds]
        print(f"  {name:16s} slope = {np.mean(fits):.3e} +- {np.std(fits, ddof=1):.1e}  (eps = {args.eps:g})")
        out[f"leakage_{'fixed' if fixed else 'transferred'}"] = {"table": table, "slope": fits}

    print("(b) disagreement after a block / that block's write deviation (transferred eps)")
    table = {L: [one_block(args.eps, L, s) for s in seeds] for L in depths}
    for L in depths:
        print(f"  L={L:3d} mean over blocks {np.mean([r['mean'] for r in table[L]]):.4f}  last "
              f"{np.mean([r['last'] for r in table[L]]):.4f}")
    out["one_block"] = table

    for eps in (0.0, 1e-6):
        table = {L: [{f"{group}_{q}": v for group, active in GROUPS.items()
                      for q, v in step_change(eps, L, s, active).items()} for s in seeds] for L in depths}
        print(f"(c, d) one Adam step (eta {ETA:g}), relative RMS change, eps = {eps:g}")
        for L in depths:
            mean = {k: np.mean([r[k] for r in table[L]]) for k in table[L][0]}
            print(f"  L={L:3d} " + "  ".join(f"{k}={v:.3e}" for k, v in mean.items()) +
                  f"  mixing/branch logits={mean['mixing_logits'] / mean['branch_logits']:.3e}")
        for k in table[depths[0]][0]:
            m, sd = spread(depths, table, k)
            print(f"  slope {k:16s} {m:+.3f} +- {sd:.3f}")
        out[f"steps_eps_{eps:g}"] = table

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
