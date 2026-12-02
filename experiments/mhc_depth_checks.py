"""mHC depth checks on the shipped engine: consensus retention of the executed Sinkhorn mixing against the engine's
stated leak bounds (fixed eps vs the engine's eps * L), one-block consensus (over depth, and over width at fixed
depth), and one Adam step per trainable arm (mixer-only, branch-only, all; each arm its own derivation on the
random-bias graph), each slope printed next to the engine's derived exponent, seed SE, t and a permutation null.

    python -m experiments.mhc_depth_checks --out results/mhc_depth_checks.json
"""
import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_ops import mix_streams
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from tensor_engine.validate import draw_inputs, _model_and_inputs, _ratios, _record_pass

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
L0, BATCH, SEQ, ETA, ITERS = 4, 2, 4, 1e-4, 20
WIDTH_L, WIDTH_RATIOS = 8, (1, 4, 16)
ARMS = {"mixer": {"W_res", "S_res"}, "branch": {"W_up", "W_down"}, "all": None}
PERMUTATIONS = 2000
_derived = {}
_arms = {}


def derived(eps):
    if eps not in _derived:
        graph = conformance_graph(eps=eps)
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        _derived[eps] = graph, d, parameterize(d, ADAM)
    return _derived[eps]


def arm_derived(eps, arm):
    """The random-bias graph with only the arm's parameters trainable (``None``: all), its derivation and rules."""
    if (eps, arm) not in _arms:
        graph = conformance_graph(eps=eps, random_biases=True)
        for name, param in graph.params.items():
            param.trainable = ARMS[arm] is None or name in ARMS[arm]
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        _arms[eps, arm] = graph, d, parameterize(d, ADAM)
    return _arms[eps, arm]


def engine_exponent(eps, arm, axis, tensor):
    """The arm derivation's exponent along ``axis`` of ``tensor``'s change per step relative to its init scale."""
    d = arm_derived(eps, arm)[1]
    return float((d.delta[tensor] - d.forward[tensor]).get(axis))


def rms(x):
    return x.pow(2).mean().sqrt().item()


def eps_transfer(eps, L):
    """The derivation's eps scale at depth L: eps_L = eps * (L / L0)^power, power read from its numeric record."""
    (scale, _), = (v for (_, attribute), v in derived(eps)[1].numeric_scales.items() if attribute == "eps")
    return (L / L0) ** float(scale.get("depth"))


def init_forward(eps, L, seed, fixed, width=1):
    """Model at depth L and its recording; ``fixed``: the graph's eps is divided by the engine's own scale so the
    executed eps is ``eps`` at every depth, otherwise the engine's transfer applies."""
    graph, d, rules = derived(eps / eps_transfer(eps, L) if fixed else eps)
    ratios = _ratios("depth", L / L0)
    ratios["width"] = float(width)
    shape = Shape(BASE, ratios, {"stream": L0})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, shape).double()
    with torch.no_grad():
        _, rec = model(None, record=True, inputs=draw_inputs(model, BATCH, SEQ))
    return model, rec


def engine_leak(eps, L, eps_eff):
    """The engine's stated per-block leak bounds at the executed eps (its `Sinkhorn._leakage` statement, whose
    numeric cap is read from the text) and over L blocks: (statement, cap, cap^L, lower at m ~ 1, lower^L)."""
    graph, d, _ = derived(eps)
    op = next(o for o in graph.ops if o.kind == "sinkhorn")
    rows = replace(op.attrs["rows"], base_size=BASE["n"])
    scale, _ = next(iter(d.numeric_scales.values()))
    stated = of(op)._leakage(rows, op.attrs["iters"], eps_eff, scale)
    cap = float(re.search(r"at most ([0-9.e+-]+) for every iters", stated.statement).group(1))
    return stated, cap, cap ** L


def leakage(eps, L, seed, fixed):
    model, rec = init_forward(eps, L, seed, fixed)
    y = rec["copies"][0]
    for B in rec["B"]:
        y = mix_streams(B, y)
    eps_eff = eps if fixed else eps * eps_transfer(eps, L)
    start = rec["copies"][0].mean(-2)
    _, cap, cap_L = engine_leak(eps, L, eps_eff)
    retention = rms(y.mean(-2)) / rms(start)
    return {"retention": retention, "cap": cap, "cap_pow_L": cap_L, "within": bool(retention <= cap_L)}


def one_block(eps, L, seed, width=1):
    """Mean and last disagreement ratio, the mean contraction r of the previous disagreement by the executed B,
    and the init RMS of the Sinkhorn's input (S_res) and of W_res."""
    model, rec = init_forward(eps, L, seed, False, width)
    factor = model.factors["res"]
    prev, ratios, contraction = rec["copies"][0], [], []
    for l, (B, C, b, X) in enumerate(zip(rec["B"], rec["C"], rec["W_down"], rec["res"])):
        write = factor * (C - C.mean(-1, keepdim=True)).unsqueeze(-1) * b.unsqueeze(-2)
        assert torch.allclose(X, mix_streams(B, prev) + factor * C.unsqueeze(-1) * b.unsqueeze(-2))
        if l:
            ratios.append(rms(X - X.mean(-2, keepdim=True)) / rms(write))
            y = prev - prev.mean(-2, keepdim=True)
            mixed = mix_streams(B, y)
            contraction.append(rms(mixed - mixed.mean(-2, keepdim=True)) / rms(y))
        prev = X
    return {"mean": float(np.mean(ratios)), "last": ratios[-1], "r": float(np.mean(contraction)),
            "S_res_rms": float(np.mean([rms(t) for t in rec["S_res"]])),
            "W_res_rms": float(np.mean([rms(t) for t in rec["W_res"]]))}


def step_change(eps, L, seed, arm):
    """Relative RMS change of the logits and of the final stream after one Adam step of the arm's trainable
    parameters (the others are frozen in the graph the rules were derived on, so they get no group)."""
    graph, d, rules = arm_derived(eps, arm)
    model, inputs = _model_and_inputs(graph, ADAM, BASE, {"depth": L / L0}, batch=BATCH, seq=SEQ, seed=seed,
                                      base_depth={"stream": L0}, data=None, derivation=d,
                                      init_independent_of=("depth",))
    logits, rec, _ = _record_pass(graph, model, inputs, batch=BATCH, seq=SEQ, data=None, declared=False)
    before, stream = logits.detach(), rec["res"][-1].detach()
    EngineOptimizer(param_groups(model, ETA, DEFAULT_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)).step()
    with torch.no_grad():
        (after,), rec2 = model(None, record=True, inputs=inputs)
    return {"logits": rms(after - before) / rms(before), "stream": rms(rec2["res"][-1] - stream) / rms(stream)}


def linear_slope(xs, values):
    return float(np.polyfit(xs, values, 1)[0])


def slope(depths, values):
    return float(np.polyfit(np.log(depths), np.log(values), 1)[0])


def spread(xs, table, key, f=lambda v: v):
    """Per-seed log-log slope of ``f(table[x][seed][key])`` over ``xs``: (mean, standard error over seeds)."""
    n = len(table[xs[0]])
    per_seed = [slope(xs, [f(table[x][s][key]) for x in xs]) for s in range(n)]
    return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1) / np.sqrt(n))


def permutation_band(xs, table, key, seed=0):
    """2.5-97.5% band of the mean log-log slope when each seed's depth labels are shuffled (``PERMUTATIONS`` draws)."""
    rng = np.random.default_rng(seed)
    x = np.log(xs)
    ys = np.log([[table[v][s][key] for v in xs] for s in range(len(table[xs[0]]))])
    null = [np.mean([np.polyfit(rng.permutation(x), y, 1)[0] for y in ys]) for _ in range(PERMUTATIONS)]
    return float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))


def report(label, m, se, predicted, note="", band=None):
    null = "" if band is None else f"  null [{band[0]:+.3f}, {band[1]:+.3f}]"
    print(f"  slope {label:24s} {m:+.3f} +- {se:.3f} (SE)  engine {predicted:+.3f}{note}  "
          f"t = {(m - predicted) / se:+.2f}{null}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/mhc_depth_checks.json")
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eps", type=float, default=1e-3)
    args = p.parse_args()
    depths, seeds = args.depths, range(args.seeds)
    out = {}

    print("(a) consensus retention, mean over seeds   [slope: -log(retention) vs L, mean +- SE over seeds]")
    for fixed in (True, False):
        table = {L: [leakage(args.eps, L, s, fixed) for s in seeds] for L in depths}
        name = "fixed eps" if fixed else "transferred eps"
        for L in depths:
            print(f"  {name:16s} L={L:3d} "
                  + "  ".join(f"{k}={np.mean([r[k] for r in table[L]]):.5f}" for k in table[L][0] if k != "within"))
        fits = np.array([linear_slope(depths, [-np.log(table[L][s]["retention"]) for L in depths]) for s in seeds])
        se = np.std(fits, ddof=1) / np.sqrt(len(fits))
        print(f"  {name:16s} slope = {np.mean(fits):.3e} +- {se:.1e} (SE)  (eps = {args.eps:g})")
        print(f"  {name:16s} retention <= the engine's proved cap^L for every L and seed: "
              f"{all(r['within'] for L in depths for r in table[L])}")
        if fixed:
            stated, *_ = engine_leak(args.eps, depths[0], args.eps)
            print(f"  engine statement: {stated.statement}")
            print(f"  engine eps numeric scale (Mono, depth power): {derived(args.eps)[1].numeric_scales}")
        out[f"leakage_{'fixed' if fixed else 'transferred'}"] = {"table": table, "slope": fits.tolist()}

    print("(b) disagreement after a block / that block's write deviation (transferred eps)")
    table = {L: [one_block(args.eps, L, s) for s in seeds] for L in depths}
    for L in depths:
        print(f"  L={L:3d} mean over blocks {np.mean([r['mean'] for r in table[L]]):.4f}  last "
              f"{np.mean([r['last'] for r in table[L]]):.4f}")
    out["one_block"] = table

    print(f"(b') width sweep at L = {WIDTH_L}, d = {BASE['d']} * ratio, batch {BATCH}, seq {SEQ}, transferred eps")
    ratios = list(WIDTH_RATIOS)
    wtable = {r: [one_block(args.eps, WIDTH_L, s, r) for s in seeds] for r in ratios}
    for r in ratios:
        mean = {k: np.mean([x[k] for x in wtable[r]]) for k in wtable[r][0]}
        print(f"  d={BASE['d'] * r:4d} (ratio-1) mean {mean['mean'] - 1:.5f}  last {mean['last'] - 1:.5f}  "
              f"r {mean['r']:.5f}  init RMS S_res {mean['S_res_rms']:.4f}  W_res {mean['W_res_rms']:.4f}")
    w_pred = float(derived(args.eps)[1].forward["W_res"].get("width"))
    print(f"  engine forward width exponent of W_res: {w_pred:+.3f} (r against it: a heuristic link, not derived)")
    for label, key in (("r (heuristic)", "r"), ("init RMS W_res", "W_res_rms")):
        m, se = spread(ratios, wtable, key)
        report(label, m, se, w_pred)
    out["width_sweep"] = wtable

    reference = None
    for eps in (0.0, 1e-6):
        table = {L: [{f"{arm}_{q}": v for arm in ARMS for q, v in step_change(eps, L, s, arm).items()}
                     for s in seeds] for L in depths}
        out[f"steps_eps_{eps:g}"] = table
        if reference:
            gap = max(abs(table[L][s][k] / reference[L][s][k] - 1)
                      for L in depths for s in seeds for k in reference[L][s])
            print(f"(c, d) eps = {eps:g}: every value matches eps = 0 to a relative {gap:.1e}")
            continue
        reference = table
        print(f"(c, d) one Adam step (eta {ETA:g}), relative RMS change, eps = {eps:g}, "
              f"permutation null {PERMUTATIONS} draws")
        for L in depths:
            mean = {k: np.mean([r[k] for r in table[L]]) for k in table[L][0]}
            print(f"  L={L:3d} " + "  ".join(f"{k}={v:.3e}" for k, v in mean.items()))
        for k in table[depths[0]][0]:
            arm, q = k.split("_")
            m, se = spread(depths, table, k)
            report(k, m, se, engine_exponent(eps, arm, "depth", "head" if q == "logits" else "res"),
                   band=permutation_band(depths, table, k))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
