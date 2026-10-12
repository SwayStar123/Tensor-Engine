"""Measure finite-width damping predictions for attention, qk-norm, and the V4 replica.
Registered criteria and outcomes live in the dated findings entry."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.damping import damping
from tensor_engine.tp.compare import width_exp
from tensor_engine.tp.finite import _Ones
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _objective
from experiments.unit_scores_widths import float64_inputs
from tests.models import deep_transformer
from tests.tp_models import attention_graph

TF = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
OPTS = {"adam": ADAM, "muon": MUON}

# Registered on origin/claude/compassionate-dirac-f41djg in 7b64ef9c and e241a799;
# results were first added in 5cd3ee03. Values here are the executable criteria.
REGISTERED = {
    "P1.1": {"case": "attention", "key": "u:W_q", "step": 1, "target": -1.5, "tol": 0.1},
    "P1.2": {"case": "attention", "key": "dg:W_q", "steps": (2, 10), "target": -1.0, "tol": 0.15},
    "P1.3": {"case": "attention", "kind": "lr_ratio", "lrs": (0.02, 0.1), "target": 5.0, "tol": 1.0,
              "comparison": True},
    "P1.4": {"case": "attention", "key": "change:scores", "step": 1, "target": -0.5, "tol": 0.1},
    "P1.5": {"case": "attention", "kind": "small_eps", "eps": 1e-6, "targets": (-1.0, 0.0), "tol": 0.1,
              "comparison": True},
    "P1.6": {"case": "attention", "kind": "muon_eps", "eps": (1.0, 1e4), "targets": (0.0, -0.5),
              "tol": (0.15, 0.1), "comparison": True},
    "P2.1": {"case": "qk_norm", "key": "u:k_norm", "step": 1, "target": -0.5, "tol": 0.1,
              "expected_failure": True},
    "P2.2": {"case": "qk_norm", "key": "dg:k_norm", "steps": (2, 10), "target": 0.0, "tol": 0.15,
              "expected_failure": True},
    "P2.3": {"case": "qk_norm", "kind": "small_eps", "eps": 1e-6, "target": 0.0, "tol": 0.1,
              "comparison": True},
    "P2.4": {"case": "qk_norm_untied", "key": "u:k_norm", "step": 1, "target": -0.5, "tol": 0.1,
              "expected_failure": True},
    "P3.1": {"case": "deepseek_v4", "kind": "built_gain", "minimum": 0.5, "expected_failure": True},
    "P3.2": {"case": "deepseek_v4", "kind": "step_ratio", "target": 2.0, "tol": 0.5,
              "expected_failure": True},
    "P3.3": {"case": "deepseek_v4", "kind": "lr_closer_to_zero", "lrs": (0.02, 0.1),
              "expected_failure": True, "comparison": True},
}


@dataclass
class Case:
    graph: object
    base: dict
    depth: dict
    params: tuple            # parameters followed (every layer's copy)
    tensors: tuple = ()      # tensors whose change since init is followed
    ratios: dict = field(default_factory=dict)      # fixed ratios of other axes
    data: tuple = (16, 2, 4)                         # vocabulary, batch, positions
    gauge: object = None


def replica(model: str) -> Case:
    from tensor_engine import roles
    from tensor_engine.geometry import PRESETS
    from experiments.tp_frontier_check import traced
    t = traced(model)
    hc = [n for n in t.graph.params if n.startswith("blocks.0.csa.hc.base_")]
    return Case(t.graph, {n: t.base_sizes[n] for n in t.graph.dims}, {s: 1 for s in roles.blocks(t.graph)},
                (*hc, "collapse.base", "blocks.0.csa.body.wq_a.weight"), ratios={a: 2.0 for a in set(t.stacks.values())},
                data=(256, 1, 16), gauge=PRESETS["mup"].gauge)


CASES = {
    "attention": lambda: Case(attention_graph(scale_heads=False), TF, {}, ("W_q", "W_k", "W_v", "unembed"), ("scores",)),
    "qk_norm": lambda: Case(deep_transformer(tied=True), TF, {"stream": 2}, ("q_norm", "k_norm", "ln_attn", "W_v")),
    "qk_norm_untied": lambda: Case(deep_transformer(), TF, {"stream": 2}, ("q_norm", "k_norm", "ln_attn", "W_v")),
    "deepseek_v4": lambda: replica("deepseek_v4"),
}


def data(vocab, batch, positions):
    gen = torch.Generator().manual_seed(0)
    return (torch.randint(0, vocab, (batch, positions), generator=gen),
            torch.randint(0, vocab, (batch, positions), generator=gen))


def rms(x) -> float:
    return x.double().pow(2).mean().sqrt().item()


def run(case, d, rules, opt, r, seed, steps, lr, eps):
    """Per step k = 1 .. steps: per followed parameter (summed over layers by RMS) its stored gradient g_k, g_k - g_1,
    sqrt(v_hat) / eps (Adam state) and update; per followed tensor its change since init after k updates."""
    params, tensors = case.params, case.tensors
    torch.manual_seed(seed)
    model = GraphModel(case.graph, d, rules, Shape(case.base, _Ones({**case.ratios, "width": float(r)}), case.depth))
    opt_t = EngineOptimizer(param_groups(model, lr, eps, optimizer=opt), betas=(0.9, 0.99), momentum=0.95)
    keys = {p: [k for k in model.params if k.rsplit("__", 1)[0] == p] for p in params}
    group = {id(q): g for g in opt_t.param_groups for q in g["params"]}
    tokens, targets = data(*case.data)
    out = {f"{q}:{p}": [] for p in params for q in ("g", "dg", "ratio", "u")}
    out.update({f"change:{t}": [] for t in tensors})
    first, init = {}, None
    for k in range(1, steps + 1):
        logits, rec = model(tokens, record=True)
        if init is None:
            init = {t: [x.detach().clone() for x in rec[t]] for t in tensors}
        opt_t.zero_grad()
        loss = loss_fn(logits, targets) if len(logits) == 1 else sum(
            _objective(t, y, targets, targets.shape[0]) for t, y in zip(case.graph.loss_inputs, logits))
        loss.backward()
        before = {key: q.detach().clone() for key, q in model.params.items()}
        opt_t.step()
        for p, ks in keys.items():
            g = torch.cat([model.params[key].grad.flatten() for key in ks])
            first.setdefault(p, g)
            state = [opt_t.state[model.params[key]] for key in ks]
            ratio = (torch.cat([(s["v"] / (1 - 0.99 ** k)).sqrt().flatten() / group[id(model.params[key])]["eps"]
                                for s, key in zip(state, ks)]) if all("v" in s for s in state) else None)
            out[f"g:{p}"].append(rms(g))
            out[f"dg:{p}"].append(rms(g - first[p]))
            out[f"ratio:{p}"].append(float("nan") if ratio is None else rms(ratio))
            out[f"u:{p}"].append(rms(torch.cat([(model.params[key] - before[key]).flatten() for key in ks])))
        if tensors:
            _, rec = model(tokens, record=True)
            for t in tensors:
                out[f"change:{t}"].append(rms(torch.cat([(x - x0).flatten() for x, x0 in zip(rec[t], init[t])])))
    return out


def slopes(rs, ys):
    full = [np.polyfit(np.log(rs), np.log(ys[:, s]), 1)[0] for s in range(ys.shape[1])]
    tail = [np.polyfit(np.log(rs[-3:]), np.log(ys[-3:, s]), 1)[0] for s in range(ys.shape[1])]
    return (float(np.mean(full)), float(np.std(full))), (float(np.mean(tail)), float(np.std(tail)))


def _tail_slope(runs, rs, key, step):
    ys = np.array([[sample[key][step - 1] for sample in runs[r]] for r in rs])
    return slopes(rs, ys)[1][0]


def registered_checks(case_name, case, runs, rs, steps):
    """Evaluate the registered single-configuration criteria available in this run."""
    checks = []
    for prediction, criterion in REGISTERED.items():
        if criterion["case"] != case_name:
            continue
        expected = criterion.get("expected_failure", False)
        if criterion.get("comparison"):
            checks.append((prediction, False, expected, "FAIL: registered comparison run was not supplied"))
            continue
        if "step" in criterion:
            step = criterion["step"]
            if steps < step:
                checks.append((prediction, False, expected, f"needs step {step}"))
                continue
            observed = _tail_slope(runs, rs, criterion["key"], step)
            passed = abs(observed - criterion["target"]) <= criterion["tol"]
            detail = f"tail slope {observed:+.2f}; target {criterion['target']:+.2f} +- {criterion['tol']:.2f}"
        elif "steps" in criterion:
            lo, hi = criterion["steps"]
            if steps < hi:
                checks.append((prediction, False, expected, f"needs steps through {hi}"))
                continue
            observed = [_tail_slope(runs, rs, criterion["key"], step) for step in range(lo, hi + 1)]
            passed = all(abs(x - criterion["target"]) <= criterion["tol"] for x in observed)
            detail = (f"tail slopes {min(observed):+.2f}..{max(observed):+.2f}; "
                      f"target {criterion['target']:+.2f} +- {criterion['tol']:.2f}")
        elif criterion["kind"] == "built_gain":
            if steps < 4:
                checks.append((prediction, False, expected, "needs steps through 4"))
                continue
            names = [name for name in case.params
                     if name.endswith("base_pre") or name == "collapse.base"]
            gains = [_tail_slope(runs, rs, f"dg:{name}", step) - _tail_slope(runs, rs, f"g:{name}", 1)
                     for name in names for step in range(2, 5)]
            observed = min(gains)
            passed = observed >= criterion["minimum"]
            detail = f"minimum built-minus-retained slope {observed:+.2f}; minimum {criterion['minimum']:+.2f}"
        else:
            if steps < 3:
                checks.append((prediction, False, expected, "needs steps through 3"))
                continue
            names = [name for name in case.params
                     if name.endswith("base_pre") or name == "collapse.base"]
            values = []
            for name in names:
                samples = [sample for sample in runs[rs[-1]]]
                values.append(float(np.mean([sample[f"dg:{name}"][2] / sample[f"dg:{name}"][1]
                                             for sample in samples])))
            passed = all(abs(x - criterion["target"]) <= criterion["tol"] for x in values)
            detail = (f"ratios {', '.join(f'{x:.2f}' for x in values)}; "
                      f"target {criterion['target']:.2f} +- {criterion['tol']:.2f}")
        checks.append((prediction, passed, expected, detail))
    return checks


def _running_max(steps):
    """The width exponent of sqrt(v_hat): the running max of the gradient's (None before the onset)."""
    out, peak = [], None
    for s in steps:
        if s.grad is not None:
            peak = width_exp(s.grad) if peak is None else max(peak, width_exp(s.grad))
        out.append(peak)
    return out


def engine_columns(d, rules, report, params):
    """Per parameter: the predicted stored update exponent at each step and (G_k - E) for sqrt(v_hat) / eps."""
    out = {}
    for p in params:
        m = width_exp(rules[p].multiplier)
        out[p] = {"update": [None if (u := report.update(p, k)) is None else float(width_exp(u) - m)
                             for k in range(1, len(report.steps[p]) + 1)],
                  "ratio": [None if s.grad is None else float(peak - width_exp(report.training[p]))
                            for s, peak in zip(report.steps[p], _running_max(report.steps[p]))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--opt", choices=list(OPTS), default="adam")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=1.0)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    float64_inputs()
    case, opt = CASES[args.case](), OPTS[args.opt]
    d = derive_for(case.graph, opt)
    rules = parameterize(d, opt) if case.gauge is None else parameterize(d, opt, case.gauge)
    report = damping(d, opt, args.steps)
    print(report)
    engine = engine_columns(d, rules, report, case.params)
    rs = np.array(args.ratios)
    runs = {r: [run(case, d, rules, opt, r, args.seed0 + s, args.steps, args.lr, args.eps) for s in range(args.seeds)]
            for r in rs}
    tag = f"{args.case}_{args.opt}_lr{args.lr:g}_eps{args.eps:g}_k{args.steps}_s{args.seed0}"
    os.makedirs("results", exist_ok=True)
    with open(f"results/damping_regime_{tag}.json", "w") as f:
        json.dump({"ratios": rs.tolist(), "runs": {str(r): v for r, v in runs.items()}, "engine": engine,
                   "registered": REGISTERED}, f)
    print(f"\n== {tag}: slope all widths | tail (3 largest), mean +- sd over {args.seeds} seeds")
    for key in runs[rs[0]][0]:
        q, name = key.split(":")
        for k in range(args.steps):
            if q == "dg" and k == 0:
                continue
            ys = np.array([[run_[key][k] for run_ in runs[r]] for r in rs])
            if not np.all(np.isfinite(ys)) or np.any(ys <= 0):
                continue
            (a, sa), (b, sb) = slopes(rs, ys)
            col = engine.get(name, {}).get({"u": "update", "ratio": "ratio"}.get(q, ""), None)
            pred = "" if col is None or col[k] is None else f"   engine {col[k]:+.2f}"
            print(f"  {key:16s} step {k + 1:2d}  {ys.mean(1)[-1]:10.3g}  {a:+.2f} +- {sa:.2f} | {b:+.2f} +- {sb:.2f}{pred}",
                  flush=True)
    print("\n== registered predictions")
    if args.opt != "adam" or args.lr != 0.02 or args.eps != 1.0:
        print("  FAIL: registered single-run criteria require Adam, lr=0.02, eps=1")
    else:
        for prediction, passed, expected, detail in registered_checks(args.case, case, runs, rs, args.steps):
            status = "PASS" if passed else "FAIL"
            qualifier = (" (EXPECTED FAILURE)" if expected and passed is False
                         else " (UNEXPECTED PASS)" if expected and passed else "")
            print(f"  {status}{qualifier} {prediction}: {detail}")


if __name__ == "__main__":
    main()
