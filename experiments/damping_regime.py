"""Measure finite-width damping predictions for attention, qk-norm, and the V4 replica.
Registered criteria and outcomes live in the dated findings entry."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.step_damping import damping
from tensor_engine.tp.compare import width_exp
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import mean_loss
from experiments._context import default_dtype
from tensor_engine.model_zoo.models import deep_transformer
from tests.tp_models import attention_graph

TF = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
OPTS = {"adam": ADAM, "muon": MUON}
PASS = "PASS"
FAIL = "FAIL"
NOT_EVALUATED = "NOT_EVALUATED"

# These post-hoc criteria reproduce the descriptive measurements in the findings log; a "step" criterion without a
# target takes the engine's own update order (`engine_columns`).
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
    "P2.1": {"case": "qk_norm", "key": "u:k_norm", "step": 1, "tol": 0.1},
    "P2.2": {"case": "qk_norm", "key": "dg:k_norm", "steps": (2, 10), "target": 0.0, "tol": 0.15,
              "expected_failure": True},
    "P2.3": {"case": "qk_norm", "kind": "small_eps", "eps": 1e-6, "target": 0.0, "tol": 0.1,
              "comparison": True},
    "P2.4": {"case": "qk_norm_untied", "key": "u:k_norm", "step": 1, "tol": 0.1},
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
    buffers: dict = field(default_factory=dict)      # the module buffers the graph loads (`loaded_buffers`)


def replica(model: str) -> Case:
    from tensor_engine import roles
    from tensor_engine.geometry import PRESETS
    from experiments.models.frontier import REPLICAS, loaded_buffers
    from experiments.tp_frontier_check import traced
    t, rep = traced(model), REPLICAS[model]
    net = rep.build(**{axis: values[0] for axis, values in rep.trace_axes.items()})
    hc = [n for n in t.graph.params if n.startswith("blocks.0.csa.hc.base_")]
    return Case(t.graph, {n: t.base_sizes[n] for n in t.graph.dims}, {s: 1 for s in roles.blocks(t.graph)},
                (*hc, "collapse.base", "blocks.0.csa.body.wq_a.weight"), ratios={a: 2.0 for a in set(t.stacks.values())},
                data=(256, 1, rep.seq), gauge=PRESETS["mup"].gauge, buffers=loaded_buffers(t, net))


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


class _DampingModel(GraphModel):
    def __init__(self, case, d, rules, shape):
        super().__init__(case.graph, d, rules, shape)
        self.followed_tensors = frozenset(case.tensors)

    def _run(self, op, values, layer, recorded):
        if recorded is not None and op.output.name not in self.followed_tensors:
            recorded = None
        super()._run(op, values, layer, recorded)


def run(case, d, rules, opt, r, seed, steps, lr, eps):
    """Per step k = 1 .. steps: per followed parameter (summed over layers by RMS) its stored gradient g_k, g_k - g_1,
    sqrt(v_hat) / eps (Adam state) and update; per followed tensor its change since init after k updates."""
    params, tensors = case.params, case.tensors
    torch.manual_seed(seed)
    shape = Shape(case.base, AxisRatios({**case.ratios, "width": float(r)}), case.depth)
    model = _DampingModel(case, d, rules, shape)
    for (name, _), storage in model._fixed_buffer_names.items():
        setattr(model, storage, case.buffers[name][0].clone())
    # a measurement: its widths may lie past a crossover the rules leave undetermined (`_measuring_param_groups`)
    opt_t = EngineOptimizer(_measuring_param_groups(model, lr, eps, optimizer=opt, base_betas=(0.9, 0.99)),
                            momentum=0.95)
    keys = {p: [k for k in model.params if k.rsplit("__", 1)[0] == p] for p in params}
    group = {id(q): g for g in opt_t.param_groups for q in g["params"]}
    tokens, targets = data(*case.data)
    out = {f"{q}:{p}": [] for p in params for q in ("g", "dg", "ratio", "u")}
    out.update({f"change:{t}": [] for t in tensors})
    first, init = {}, {}
    for k in range(1, steps + 1):
        logits, rec = model(tokens, record=k == 1 and bool(tensors))
        if k == 1:
            init = {t: [x.clone() for x in rec[t]] for t in tensors}
        del rec
        opt_t.zero_grad()
        mean_loss(case.graph, logits, targets, targets.shape[0]).backward()
        del logits
        before = {key: model.params[key].detach().clone() for ks in keys.values() for key in ks}
        opt_t.step()
        with torch.no_grad():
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
            del before
            if tensors:
                logits, rec = model(tokens, record=True)
                del logits
                for t in tensors:
                    out[f"change:{t}"].append(rms(torch.cat([(x - x0).flatten() for x, x0 in zip(rec[t], init[t])])))
                del rec
    return out


def slopes(rs, ys):
    full = [np.polyfit(np.log(rs), np.log(ys[:, s]), 1)[0] for s in range(ys.shape[1])]
    tail = [np.polyfit(np.log(rs[-3:]), np.log(ys[-3:, s]), 1)[0] for s in range(ys.shape[1])]
    return (float(np.mean(full)), float(np.std(full))), (float(np.mean(tail)), float(np.std(tail)))


def _tail_slope(runs, rs, key, step):
    ys = np.array([[sample[key][step - 1] for sample in runs[r]] for r in rs])
    return slopes(rs, ys)[1][0]


def _configuration_runs(case, d, rules, rs, seeds, seed0, steps, opt_name, lr, eps):
    opt = OPTS[opt_name]
    return {r: [run(case, d, rules, opt, r, seed0 + seed, steps, lr, eps) for seed in range(seeds)]
            for r in rs}


def _comparison_configurations(case_name):
    configs = {("adam", 0.02, 1.0)}
    for criterion in REGISTERED.values():
        if criterion["case"] != case_name or not criterion.get("comparison"):
            continue
        if criterion["kind"] in ("lr_ratio", "lr_closer_to_zero"):
            configs.update(("adam", lr, 1.0) for lr in criterion["lrs"])
        elif criterion["kind"] == "small_eps":
            configs.add(("adam", 0.02, criterion["eps"]))
        elif criterion["kind"] == "muon_eps":
            configs.update(("muon", 0.02, eps) for eps in criterion["eps"])
    return configs


def _mean_at(runs, r, key, step):
    return float(np.mean([sample[key][step - 1] for sample in runs[r]]))


def registered_checks(case_name, case, configurations, rs, steps, engine=None):
    runs = configurations[("adam", 0.02, 1.0)]
    checks = []
    for prediction, criterion in REGISTERED.items():
        if criterion["case"] != case_name:
            continue
        expected = criterion.get("expected_failure", False)
        kind = criterion.get("kind")
        required_steps = 2 if kind == "lr_ratio" else 3 if kind == "lr_closer_to_zero" else 1
        if steps < required_steps:
            checks.append((prediction, NOT_EVALUATED, expected, f"needs steps through {required_steps}"))
            continue
        if kind == "lr_ratio":
            low, high = criterion["lrs"]
            numerator = _mean_at(configurations[("adam", high, 1.0)], rs[-1], "dg:W_q", 2)
            denominator = _mean_at(configurations[("adam", low, 1.0)], rs[-1], "dg:W_q", 2)
            observed = numerator / denominator
            passed = abs(observed - criterion["target"]) <= criterion["tol"]
            detail = f"built-gradient ratio {observed:.2f}; target {criterion['target']:.2f} +- {criterion['tol']:.2f}"
        elif kind == "small_eps":
            small = configurations[("adam", 0.02, criterion["eps"])]
            if case_name == "attention":
                observed = (_tail_slope(small, rs, "u:W_q", 1), _tail_slope(small, rs, "change:scores", 1))
                targets = criterion["targets"]
            else:
                observed = (_tail_slope(small, rs, "u:k_norm", 1),)
                targets = (criterion["target"],)
            passed = all(abs(value - target) <= criterion["tol"] for value, target in zip(observed, targets))
            detail = f"tail slopes {', '.join(f'{x:+.2f}' for x in observed)}; targets {targets}"
        elif kind == "muon_eps":
            low, high = criterion["eps"]
            low_runs = configurations[("muon", 0.02, low)]
            high_runs = configurations[("muon", 0.02, high)]
            score = _tail_slope(low_runs, rs, "change:scores", 1)
            ratios = np.array([[_mean_at(high_runs, r, "u:W_q", 1) /
                                _mean_at(low_runs, r, "u:W_q", 1)] for r in rs])
            ratio_slope = slopes(rs, ratios)[1][0]
            observed = (score, ratio_slope)
            passed = all(abs(value - target) <= tol for value, target, tol in
                         zip(observed, criterion["targets"], criterion["tol"]))
            detail = f"score slope {score:+.2f}; high/low-eps update slope {ratio_slope:+.2f}"
        elif kind == "lr_closer_to_zero":
            low, high = criterion["lrs"]
            names = [name for name in case.params if name.endswith("base_pre") or name == "collapse.base"]
            low_slopes = [_tail_slope(configurations[("adam", low, 1.0)], rs, f"dg:{name}", 3)
                          for name in names]
            high_slopes = [_tail_slope(configurations[("adam", high, 1.0)], rs, f"dg:{name}", 3)
                           for name in names]
            passed = all(abs(high_value) < abs(low_value)
                         for low_value, high_value in zip(low_slopes, high_slopes))
            observed = (*low_slopes, *high_slopes)
            detail = (f"lr {low:g} slopes {low_slopes}; lr {high:g} slopes {high_slopes}; "
                      "every high-lr slope must be closer to zero")
        elif "step" in criterion:
            step = criterion["step"]
            if steps < step:
                checks.append((prediction, NOT_EVALUATED, expected, f"needs step {step}"))
                continue
            observed = _tail_slope(runs, rs, criterion["key"], step)
            target = (criterion["target"] if "target" in criterion    # `get` would read ``engine`` eagerly
                      else engine[criterion["key"].split(":", 1)[1]]["update"][step - 1])
            passed = abs(observed - target) <= criterion["tol"]
            detail = f"tail slope {observed:+.2f}; target {target:+.2f} +- {criterion['tol']:.2f}"
        elif "steps" in criterion:
            lo, hi = criterion["steps"]
            if steps < hi:
                checks.append((prediction, NOT_EVALUATED, expected, f"needs steps through {hi}"))
                continue
            observed = [_tail_slope(runs, rs, criterion["key"], step) for step in range(lo, hi + 1)]
            passed = all(abs(x - criterion["target"]) <= criterion["tol"] for x in observed)
            detail = (f"tail slopes {min(observed):+.2f}..{max(observed):+.2f}; "
                      f"target {criterion['target']:+.2f} +- {criterion['tol']:.2f}")
        elif criterion["kind"] == "built_gain":
            if steps < 4:
                checks.append((prediction, NOT_EVALUATED, expected, "needs steps through 4"))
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
                checks.append((prediction, NOT_EVALUATED, expected, "needs steps through 3"))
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
            observed = values
        finite = np.asarray(observed, dtype=float)
        outcome = PASS if passed else FAIL
        if not np.all(np.isfinite(finite)):
            outcome = NOT_EVALUATED
            detail = f"non-finite statistic: {detail}"
        checks.append((prediction, outcome, expected, detail))
    return checks


def _has_unexpected(checks):
    return any(outcome == NOT_EVALUATED or (outcome == PASS) == expected
               for _, outcome, expected, _ in checks)


def _running_max(steps):
    from tensor_engine.solve import Estimate

    out, peak = [], None
    for s in steps:
        peak = Estimate.extreme((peak, s.grad))
        out.append(peak)
    return out


def engine_columns(d, rules, report, params):
    out = {}
    for p in params:
        m = width_exp(rules[p].multiplier)
        training = report.training[p]
        out[p] = {"update": [None if (u := report.update(p, k)) is None or u.status != "exact"
                             else float(width_exp(u.value) - m)
                             for k in range(1, len(report.steps[p]) + 1)],
                  "ratio": [None if s.grad is None or peak is None or peak.status != "exact"
                            or training.status != "exact" else float(width_exp(peak.value) - width_exp(training.value))
                            for s, peak in zip(report.steps[p], _running_max(report.steps[p]))]}
    return out


@default_dtype(torch.float64)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--opt", choices=list(OPTS), default="adam")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=1.0)
    args = ap.parse_args(argv)
    if args.opt != "adam" or args.lr != 0.02 or args.eps != 1.0:
        print("FAIL: registered criteria require Adam, lr=0.02, eps=1", file=sys.stderr)
        return 2
    case, opt = CASES[args.case](), OPTS[args.opt]
    d = derive_for(case.graph, opt)
    rules = parameterize(d, opt) if case.gauge is None else parameterize(d, opt, case.gauge)
    report = damping(d, opt, args.steps)
    print(report)
    engine = engine_columns(d, rules, report, case.params)
    rs = np.array(args.ratios)
    configurations = {}
    derived = {args.opt: (d, rules)}
    for opt_name, lr, eps in sorted(_comparison_configurations(args.case)):
        if opt_name not in derived:
            comparison_opt = OPTS[opt_name]
            comparison_d = derive_for(case.graph, comparison_opt)
            comparison_rules = (parameterize(comparison_d, comparison_opt) if case.gauge is None else
                                parameterize(comparison_d, comparison_opt, case.gauge))
            derived[opt_name] = comparison_d, comparison_rules
        comparison_d, comparison_rules = derived[opt_name]
        configurations[(opt_name, lr, eps)] = _configuration_runs(
            case, comparison_d, comparison_rules, rs, args.seeds, args.seed0, args.steps, opt_name, lr, eps)
    runs = configurations[("adam", 0.02, 1.0)]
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
    checks = registered_checks(args.case, case, configurations, rs, args.steps, engine)
    for prediction, outcome, expected, detail in checks:
        status = ("EXPECTED-FAIL" if expected and outcome == FAIL else
                  "UNEXPECTED-PASS" if expected and outcome == PASS else outcome)
        print(f"  {status} {prediction}: {detail}")
    return int(_has_unexpected(checks))


if __name__ == "__main__":
    raise SystemExit(main())
