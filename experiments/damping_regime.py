"""Measure finite-width damping for attention, qk-norm, and the V4 replica."""
from __future__ import annotations

import argparse
import json
import math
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
from experiments._context import default_dtype
from experiments.damping_observation import DampingObserver, observable_damping
from experiments.preregistration import analysis_label
from tensor_engine.model_zoo.models import deep_transformer
from tests.tp_models import attention_graph

TF = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
OPTS = {"adam": ADAM, "muon": MUON}
NOT_EVALUATED = "NOT_EVALUATED"

REGISTERED = {
    "statistic": "sqrt(mean(v_hat)) / eps",
    "boundary": 1.0,
    "below": "epsilon",
    "above": "gradient",
    "equal": "boundary",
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
    from experiments.models.frontier import REPLICAS
    from experiments.tp_frontier_check import traced
    t = traced(model)
    hc = [n for n in t.graph.params if n.startswith("blocks.0.csa.hc.base_")]
    return Case(t.graph, {n: t.base_sizes[n] for n in t.graph.dims}, {s: 1 for s in roles.blocks(t.graph)},
                (*hc, "collapse.base", "blocks.0.csa.body.wq_a.weight"), ratios={a: 2.0 for a in set(t.stacks.values())},
                data=(256, 1, REPLICAS[model].seq), gauge=PRESETS["mup"].gauge)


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


def innovation_ratio(gradient, retained) -> float | None:
    """RMS fraction orthogonal to the retained gradient; zero under the proportional-history null."""
    gradient, retained = gradient.flatten(), retained.flatten()
    if gradient.shape != retained.shape or gradient.dtype != retained.dtype or gradient.device != retained.device:
        raise ValueError("innovation ratio needs matching gradient and retained tensors")
    energy = retained.square().sum()
    if energy.item() == 0:
        return None
    innovation = gradient - gradient.dot(retained) / energy * retained
    norm = gradient.norm()
    if norm.item() == 0:
        return None
    return (innovation.norm() / norm).item()


def innovation_threshold(retained) -> float:
    """Calibrate the orthogonal fraction on proportional copies at the observed dtype and shape."""
    null = max(innovation_ratio(scale * retained, retained) for scale in (0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 10.0))
    threshold = torch.tensor(null, dtype=retained.dtype, device=retained.device)
    infinity = torch.full_like(threshold, math.inf)
    for _ in range(8):
        threshold = torch.nextafter(threshold, infinity)
    return threshold.item()


def calibrated_innovation(gradient, retained):
    ratio = innovation_ratio(gradient, retained)
    if ratio is None:
        return None, None, NOT_EVALUATED
    threshold = innovation_threshold(retained)
    return ratio, threshold, ratio > threshold


def run(case, d, rules, opt, r, seed, steps, lr, eps):
    """Per step k = 1 .. steps: per followed parameter (summed over layers by RMS) its stored gradient g_k, g_k - g_1,
    sqrt(v_hat) / eps (Adam state) and update; per followed tensor its change since init after k updates."""
    params, tensors = case.params, case.tensors
    torch.manual_seed(seed)
    model = GraphModel(case.graph, d, rules, Shape(case.base, _Ones({**case.ratios, "width": float(r)}), case.depth))
    opt_t = EngineOptimizer(param_groups(model, lr, eps, optimizer=opt), betas=(0.9, 0.99), momentum=0.95)
    observable_groups = {id(group) for group in opt_t.param_groups if observable_damping(group["transform"])}
    observer = DampingObserver(observable_groups) if observable_groups else None
    if observer is not None:
        opt_t.register_step_post_hook(observer)
    keys = {p: [k for k in model.params if k.rsplit("__", 1)[0] == p] for p in params}
    group = {id(q): g for g in opt_t.param_groups for q in g["params"]}
    ratio_params = {p for p, ks in keys.items() if all(id(group[id(model.params[key])]) in observable_groups
                                                       for key in ks)}
    tokens, targets = data(*case.data)
    metrics = ["g", "dg", "innovation", "innovation_threshold", "innovation_detected", "u"]
    out = {f"{q}:{p}": [] for p in params for q in metrics}
    out.update({f"ratio:{p}": [] for p in ratio_params})
    if observer is not None:
        out.update({f"group_ratio:{group['name']}": [] for group in opt_t.param_groups
                    if id(group) in observable_groups})
        out.update({f"group_regime:{group['name']}": [] for group in opt_t.param_groups
                    if id(group) in observable_groups})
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
        if observer is not None:
            for parameter_group in opt_t.param_groups:
                if id(parameter_group) not in observable_groups:
                    continue
                observed = observer.latest[id(parameter_group)]
                name = parameter_group["name"]
                ratio = observed.ratio
                out[f"group_ratio:{name}"].append(ratio)
                out[f"group_regime:{name}"].append(
                    observed.status if observed.status != "observed" else
                    "epsilon" if ratio < 1 else "gradient" if ratio > 1 else "boundary")
        for p, ks in keys.items():
            g = torch.cat([model.params[key].grad.flatten() for key in ks])
            first.setdefault(p, g)
            if p in ratio_params:
                parameter_groups = {id(group[id(model.params[key])]): group[id(model.params[key])] for key in ks}
                observed = [observer.latest[group_id] for group_id in parameter_groups]
                active = [value for value in observed if value.status == "observed"]
                entries = sum(value.entries for value in active)
                ratio = math.sqrt(sum(value.ratio ** 2 * value.entries for value in active) / entries) if entries else None
                out[f"ratio:{p}"].append(float("nan") if ratio is None else ratio)
            innovation, threshold, detected = calibrated_innovation(g, first[p])
            out[f"g:{p}"].append(rms(g))
            out[f"dg:{p}"].append(rms(g - first[p]))
            out[f"innovation:{p}"].append(innovation)
            out[f"innovation_threshold:{p}"].append(threshold)
            out[f"innovation_detected:{p}"].append(detected)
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


def _configuration_runs(case, d, rules, rs, seeds, seed0, steps, opt_name, lr, eps):
    opt = OPTS[opt_name]
    return {r: [run(case, d, rules, opt, r, seed0 + seed, steps, lr, eps) for seed in range(seeds)]
            for r in rs}


REGISTERED_CONFIGURATION = {
    "optimizer": "adam",
    "lr": 0.02,
    "eps": 1.0,
    "ratios": [1, 2, 4, 8, 16, 32, 64],
    "seeds": 10,
    "seed0": 0,
    "steps": 10,
}
REGISTERED_CASES = ("attention", "qk_norm", "qk_norm_untied")


def _running_max(steps):
    out, peak = [], None
    for s in steps:
        if s.grad is not None:
            peak = width_exp(s.grad) if peak is None else max(peak, width_exp(s.grad))
        out.append(peak)
    return out


def engine_columns(d, rules, report, params):
    out = {}
    for p in params:
        m = width_exp(rules[p].multiplier)
        out[p] = {"update": [None if (u := report.update(p, k)) is None else float(width_exp(u.value) - m)
                             for k in range(1, len(report.steps[p]) + 1)],
                  "ratio": [None if s.grad is None else float(peak - width_exp(report.training[p]))
                            for s, peak in zip(report.steps[p], _running_max(report.steps[p]))]}
    return out


@default_dtype(torch.float64)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--opt", choices=list(OPTS), default="adam")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=1.0)
    args = ap.parse_args(argv)
    configuration = {"case": args.case, "optimizer": args.opt, "lr": args.lr, "eps": args.eps,
                     "ratios": args.ratios, "seeds": args.seeds, "seed0": args.seed0, "steps": args.steps}
    expected = {"case": args.case, **REGISTERED_CONFIGURATION}
    analysis = analysis_label(configuration, expected) if args.case in REGISTERED_CASES else "exploratory"
    registered = analysis == "registered"
    case, opt = CASES[args.case](), OPTS[args.opt]
    d = derive_for(case.graph, opt)
    rules = parameterize(d, opt) if case.gauge is None else parameterize(d, opt, case.gauge)
    report = damping(d, opt, args.steps)
    print(report)
    engine = engine_columns(d, rules, report, case.params)
    rs = np.array(args.ratios)
    runs = _configuration_runs(
        case, d, rules, rs, args.seeds, args.seed0, args.steps, args.opt, args.lr, args.eps)
    tag = f"{args.case}_{args.opt}_lr{args.lr:g}_eps{args.eps:g}_k{args.steps}_s{args.seed0}"
    os.makedirs("results", exist_ok=True)
    with open(f"results/damping_regime_{tag}.json", "w") as f:
        json.dump({"analysis": analysis, "configuration": configuration, "ratios": rs.tolist(),
                   "runs": {str(r): v for r, v in runs.items()}, "engine": engine,
                   "registered": REGISTERED if registered else {}}, f)
    print(f"\n== {tag}: slope all widths | tail (3 largest), mean +- sd over {args.seeds} seeds")
    for key in runs[rs[0]][0]:
        q, name = key.split(":")
        if q in ("group_regime", "innovation_detected"):
            continue
        for k in range(args.steps):
            if q == "dg" and k == 0:
                continue
            values = [[run_[key][k] for run_ in runs[r]] for r in rs]
            if any(value is None for row in values for value in row):
                continue
            ys = np.array(values)
            if not np.all(np.isfinite(ys)) or np.any(ys <= 0):
                continue
            (a, sa), (b, sb) = slopes(rs, ys)
            col = engine.get(name, {}).get({"u": "update", "ratio": "ratio"}.get(q, ""), None)
            pred = "" if col is None or col[k] is None else f"   engine {col[k]:+.2f}"
            print(f"  {key:16s} step {k + 1:2d}  {ys.mean(1)[-1]:10.3g}  {a:+.2f} +- {sa:.2f} | {b:+.2f} +- {sb:.2f}{pred}",
                  flush=True)
    if registered:
        print("\n== registered configuration; regime classifications saved")
    else:
        print("\n== exploratory configuration; registered classifications not evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
