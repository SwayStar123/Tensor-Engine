"""Damped first steps under engine-scaled damping: the engine's per-step regime (`tensor_engine.damping`) on the shipped path.

Theory (`damping` module docstring, findings 2026-10-12): a parameter whose init gradient is a retained lower-order term
(exponent G0 below the training scale E that eps / SGD's lr track) takes a step smaller by n^-(E - G0) wherever its
update is linear in the gradient; one step of the rest builds the training-scale term, first order in the accumulated
change (exponent E from step 2, growing like (k - 1) lr), so at finite width the two terms cross at
n^(E - G0) (k - 1) lr ~ const. With base eps 1 every Adam parameter's sqrt(v) sits far below eps (linear regime);
with base eps 1e-6 the retained gradient is sign-normalised (no damping at any reachable width). Muon is linear below
its ||G|| + eps damping too, but Newton-Schulz multiplies small singular values by a^5 = 3.4445^5 ~ 488 first.

Pre-registered (committed before any run of this script; an exploratory probe at r <= 64, 3 seeds, Adam lr 0.02 on
case `attention` informed P1.2, which is therefore checked at new seeds and r = 128, 256). Slopes are log-log against
the width ratio r, mean +- sd over seeds; "tail": the three largest widths. ``engine`` columns come from `damping`.

  attention (tests.tp_models.attention_graph(scale_heads=False), PR #6's setup; Adam lr 0.02, eps 1):
    P1.1 W_q / W_k step-1 update slope = engine (mu - deficit - multiplier: -3/2); sqrt(v_hat)/eps slope -1/2;
         nulls (W_v, unembed): update slope = their derived size, sqrt(v_hat)/eps slope 0.
    P1.2 built term: tail slope of rms(g_k - g_1) for W_q = E (stored: -1) +- 0.15 at k = 2 .. 10; rms(g_k - g_1) / (k - 1)
         within 25% of its k = 2 value for k <= 10 at the largest width.
    P1.3 first order in lr: rms(g_2 - g_1) at lr 0.1 over lr 0.02 = 5 +- 1 (W_q, largest width).
    P1.4 scores' change: step-1 slope -1/2 +- 0.1 (theory; the engine's change rules say 0, see findings); the
         cumulative change's tail slope rises with k: slope(k = 40) - slope(k = 4) >= 0.1 at lr 0.02.
    P1.5 base eps 1e-6: W_q step-1 update at its derived size (slope -1 +- 0.1); scores' step-1 change slope 0 +- 0.1.
    P1.6 Muon, base eps 1: scores' step-1 change slope 0 +- 0.15 (Newton-Schulz's gain); base eps 1e4: W_q's step-1
         update falls by n^-1/2 against base eps 1 (slope difference -1/2 +- 0.1).
  qk_norm (tests.models.deep_transformer(tied=True), the tied-head check's setup; Adam lr 0.02, eps 1):
    P2.1 q_norm / k_norm step-1 update slope = engine (-1/2); sqrt(v_hat)/eps slope -1/2; null (ln_attn) 0, 0.
    P2.2 built term: tail slope of rms(g_k - g_1) for k_norm = E (0) +- 0.15 at k = 2 .. 10.
    P2.3 base eps 1e-6: k_norm's step-1 update slope 0 +- 0.1.
    P2.4 the untied deep_transformer gives P2.1 too (not specific to tying).
  deepseek_v4 (PR #5's damped mHC recovery; run on PR #5's head with this module applied, whose copies analysis gives the
  gates' retained orders; muP gauge, Adam lr 0.02, eps 1, 16 positions, widths x1 - x8, depth 2 per stack). Engine:
  base_pre retained n^-1, collapse.base n^-1, base_res n^-3/2, all at training scale n^0 (L^-1 / L^-2), recovered in
  exponent from step 2; the null wq_a undamped. Pre-registered (step k uses the gradient after k - 1 updates):
    P3.1 slope(rms(g_k - g_1)) - slope(rms(g_1)) >= +0.5 for base_pre and collapse.base at k = 2 .. 4 (the built term
         is at the training scale; the retained one is not); for the null wq_a it is 0 +- 0.25.
    P3.2 first order for the read gates: rms(g_3 - g_1) / rms(g_2 - g_1) = 2 +- 0.5 for base_pre and collapse.base
         (largest width); base_res's Sinkhorn gate is second order in the copies' deviation, so its built term is not
         first order in the steps: its ratio exceeds base_pre's (BUILT_FIRST_ORDER does not cover it).
    P3.3 the recovery grows with lr: the step-3 gradient slope of base_pre at lr 0.1 is closer to its training scale
         (0) than at lr 0.02.

    python -m experiments.damping_regime --case attention [--ratios 1 2 4 8 16 32 64 128 256] [--seeds 3] [--steps 10]
"""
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
    """(mean, sd) over seeds of the all-width and tail log-log slopes; ys: widths x seeds."""
    full = [np.polyfit(np.log(rs), np.log(ys[:, s]), 1)[0] for s in range(ys.shape[1])]
    tail = [np.polyfit(np.log(rs[-3:]), np.log(ys[-3:, s]), 1)[0] for s in range(ys.shape[1])]
    return (float(np.mean(full)), float(np.std(full))), (float(np.mean(tail)), float(np.std(tail)))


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
        json.dump({"ratios": rs.tolist(), "runs": {str(r): v for r, v in runs.items()}, "engine": engine}, f)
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


if __name__ == "__main__":
    main()
