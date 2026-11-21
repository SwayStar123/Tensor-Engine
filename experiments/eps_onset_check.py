"""Executed first steps against the engine's eps sizing: does a damped step's eps share grow with width?

For every damped parameter and each of the first K optimizer steps (the shipped path: `GraphModel`, `parameterize`,
`param_groups`, `EngineOptimizer`) it reads, off the optimizer's own state, the ratio eps / Q of the eps to the
quantity it is added to (Adam: RMS of sqrt(V_hat); Muon: ||M||_F; Shampoo: the L statistic its roots were built
from, as its mean nonzero eigenvalue tr(L) / rank(L), the flat-spectrum eigenvalue the rule reads: its largest is a
spike, n^0.4..0.9 above the rest at step 1), and fits its log-log slope in width. The engine's prediction for step k is the rule's eps
exponent minus the largest damped-quantity exponent of the gradients steps 1..k read (`onset.orders`, undamped; the
damped quantity's exponent from the optimizer's own `eps` rule), so a stated eps-damped onset predicts a positive
slope and eps sized at the smallest gradient order a slope <= 0; none past a rank crossing (`RankCrossing`) inside
the measured widths, where the rule's rank exponent no longer holds. Run once per engine checkout, then compare:

    python -m experiments.eps_onset_check run results/eps_onset/new.json
    python -m experiments.eps_onset_check report results/eps_onset/old.json results/eps_onset/new.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SHAMPOO, DerivationError, MultiplierFree, derive_for, parameterize
from tensor_engine.calculus import Elementwise, Kronecker, Orthogonal
from tensor_engine.model_zoo import models as M
from tensor_engine.onset import orders
from tensor_engine.sde import resolve_eps
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _classes, _inputs, mean_loss, _ratios, at_measurement
from tests.test_delta_mixers_gate import BASE as KDA_BASE, mixer

RAY = {"width": Fraction(1)}
ZOO_BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
MLP_BASE = {"in": 16, "hidden": 16, "out": 8}
STACK = {"stream": 2}
# name -> (graph, base sizes, base depth, batch, seq, optimizers)
CASES = {
    "kda": (lambda: mixer(True), KDA_BASE, {}, 8, 16, (ADAM, MUON, SHAMPOO)),
    "gdn": (lambda: mixer(False), KDA_BASE, {}, 8, 16, (ADAM, MUON, SHAMPOO)),
    "deep_transformer": (lambda: M.deep_transformer(qk_norm=False), ZOO_BASE, STACK, 8, 16, (ADAM, MUON, SHAMPOO)),
    "transformer": (lambda: M.transformer(), ZOO_BASE, {}, 8, 16, (ADAM, MUON, SHAMPOO)),
    "mlp2_relu": (lambda: M.mlp(2), MLP_BASE, {}, 8, 4, (ADAM, MUON, SHAMPOO)),
}


def damped_ratio(group, states, batch_state) -> tuple[float, float] | None:
    """(eps / Q, mean eps / (q + eps)) of one group's states after a step; None where the group has no eps."""
    transform, eps = group["transform"], group.get("eps")
    if eps is None or not states:
        return None
    if isinstance(transform, Elementwise):
        if not transform.damped or transform.power != 1:
            return None
        roots = [(s["v"] / (1 - s["v_beta_product"])).double().sqrt() for s in states]
        rms = math.sqrt(float(np.mean([r.pow(2).mean().item() for r in roots])))
        return eps / rms, float(np.mean([(eps / (r + eps)).mean().item() for r in roots]))
    if isinstance(transform, Orthogonal):
        mu = transform._mu(group["betas"])
        norms = [(g + mu * s["m"]).double().norm().item() for s, g in zip(states, batch_state)]
    elif isinstance(transform, Kronecker):     # the roots were built from step 1's statistics (`every`)
        norms = [flat_eigenvalue(torch.linalg.eigvalsh(s["L0"].double())) for s in states]
    else:
        return None
    return eps / float(np.mean(norms)), float(np.mean([eps / (n + eps) for n in norms]))


def flat_eigenvalue(eigenvalues) -> float:
    """tr(L) / rank(L): the mean nonzero eigenvalue (rank counted above roundoff of the largest)."""
    top = eigenvalues.max().item()
    return eigenvalues.clamp(min=0).sum().item() / int((eigenvalues > top * 1e-10).sum())


def crosses(optimizer, r, ratio: float) -> bool:
    """Whether ``r``'s rank reading stops holding along width below ``ratio`` times the base."""
    reading = optimizer.rank_reading(r.param, r.geometry)
    return reading is not None and any(c.axis == "width" and (c.ratio is None or c.ratio < ratio)
                                       for c in reading.crossings)


def predictions(d, optimizer, rules, steps: int, ratio: float) -> dict[str, list[float | None]]:
    """Per damped parameter and step k: the rule's eps exponent minus the largest damped-quantity exponent of the
    undamped gradients of steps 1..k (the last listed order repeats: the recurrence ends at its fixed point), along the
    width ray; none for a parameter whose rank reading crosses within ``ratio`` (`crosses`)."""
    alpha = MultiplierFree().multiplier
    grads = orders(d, optimizer, damping=False).grad
    out = {}
    for name, rule in rules.items():
        ray = {**dict.fromkeys(rule.exposure.scale.axes, 1.0), **dict.fromkeys(RAY, math.inf)}
        try:
            eps = resolve_eps(rule.eps, ray, 1.0, render=lambda known, _: known.at(RAY))
        except DerivationError as error:
            raise DerivationError(f"{name}: {error}") from error
        if eps is None or name not in d.params or crosses(optimizer, d.params[name], ratio):
            continue
        r, row = d.params[name], []
        quantities = []
        for k in range(steps):
            g = grads[min(k, len(grads) - 1)].get(name)    # the recurrence stops at its fixed point
            quantities.append(None if g is None else optimizer.eps(dataclasses.replace(r, eps_gradient=g), alpha(r)))
            known = [q.at(RAY) for q in quantities if q is not None]
            row.append(None if not known else float(eps - max(known)))
        out[name] = row
    return out


def run_case(case: str, optimizer, ratios, seeds: int, steps: int, eps_scale: float, lr: float) -> dict:
    build, base, depth, batch, seq, _ = CASES[case]
    graph = at_measurement(build(), base, depth, batch=batch, seq=seq)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    graph = d.graph
    stated = sorted(n for n, s in d.param_stated.items() if any(a.name == "eps-damped onset" for a in s))
    out = {"rules_eps": {n: str(r.eps) for n, r in rules.items() if r.eps is not None}, "stated": stated,
           "predicted": predictions(d, optimizer, rules, steps, max(ratios)), "measured": {}, "issues": len(d.issues),
           "unresolved": len(d.unresolved)}
    for ratio in ratios:
        per_seed = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(base, _ratios("width", ratio), depth)
            model = GraphModel(graph, d, rules, shape)
            single = len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
            opt = EngineOptimizer(param_groups(model, lr, eps_scale * BASE_EPS / seq, optimizer=optimizer,
                                               base_betas=DEFAULT_BETAS))
            seen: dict[str, list] = {}
            for _ in range(steps):
                inputs = _inputs(graph, shape, batch, seq)
                targets = torch.randint(0, _classes(graph, shape), (batch, seq)) if single else None
                opt.zero_grad()
                logits, _ = model(None, inputs=inputs)
                mean_loss(graph, logits, targets, batch).backward()
                opt.step()
                for group in opt.param_groups:
                    states, grads = group_states(opt, group)
                    read = damped_ratio(group, states, grads)
                    if read is not None:
                        seen.setdefault(group["name"].rsplit("__", 1)[0], []).append(read)
            per_seed.append(seen)
        out["measured"][str(ratio)] = {n: [by_step(s[n], steps) for s in per_seed] for n in per_seed[0]}
    return out


def group_states(opt, group) -> tuple[list, list]:
    """The optimizer's per-matrix states of a group's stepped parameters and each one's gradient (a Shampoo state also
    keeps step 1's statistics, the ones its inverse roots are built from)."""
    states, grads = [], []
    for p in group["params"]:
        if p not in opt.state:
            continue
        members, rows = opt._members(group, p)
        own = opt.state[p].get("members") or [opt.state[p]]
        states += own
        grads += list(p.grad.reshape(members, rows, -1))
    if isinstance(group["transform"], Kronecker):
        for s in states:
            s.setdefault("L0", (s["L"] / (1 - s["stat_beta_product"])).clone())
    return states, grads


def by_step(reads: list, steps: int) -> list:
    """A parameter's reads (step-major, one per layer's group) as [step][ratio, share] averaged over its layers."""
    layers = len(reads) // steps
    return [[float(np.mean([reads[k * layers + j][c] for j in range(layers)])) for c in (0, 1)] for k in range(steps)]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("out")
    run.add_argument("--cases", nargs="*", default=list(CASES))
    run.add_argument("--optimizers", nargs="*", default=["adam", "muon", "shampoo"])
    run.add_argument("--ratios", nargs="*", type=int, default=[1, 2, 4, 8])
    run.add_argument("--seeds", type=int, default=3)
    run.add_argument("--steps", type=int, default=5)
    run.add_argument("--eps-scale", type=float, default=1.0, help="times validate.BASE_EPS / seq")
    run.add_argument("--lr", type=float, default=1e-3, help="base lr; the rules scale it per parameter")
    rep = sub.add_parser("report")
    rep.add_argument("old")
    rep.add_argument("new")
    rep.add_argument("--min-ratio", type=int, default=2, help="fit slopes over widths from this ratio up")
    args = ap.parse_args()
    if args.mode == "run":
        torch.set_num_threads(2)
        results = {}
        for case in args.cases:
            for opt in CASES[case][5]:
                if opt.name in args.optimizers:
                    print(case, opt.name, flush=True)
                    results[f"{case}/{opt.name}"] = run_case(case, opt, args.ratios, args.seeds, args.steps,
                                                             args.eps_scale, args.lr)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ratios": args.ratios, "steps": args.steps, "results": results}))
    else:
        report(json.loads(Path(args.old).read_text()), json.loads(Path(args.new).read_text()), args.min_ratio)


def slopes(run: dict, name: str, step: int, min_ratio: int = 1, column: int = 0) -> np.ndarray:
    """Per seed, the log-log slope in width (over ratios from ``min_ratio``) of a parameter's measured quantity at
    ``step`` (0-based)."""
    run = {**run, "ratios": [r for r in run["ratios"] if r >= min_ratio]}
    x = np.log(np.array(run["ratios"], dtype=float))
    seeds = len(next(iter(run["measured"].values()))[name])
    ys = np.array([[math.log(run["measured"][str(r)][name][s][step][column]) for r in run["ratios"]]
                   for s in range(seeds)])
    return np.array([np.polyfit(x, y, 1)[0] for y in ys])


def report(old: dict, new: dict, min_ratio: int):
    """Per case: the stated parameters' slopes (predicted, measured +- seed std) at step 1 and the last step, their raw
    ratio and share at each width, and the null: every other damped parameter, whose predicted slope is 0 under both."""
    k_last, ratios = old["steps"] - 1, old["ratios"]
    for key in old["results"]:
        ro, rn = old["results"][key], new["results"][key]
        names = [n for n in rn["predicted"] if n in ro["predicted"] and n in ro["measured"][str(ratios[0])]]
        stated = [n for n in names if n in ro["stated"] or n in rn["stated"]]
        print(f"\n== {key}  widths {ratios}, slopes over >= {min_ratio}x  (issues old {ro['issues']}, new {rn['issues']}; stated old "
              f"{ro['stated']}, new {rn['stated']})")

        def fit(res, run, name, k):
            s = slopes({"ratios": run["ratios"], "measured": res["measured"]}, name, k, min_ratio)
            return res["predicted"][name][k], s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0

        print(f"{'param':10} {'k':>2} | {'pred old':>8} {'meas old':>16} | {'pred new':>8} {'meas new':>16}")
        for name in stated:
            for k in (0, k_last):
                (po, mo, so), (pn, mn, sn) = fit(ro, old, name, k), fit(rn, new, name, k)
                print(f"{name:10} {k + 1:>2} | {po:8.2f} {mo:+7.3f} +- {so:.3f} | {pn:8.2f} {mn:+7.3f} +- {sn:.3f}")
        for name in stated:
            for label, res, run in (("old", ro, old), ("new", rn, new)):
                for column, what in ((0, "eps/Q"), (1, "share")):
                    row = [" ".join(f"{np.mean([x[k][column] for x in res['measured'][str(r)][name]]):.3e}"
                                    for r in run["ratios"]) for k in (0, k_last)]
                    print(f"  {name:8} {label} {what:5} step1: {row[0]} | step{k_last + 1}: {row[1]}")
        for label, res, run in (("old", ro, old), ("new", rn, new)):
            null = [n for n in names if n not in stated and res["predicted"][n][0] == 0.0]
            for k in (0, k_last):
                means = {n: fit(res, run, n, k)[1] for n in null}
                if means:
                    worst = max(means, key=means.get)
                    print(f"  null {label} step {k + 1}: {len(null)} unstated params, mean slope "
                          f"{np.mean(list(means.values())):+.3f}, sd {np.std(list(means.values()), ddof=1):.3f}, "
                          f"max {means[worst]:+.3f} ({worst})")


if __name__ == "__main__":
    main()
