"""Frozen readout and pretrained base: which parameterization changes the logits by Theta(1), every layer maximal?

Validation only (the Tensor Programs limit, `tensor_engine.tp`). Graphs (also used by `frozen_adapter_widths`):

  readout   MLP (3 tanh layers), the readout W_out frozen at a fresh init, everything else trained;
  adapters  a residual stack (L blocks, one representative) of norm -> tanh(W_up + B_up A_up) -> W_down + B_down A_down,
            frozen embedding / base matrices / unembedding, pretrained (`Graph.freeze(pretrained=True)`); B zero-init.

Candidate parameterizations:

  readout:  engine          upstream-first (the solver's order): W_out keeps sigma n^-1, upstream moves by O(1);
            readout-first   W_out's init pinned at its CLT n^-1/2; the solver gives the rest;
  adapters: engine          the solver's order, the stream's change before the block that reads it (`solve.
                            _objective_order`): every A sigma n^-1, B lr 1 (L^-1 into the stream);
            upstream-first  the order inside the representative block before 2026-10-02, reproduced by pinning every A
                            at its CLT n^-1/2 (the first block's input does not move): the stream's change is capped
                            at n^-1/2 (the next block's A acts on it with spectral gain n^1/2), a lazy stack;
            LoRA+ rates     the upstream-first sigmas with B's update raised to the engine's (stream change O(1)).

A pretrained graph is run as it is used: the base is first trained (its pretraining derivation's rules, adapters
held) on one batch for ``pre_steps`` steps, then frozen, and the adapters are trained on a second batch.

The limit (LLN, fluctuations dropped) represents the readout graph. It cannot represent LoRA's adapters: A's CLT init
makes A x an O(1) Gaussian fluctuation (its LLN limit is 0), so in the limit B's first gradient and A's are exactly
zero and the adapters never move (Adam would turn the finite-width n^-1/2 gradient into an O(1) step). The adapter
graph is therefore checked at finite width (`frozen_adapter_widths`); ``--graphs adapters`` here shows the
degenerate limit.

    python -m experiments.tp_frozen_order --graphs readout --opts adam sgd --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.errors import LimitRefusal
from tensor_engine.rules import ParamScales
from tensor_engine.solve import evaluate
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import conventions, engine_orders, tp_orders, verdicts
from tensor_engine.tp.program import LimitModel
from tensor_engine.model_zoo.models import mlp

n = Mono.of
OPTS = {"adam": ADAM, "sgd": SGD}
LR = {"adam": 0.02, "sgd": 0.5}
OUT = Path(__file__).resolve().parents[1] / "results" / "tp_frozen_order"


def readout() -> Graph:
    g = mlp(depth=3, act="tanh", biases=False)
    g.freeze("W_out")
    return g


def adapters(pretrained=True) -> Graph:
    """``pretrained``: as `Graph.freeze` (False: a fresh frozen base; None: nothing frozen)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")

    def adapted(x, name):
        a = g.linear(x, rank, name + "_A")
        return g.add(g.linear(x, d, name), g.linear(a, d, name + "_B", zero_init=True), name + "_sum")

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(adapted(g.norm(h, "ln", gain=False), "W_up"), "tanh", name="u")
    h = g.residual(h, adapted(u, "W_down"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "unembed"))
    if pretrained is not None:
        g.freeze("embed", "W_up", "W_down", "unembed", pretrained=pretrained)
    return g


def hand(d, sigmas: dict | None = None, mus: dict | None = None):
    """The derivation ``d`` re-evaluated with some inits / updates replaced (a hand parameterization)."""
    sigmas, mus = sigmas or {}, mus or {}
    scales = {}
    for name, r in d.params.items():
        sigma = sigmas.get(name, r.sigma)
        if r.mu is None:
            scales[name] = ParamScales(sigma, None, d.pretraining.get(name, (None, None))[1])
        else:
            mu = mus.get(name, r.mu)
            scales[name] = ParamScales(sigma, mu, mu)
    e = evaluate(d.graph, scales, d.assumptions, d.factors)
    e.pretraining = d.pretraining
    return e


def candidates(graph: str, opt) -> dict:
    """{label: derivation} of the candidate parameterizations of ``graph``."""
    if graph == "readout":
        return {"engine": derive_for(readout(), opt),
                "readout-first": derive_for(readout(), opt, init={"W_out": n(width="-1/2")})}
    engine = derive_for(adapters(), opt)
    upstream = derive_for(adapters(), opt, init={"W_up_A": n(width="-1/2"), "W_down_A": n(width="-1/2")})
    return {"engine": engine,
            "upstream-first": upstream,
            "LoRA+ rates": hand(upstream, mus={name: engine.params[name].mu for name in ("W_up_B", "W_down_B")})}


def pretraining_rules(d, opt):
    """(names of the pretrained parameters, the graph with them trainable, its derivation and rules)."""
    pretrained = [name for name, p in d.graph.params.items() if not p.trainable and p.pretrained]
    pre = copy.deepcopy(d.graph)
    for name in pretrained:
        pre.params[name].trainable, pre.params[name].pretrained = True, None
    d_pre = derive_for(pre, opt)
    return pretrained, pre, d_pre, parameterize(d_pre, opt)


def limit_model(d, rules, opt, base, base_depth, seed, lr, tokens, targets, pre_steps):
    """A LimitModel of ``d``'s graph; pretrained parameters are first trained (their pretraining rules, the others
    held) for ``pre_steps`` steps on (tokens, targets), then frozen."""
    if not d.pretraining:
        return LimitModel(d.graph, d, rules, opt.with_base(eps=BASE_EPS), base, base_depth, base_lr=lr, seed=seed)
    pretrained, pre, d_pre, rules_pre = pretraining_rules(d, opt)
    merged = {name: rules_pre[name] if name in pretrained else rules[name] for name in d.graph.params}
    model = LimitModel(pre, d_pre, merged, opt.with_base(eps=BASE_EPS), base, base_depth, base_lr=lr, seed=seed)
    held = {name: model.hyper[name] for name in d.graph.params if name not in pretrained}
    for name in held:
        model.hyper[name] = replace(model.hyper[name], transform=None)          # held: no update
    model.train(tokens, targets, pre_steps)
    for name in pretrained:
        model.hyper[name] = replace(model.hyper[name], transform=None, lr=None, eps=None)
    model.hyper.update(held)
    return model


def batches(graph: str):
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    if graph == "readout":
        return {"in": 8, "hidden": 16, "out": 8}, {}, tokens, targets, targets
    return {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2}, tokens, targets, torch.tensor([[5], [6], [0], [3]])


def run(graph: str, opt_name: str, seed: int, steps: int, pre_steps: int) -> dict:
    opt = OPTS[opt_name]
    base, base_depth, tokens, targets, pre_targets = batches(graph)
    out = {}
    for label, d in candidates(graph, opt).items():
        rules = parameterize(d, opt)
        model = limit_model(d, rules, opt, base, base_depth, seed, LR[opt_name], tokens, pre_targets, pre_steps)
        trace = model.train(tokens, targets, steps)
        if trace.refusals:
            raise LimitRefusal(f"{label}: the limit refused: {trace.refusals}")
        is_convention = conventions(d)
        rows = [r for r in verdicts(tp_orders(trace, steps), engine_orders(d)) if not is_convention(r)]
        out[label] = {"issues": d.issues,
                      "rows": [(r.quantity, r.name, r.step, None if r.engine is None else str(r.engine),
                                None if r.tp is None else str(r.tp), r.coef, r.verdict) for r in rows],
                      "params": {name: (str(r.sigma), str(r.mu)) for name, r in d.params.items()}}
    return out


KEY = {"readout": ("W_out", "W_in", "h0", "h1", "h2"),
       "adapters": ("unembed", "res", "W_up_A", "W_up_B", "W_up_sum", "u", "W_down_A", "W_down_B", "W_down_sum")}


def report(graph: str, opt_name: str, results: dict) -> None:
    for label, r in results.items():
        print(f"\n--- {graph} / {opt_name} / {label}: engine issues {r['issues'] or 'none'}")
        print("    params (sigma, mu):", ", ".join(f"{k} {v[0]} {v[1]}" for k, v in r["params"].items()))
        for q, name, step, e, t, c, verdict in r["rows"]:
            if (q == "delta" and name in KEY[graph]) or q == "update":
                print(f"    {q:7s} {name:12s} step {step}  engine {e or '-':10s} TP {t or '0':6s} ({c:.3g})  {verdict}")
        other = [row for row in r["rows"] if row[6] != "agree" and "from step" not in row[6]
                 and not ((row[0] == "delta" and row[1] in KEY[graph]) or row[0] == "update")]
        for q, name, step, e, t, c, verdict in other:
            print(f"      other: {q:8s} {name:12s} step {step}  engine {e or '-':10s} TP {t or '0':6s} ({c:.3g})  {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=["readout"])
    ap.add_argument("--opts", nargs="+", default=["adam", "sgd"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--pre-steps", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for graph in args.graphs:
        for opt_name in args.opts:
            for seed in args.seeds:
                results = run(graph, opt_name, seed, args.steps, args.pre_steps)
                (OUT / f"{graph}_{opt_name}_s{seed}.json").write_text(json.dumps(results, indent=1))
                print(f"\n========== {graph} / {opt_name} / seed {seed}")
                report(graph, opt_name, results)


if __name__ == "__main__":
    main()
