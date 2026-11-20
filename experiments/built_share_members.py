"""Is a weight's input change built through its transpose, on the rows the build reaches (`provenance.built_parts`)?

Per member j of a contraction use (weight W, input x), after T steps of training every parameter on one fixed batch,
with dx = x_T - x_0 on that batch and W0_j the init member matrix, per position p (a routed member: only the positions
whose init route selects j):
    r2 = |W0_j dx_p|^2 / (|W0_j|_F^2 |dx_p|^2 / fan_in)
averaged over (p, j): 1 for dx independent of W0_j, ~ fan_in / fan_out for dx built through W0^T, fan_out the rows
dx's build reaches (a broadcast stack's active members', `Linear.propagation_fans`). The engine's predicted log-log
slope of r2 is 2 (propagation_gain(share) - propagation_gain(None)) on the axis at those fans, read from the
derivation the run uses. Null: the same r2 with W0_j replaced by an independent Gaussian of its scale (mean 1, slope 0).

    python -m experiments.built_share_members [--steps 1 4 16] [--ratios 1 2 4 8] [--seeds 0 1 2] [--lr 1e-3]
    python -m experiments.built_share_members --cases "E sqrt heads" "E fused" --ratios 1 4 16
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.rules import built_share, propagation_gain
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _classes, _inputs, _ratios, at_measurement, mean_loss

BATCH, SEQ = 4, 16


def latent_experts() -> Graph:
    """A: embed -> norm -> W_down to a latent -> experts (W_gate broadcast, W_out batched) -> top-k route -> W_up."""
    g = Graph()
    vocab, d, latent = g.dim("vocab"), g.dim("d_model", width=1), g.dim("latent", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", base_size=4, experts=1, granularity=1)
    topk = g.dim("topk", base_size=2, granularity=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    z = g.linear(x, latent, "W_down")
    y = g.grouped(g.act(g.grouped(z, experts, ff, "W_gate"), "silu", "gate"), experts, latent, "W_out")
    routed = g.linear(g.route(scores, y, experts, topk, "routed"), d, "W_up")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "unembed"))
    return g


def latent_stack(blocks: int = 2, latent_norm: bool = False) -> Graph:
    """`latent_experts` as ``blocks`` pre-norm blocks, each an MLP sublayer (W_a, W_o) then the latent experts, on one
    residual stream: the experts' built evaluation passes the other blocks' contractions. ``latent_norm``: the routed
    sum is normalised before W_up (Kimi K3's Stable LatentMoE; its change saturates along granularity)."""
    g = Graph()
    vocab, d, latent = g.dim("vocab"), g.dim("d_model", width=1), g.dim("latent", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    for b in range(blocks):
        experts = g.dim(f"experts{b}", base_size=4, experts=1, granularity=1)
        topk = g.dim(f"topk{b}", base_size=2, granularity=1)
        u = g.linear(g.act(g.linear(g.norm(h, f"ln_a{b}"), d, f"W_a{b}"), "relu", f"r{b}"), d, f"W_o{b}")
        h = g.add(h, u, f"resa{b}")
        x = g.norm(h, f"ln{b}")
        scores = g.act(g.linear(x, experts, f"W_router{b}"), "sigmoid", f"scores{b}")
        z = g.linear(x, latent, f"W_down{b}")
        gate = g.act(g.grouped(z, experts, ff, "W_gate" if b == 0 else f"W_gate{b}"), "silu", f"gate{b}")
        y = g.grouped(gate, experts, latent, f"W_out{b}")
        routed = g.route(scores, y, experts, topk, f"routed{b}")
        if latent_norm:
            routed = g.norm(routed, f"ln_latent{b}")
        h = g.add(h, g.linear(routed, d, f"W_up{b}"), f"res{b}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def projected_heads(fused: bool = False) -> Graph:
    """A pre-norm block whose query projection reads a trained projection's output: stored as a stack of per-head
    matrices (`grouped` over ``heads``, fixed ``head_dim``) or ``fused`` into one matrix. Under an elementwise optimizer
    both are one function at one init law, so their rules agree. Axis: width (d_model, heads)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, merged = g.dim("heads", width=1), g.dim("head_dim"), g.dim("merged", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.linear(g.norm(h, "ln"), d, "W_v")
    if fused:
        q = g.act(g.linear(z, merged, "W_q"), "silu", "q")
    else:
        q = g.reshape(g.act(g.grouped(z, heads, head_dim, "W_q"), "silu", "q"), (merged,), "merge")
    h = g.add(h, g.linear(q, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def sqrt_heads(fused: bool = False) -> Graph:
    """E: `projected_heads` with heads ~ width^1/2 (a fixed head_dim): the query projection's rows n^1/2 narrow below
    its fan-in n, a contraction whose built term the stacked and the one-member readings tell apart (run at ratios
    1 4 16, which keep the head count whole)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=Fraction(1, 2)), g.dim("head_dim")
    merged = g.dim("merged", width=Fraction(1, 2))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.linear(g.norm(h, "ln"), d, "W_v")
    if fused:
        q = g.act(g.linear(z, merged, "W_q"), "silu", "q")
    else:
        q = g.reshape(g.act(g.grouped(z, heads, head_dim, "W_q"), "silu", "q"), (merged,), "merge")
    h = g.add(h, g.linear(q, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


VOCAB, WIDTH = 64, 32
LATENT_STACK = {"vocab": VOCAB, "d_model": WIDTH, "latent": WIDTH, "ff": 64, "experts0": 4, "topk0": 2, "experts1": 4,
                "topk1": 2}
# name: (builder, base sizes, measured weight, axes)
CASES = {
    "A latent experts": (latent_experts, {"vocab": VOCAB, "d_model": WIDTH, "latent": WIDTH, "ff": 64, "experts": 4,
                                          "topk": 2}, "W_gate", ("granularity", "width")),
    "A2 latent stack": (latent_stack, LATENT_STACK, "W_gate", ("granularity", "width")),
    "A2 latent stack 2nd": (latent_stack, LATENT_STACK, "W_gate1", ("granularity", "width")),
    "A3 latent norm stack 2nd": (lambda: latent_stack(latent_norm=True), LATENT_STACK, "W_gate1",
                                 ("granularity", "width")),
    "B stacked heads": (projected_heads, {"vocab": VOCAB, "d_model": WIDTH, "merged": WIDTH, "heads": 4,
                                              "head_dim": 8}, "W_q", ("width",)),
    "B fused": (lambda: projected_heads(fused=True), {"vocab": VOCAB, "d_model": WIDTH, "merged": WIDTH, "heads": 4,
                                                        "head_dim": 8}, "W_q", ("width",)),
    "C private members": (M.private_members, {"vocab": VOCAB, "d_model": WIDTH, "members": 4, "f": WIDTH, "c": 8,
                                            "merged": 32}, "W", ("width",)),
    "D hourglass merge": (M.hourglass, {"a": 32, "b": 32, "in": 16, "out": 16}, "merge", ("outer",)),
    "D hourglass wide": (M.hourglass, {"a": 128, "b": 32, "in": 16, "out": 16}, "merge", ("outer",)),
    "E sqrt heads": (sqrt_heads, {"vocab": VOCAB, "d_model": WIDTH, "merged": 32, "heads": 4, "head_dim": 8}, "W_q",
                     ("width",)),
    "E fused": (lambda: sqrt_heads(fused=True), {"vocab": VOCAB, "d_model": WIDTH, "merged": 32, "heads": 4,
                                                 "head_dim": 8}, "W_q", ("width",)),
}


def predicted_slope(d, name: str, axis: str):
    """On ``axis``, for the use of weight ``name``: the predicted slope of r2 (2 (gain at the derived share - CLT
    gain)), of its built term alone ("pred b", the slope of r2 - 1; None: nothing built), and the share read."""
    (op,) = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
    share = built_share(d.assumptions, op, d.delta[op.inputs[0].name])
    fi, fo = of(op).propagation_fans(op)
    clt = propagation_gain(fi, fo, None).get(axis)
    built = None if share is None else 2 * float(propagation_gain(fi, fo, share, "built").get(axis) - clt)
    return 2 * float(propagation_gain(fi, fo, share).get(axis) - clt), built, share


def members(op, w0: torch.Tensor, x: torch.Tensor):
    """(member matrix, its input rows (positions, fan_in)) per member: a linear use is one member reading x."""
    x = x.reshape(-1, *x.shape[2:])                                         # (positions, [group,] in)
    if op.kind != "grouped":
        return [(w0, x)]
    return [(w0[j], x[:, j] if op.attrs["batched"] else x) for j in range(w0.shape[0])]


def ratio_r2(w: torch.Tensor, dx: torch.Tensor) -> float:
    """Mean over positions (rows of dx) of |w dx|^2 / (|w|_F^2 |dx|^2 / fan_in)."""
    w, dx = w.double(), dx.double()
    return (w @ dx.T).pow(2).sum(0).div(w.pow(2).sum() * dx.pow(2).sum(1) / w.shape[1]).mean().item()


def run(graph, base: dict, name: str, axis: str, optimizer, ratios, steps, seeds, lr):
    """{T: (r2, null r2, |dx| / |x0|), each per (seed, ratio)} after T steps on a fixed batch, and the derivation."""
    graph = at_measurement(graph, base, {}, batch=BATCH, seq=SEQ)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    graph = d.graph
    rules = parameterize(d, optimizer)
    (op,) = [op for op in graph.ops if op.param is not None and op.param.name == name]
    routes = [o for o in graph.ops if o.kind == "route" and o.inputs[1].dims[0] in (op.param.group_dims or ())]
    out = {T: tuple(np.zeros((len(seeds), len(ratios))) for _ in range(3)) for T in steps}
    for i, seed in enumerate(seeds):
        for k, ratio in enumerate(ratios):
            torch.manual_seed(seed)
            shape = Shape(base, _ratios(axis, ratio), {})
            model = GraphModel(graph, d, rules, shape)
            opt = EngineOptimizer(param_groups(model, lr, BASE_EPS / SEQ, optimizer=optimizer,
                                               base_betas=DEFAULT_BETAS))
            inputs = _inputs(graph, shape, BATCH, SEQ)
            targets = torch.randint(0, _classes(graph, shape), (BATCH, SEQ))
            w0 = model.params[f"{name}__0"].detach().clone()
            null = torch.randn_like(w0) * w0.std()          # every member is drawn at one std
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=inputs)
            x0 = rec[op.inputs[0].name][0].clone()
            chosen = None
            if routes:          # the members each position's init route selects
                (route,) = routes
                top = shape.size(graph, route.attrs["top_dim"].name)
                index = rec[route.inputs[0].name][0].topk(top, dim=-1).indices.reshape(-1, top)
                chosen = torch.zeros(index.shape[0], w0.shape[0], dtype=torch.bool).scatter_(1, index, True)
            done = 0
            for T in sorted(steps):
                for _ in range(T - done):
                    opt.zero_grad()
                    logits, _ = model(None, inputs=inputs)
                    mean_loss(graph, logits, targets, BATCH).backward()
                    opt.step()
                done = T
                with torch.no_grad():
                    _, rec = model(None, record=True, inputs=inputs)
                dx = rec[op.inputs[0].name][0] - x0
                rs, ns = [], []
                for j, ((w, xj), (wn, _)) in enumerate(zip(members(op, w0, dx), members(op, null, dx))):
                    rows = xj if chosen is None else xj[chosen[:, j]]
                    if len(rows):
                        rs.append(ratio_r2(w, rows))
                        ns.append(ratio_r2(wn, rows))
                out[T][0][i, k], out[T][1][i, k] = np.mean(rs), np.mean(ns)
                out[T][2][i, k] = (dx.norm() / x0.norm()).item()
    return d, out


def slopes(values: np.ndarray, ratios) -> np.ndarray:
    """The least-squares slope of log value against log ratio, per seed (row); NaN where a value is not positive."""
    x = np.log(np.asarray(ratios, dtype=float))
    return np.array([np.polyfit(x, np.log(row), 1)[0] if (row > 0).all() else np.nan for row in values])


def spread(s: np.ndarray) -> str:
    return f"{np.mean(s):+.2f} [{np.min(s):+.2f},{np.max(s):+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizers", nargs="+", default=["adam", "sgd"])
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    args = parser.parse_args()
    optimizers = {"adam": ADAM, "sgd": SGD}
    print(f"batch {BATCH} x seq {SEQ}, trained on one fixed batch, base lr {args.lr}, ratios {args.ratios}, "
          f"seeds {args.seeds}; slopes: seed mean [min,max]")
    print(f"{'case':17} {'opt':4} {'axis':11} {'T':>2} {'pred':>5} {'slope r2':>19} {'pred b':>6} {'slope r2-1':>19}  "
          f"{'r2 per ratio (seed mean)':27} {'null':>4} {'null slope':>19}  |dx|/|x0| min-max")
    for case in args.cases:
        build, base, name, axes = CASES[case]
        for opt_name in args.optimizers:
            for axis in axes:
                start = time.time()
                d, out = run(build(), base, name, axis, optimizers[opt_name], args.ratios, args.steps, args.seeds,
                             args.lr)
                pred, built, share = predicted_slope(d, name, axis)
                for T, (r2, null, moved) in out.items():
                    print(f"{case:17} {opt_name:4} {axis:11} {T:>2} {pred:>5.2f} {spread(slopes(r2, args.ratios)):>19} "
                          f"{'-' if built is None else f'{built:.2f}':>6} {spread(slopes(r2 - 1, args.ratios)):>19}  "
                          f"{' '.join(f'{v:6.2f}' for v in r2.mean(0)):27} {null.mean():4.2f} "
                          f"{spread(slopes(null, args.ratios)):>19}  {moved.min():.3f}-{moved.max():.3f}")
                print(f"  share {share}; init {parameterize(d, optimizers[opt_name])[name].init_std}; "
                      f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
