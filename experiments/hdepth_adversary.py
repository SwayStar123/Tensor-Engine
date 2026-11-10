"""Optimize an input and fixed loss probe through differentiable Adam to search for coherence of the prop channel
(the change through the init maps).

Small-width results do not establish asymptotic HDEPTH.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Graph, Mono, derive, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer


DTYPE = torch.float64


@dataclass(frozen=True)
class SearchConfig:
    depths: tuple[int, ...] = (4, 8, 16, 32)
    width: int = 16
    steps: int = 3
    epochs: int = 80
    restarts: int = 4
    search_seeds: int = 3
    seed: int = 0
    train_lr: float = 0.08
    outer_lr: float = 0.04
    adam_eps: float = 1e-8
    norm_eps: float = 1e-5
    heldout_seeds: int = 3


def _norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt(x.square().mean() + eps)


def _forward(weights, x, scale: float, eps: float) -> torch.Tensor:
    for wa, wb in weights:
        x = x + scale * (wb @ torch.relu(wa @ _norm(x, eps)))
    return x


@functools.cache
def _engine_blueprint(norm_eps: float, adam_eps: float):
    graph = Graph()
    n, out = graph.dim("width", width=1), graph.dim("out")
    stream = graph.stream(graph.input("x", n), "stream", depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "norm", gain=False, eps=norm_eps), n, "Wa"), "relu")
    stream = graph.residual(stream, graph.linear(hidden, n, "Wb"), "res",
                            scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(stream, "final", gain=False, eps=norm_eps), out, "head"))
    derivation = derive(graph, init_independent_of=("depth",))
    if derivation.issues:
        raise ValueError(f"engine derivation failed: {derivation.issues}")
    adam = ADAM.with_base((0.9, 0.99), adam_eps)
    rules = parameterize(derivation, adam)
    residual = next(op for op in graph.ops if op.kind == "residual")
    return graph, derivation, rules, residual


def _engine(depth: int, width: int, seed: int, cfg: SearchConfig, *, tied: bool = False):
    """Build the audited stack entirely through the engine's derivation and executor path."""
    graph, derivation, rules, residual = _engine_blueprint(cfg.norm_eps, cfg.adam_eps)
    shape = Shape({"width": 1, "out": 1}, {"width": float(width), "depth": float(depth)}, {"stream": 1})
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = GraphModel(graph, derivation, rules, shape).to(dtype=DTYPE)
    groups = [group for group in param_groups(model, cfg.train_lr, optimizer=ADAM.with_base((0.9, 0.99), cfg.adam_eps))
              if not group["name"].startswith("head")]
    weights = tuple((model.params[GraphModel.key("Wa", layer)], model.params[GraphModel.key("Wb", layer)])
                    for layer in range(depth))
    if tied:
        for layer in range(depth):
            for name, parameter in zip(("Wa", "Wb"), weights[0]):
                model.params[GraphModel.key(name, layer)] = parameter
        weights = (weights[0],) * depth
        shared = {id(parameter) for parameter in weights[0]}
        groups = [group for group in groups if id(group["params"][0]) in shared]
    optimizer = EngineOptimizer(groups)
    return model, optimizer, weights, model.factor(residual)


@functools.cache
def _initial_values(width: int, depth: int, seed: int, norm_eps: float, tied: bool):
    cfg = SearchConfig(width=width, norm_eps=norm_eps)
    _, _, weights, _ = _engine(depth, width, seed, cfg, tied=tied)
    return _clone_weights(weights, requires_grad=False)


def _initial_weights(width: int, depth: int, seed: int, cfg: SearchConfig, *, tied: bool = False):
    return _clone_weights(_initial_values(width, depth, seed, cfg.norm_eps, tied), requires_grad=True)


def _clone_weights(weights, *, requires_grad: bool):
    unique = {id(p): p for pair in weights for p in pair}
    clones = {key: p.detach().clone().requires_grad_(requires_grad) for key, p in unique.items()}
    return tuple(tuple(clones[id(p)] for p in pair) for pair in weights)


@functools.cache
def _training_coefficients(depth: int, width: int, train_lr: float, adam_eps: float, norm_eps: float):
    cfg = SearchConfig(width=width, train_lr=train_lr, adam_eps=adam_eps, norm_eps=norm_eps)
    _, optimizer, _, scale = _engine(depth, width, 0, cfg)
    group = optimizer.param_groups[0]
    return scale, group["lr"], group["eps"]


def _adam_update(parameter, gradient, moment, variance, step, lr, eps, betas=(0.9, 0.99)):
    """Differentiable Adam with exactly the engine executor's forward expression."""
    beta1, beta2 = betas
    moment = beta1 * moment + (1 - beta1) * gradient
    variance = beta2 * variance + (1 - beta2) * gradient.square()
    corrected = variance / (1 - beta2 ** step)
    # Use a zero sqrt derivative at zero to keep masked-coordinate hypergradients finite.
    root = _FiniteSqrt.apply(corrected)
    direction = (moment / (1 - beta1 ** step)) / (root + eps)
    return parameter - lr * direction, moment, variance


class _FiniteSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        root = value.sqrt()
        ctx.save_for_backward(root)
        return root

    @staticmethod
    def backward(ctx, gradient):
        (root,) = ctx.saved_tensors
        derivative = torch.where(root > 0, 0.5 / root, torch.zeros_like(root))
        return gradient * derivative


def _require_finite(label: str, *values: torch.Tensor) -> None:
    for value in values:
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"nonfinite {label}")


def _adam_history(initial, x, probe_vector, cfg: SearchConfig, *, return_states: bool = False):
    weights = initial
    flat = tuple({id(p): p for pair in weights for p in pair}.values())
    indices = {id(p): i for i, p in enumerate(flat)}
    uses = tuple(tuple(indices[id(p)] for p in pair) for pair in weights)
    moments = tuple((torch.zeros_like(p), torch.zeros_like(p)) for p in flat)
    snapshots = [weights]
    states = []
    scale, lr, eps = _training_coefficients(len(weights), cfg.width, cfg.train_lr, cfg.adam_eps, cfg.norm_eps)
    probe = _norm(probe_vector, cfg.norm_eps)
    for step in range(1, cfg.steps + 1):
        y = _forward(weights, _norm(x, cfg.norm_eps), scale, cfg.norm_eps)
        loss = -(probe * _norm(y, cfg.norm_eps)).mean()
        # Differentiating unique tensors sums every shared use before the Adam update.
        grads = torch.autograd.grad(loss, flat, create_graph=True, retain_graph=True)
        _require_finite("training gradient", *grads)
        updates = tuple(_adam_update(p, g, m, v, step, lr, eps)
                        for p, g, (m, v) in zip(flat, grads, moments))
        flat = tuple(update[0] for update in updates)
        moments = tuple((update[1], update[2]) for update in updates)
        weights = tuple(tuple(flat[i] for i in pair) for pair in uses)
        snapshots.append(weights)
        block_moments = tuple(tuple(value for i in pair for value in moments[i]) for pair in uses)
        states.append((grads, block_moments))
    return (snapshots, states) if return_states else snapshots


def _linear_channels(w0, grown, delta, value, changes):
    """A linear layer's change in the Lean model's four channels (`linChg`): shared, local, prop (through the init map
    w0) and prop_grown (through the grown part), the propagated input change being the sum of the last two."""
    shared, local, prop, prop_grown = changes
    propagated = prop + prop_grown
    return (delta @ value + delta @ shared + grown @ shared,
            w0 @ local + grown @ local + w0 @ shared,
            w0 @ propagated, grown @ propagated)


def _propagated_parts(initial, snapshots, x, cfg: SearchConfig, *, return_channels=False):
    """Evaluate the four channels of the Lean model's stream using the last step and prior grown part; the parts are
    each block's prop channel (its change through the init maps), the one HDEPTH bounds."""
    previous, final = snapshots[-2], snapshots[-1]
    scale = len(initial) ** -0.5
    stream = _norm(x, cfg.norm_eps)
    change = torch.zeros_like(stream)
    parts, channels = [], []
    zero = torch.zeros_like(stream)
    for (wa0, wb0), (wap, wbp), (waf, wbf) in zip(initial, previous, final):
        ga, gb = wap - wa0, wbp - wb0
        dwa, dwb = waf - wap, wbf - wbp
        u = _norm(stream, cfg.norm_eps)
        du = _norm(stream + change, cfg.norm_eps) - u
        da = _linear_channels(wa0, ga, dwa, u, (zero, zero, zero, du))
        a = wa0 @ u
        h = torch.relu(a)
        dh = tuple(torch.relu(a + channel) - h for channel in da)
        db = _linear_channels(wb0, gb, dwb, h, dh)
        parts.append(db[2])
        channels.append(db)
        stream = stream + scale * (wb0 @ h)
        change = change + scale * sum(db)
    return (tuple(parts), tuple(channels)) if return_channels else tuple(parts)


def _kappa(parts) -> torch.Tensor:
    diagonal = sum(p.square().mean() for p in parts)
    return sum(parts).square().mean() / (diagonal + torch.finfo(DTYPE).tiny)


def _score(initial, x, probe, cfg):
    history = _adam_history(initial, x, probe, cfg)
    parts = _propagated_parts(initial, history, x, cfg)
    diagonal = sum(p.square().mean() for p in parts)
    return _kappa(parts), diagonal


def _search_once(depth: int, cfg: SearchConfig, run_seed: int, *, tied: bool = False) -> dict:
    best = {"kappa": -math.inf, "restart": -1, "epoch": -1}
    best_adversary = None
    baselines = []
    for restart in range(cfg.restarts):
        weight_seed = run_seed + 1009 * depth + restart
        gen = torch.Generator().manual_seed(weight_seed + 1)
        x = torch.randn(cfg.width, generator=gen, dtype=DTYPE, requires_grad=True)
        probe = torch.randn(cfg.width, generator=gen, dtype=DTYPE, requires_grad=True)
        optimizer = torch.optim.Adam([x, probe], lr=cfg.outer_lr)
        for epoch in range(cfg.epochs + 1):
            initial = _initial_weights(cfg.width, depth, weight_seed, cfg, tied=tied)
            score, diagonal = _score(initial, x, probe, cfg)
            _require_finite("score", score, diagonal)
            value = float(score.detach())
            if epoch == 0:
                baselines.append(value)
            if value > best["kappa"]:
                best = {"kappa": value, "diagonal": float(diagonal.detach()),
                        "restart": restart, "epoch": epoch, "weight_seed": weight_seed}
                best_adversary = (x.detach().clone(), probe.detach().clone())
            if epoch == cfg.epochs:
                break
            optimizer.zero_grad()
            (-torch.log(score + 1e-12)).backward()
            _require_finite("adversary gradient", x.grad, probe.grad)
            optimizer.step()
            _require_finite("adversary", x, probe)
    assert best_adversary is not None
    heldout = []
    baseline_adversary = None
    gen = torch.Generator().manual_seed(best["weight_seed"] + 1)
    baseline_adversary = (torch.randn(cfg.width, generator=gen, dtype=DTYPE),
                          torch.randn(cfg.width, generator=gen, dtype=DTYPE))
    for offset in range(cfg.heldout_seeds):
        seed = run_seed + 1_000_003 + offset
        score, diagonal = _score(_initial_weights(cfg.width, depth, seed, cfg, tied=tied), *best_adversary, cfg)
        null_score, null_diagonal = _score(_initial_weights(cfg.width, depth, seed, cfg, tied=tied), *baseline_adversary, cfg)
        _require_finite("held-out score", score, diagonal, null_score, null_diagonal)
        heldout.append({"seed": seed, "kappa": float(score.detach()), "diagonal": float(diagonal.detach()),
                        "null_kappa": float(null_score.detach()),
                        "null_diagonal": float(null_diagonal.detach()),
                        "difference": float((score - null_score).detach())})
    adversary = lambda pair: {"input": pair[0].tolist(), "probe": pair[1].tolist()}  # noqa: E731
    return {**best, "run_seed": run_seed, "baseline_kappas": baselines, "heldout": heldout,
            "adversary": adversary(best_adversary), "baseline_adversary": adversary(baseline_adversary)}


def search_depth(depth: int, cfg: SearchConfig) -> dict:
    searches = [_search_once(depth, cfg, cfg.seed + 10_000_019 * i) for i in range(cfg.search_seeds)]
    heldout = [item["kappa"] for search in searches for item in search["heldout"]]
    baselines = [item["null_kappa"] for search in searches for item in search["heldout"]]
    differences = [item["difference"] for search in searches for item in search["heldout"]]
    search_differences = [sum(item["difference"] for item in search["heldout"]) / len(search["heldout"])
                          for search in searches]
    mean = sum(heldout) / len(heldout)
    baseline_mean = sum(baselines) / len(baselines)
    controls = []
    for steps in range(1, cfg.steps + 1):
        control_cfg = replace(cfg, steps=steps, epochs=max(5, cfg.epochs), restarts=1,
                              search_seeds=1, heldout_seeds=1)
        control_seed = cfg.seed + 70_000_033 + steps
        coherent = _search_once(depth, control_cfg, control_seed, tied=True)
        independent = _search_once(depth, control_cfg, control_seed)
        controls.append({"steps": steps, "coherent": coherent, "independent": independent})
    return {"depth": depth, "searches": searches, "heldout_kappa_mean": mean,
            "heldout_kappa_sd": math.sqrt(sum((x - mean) ** 2 for x in heldout) / len(heldout)),
            "baseline_kappa_mean": baseline_mean,
            "paired_difference_mean": sum(differences) / len(differences),
            "paired_difference_by_search": search_differences,
            "paired_difference_sd": math.sqrt(sum((x - sum(search_differences) / len(search_differences)) ** 2
                                                    for x in search_differences) / len(search_differences)),
            "within_search_difference_sd": [math.sqrt(sum((item["difference"] - mean_) ** 2
                                                             for item in search["heldout"]) / len(search["heldout"]))
                                             for search, mean_ in zip(searches, search_differences)],
            "coherent_controls": controls}


def run(cfg: SearchConfig) -> dict:
    torch.set_num_threads(1)
    return {"config": asdict(cfg), "rows": [search_depth(depth, cfg) for depth in cfg.depths]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--search-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/hdepth_adversary.json"))
    args = parser.parse_args()
    cfg = SearchConfig(tuple(args.depths), args.width, args.steps, args.epochs, args.restarts,
                       args.search_seeds, args.seed)
    result = run(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["rows"]:
        print(f"L={row['depth']:3d} baseline={row['baseline_kappa_mean']:.4f}, held-out "
              f"{row['heldout_kappa_mean']:.4f} +- {row['heldout_kappa_sd']:.4f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
