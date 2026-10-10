"""Optimize an input and fixed loss probe through differentiable Adam to search for propagated-channel coherence.

Small-width results do not establish asymptotic HDEPTH.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch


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


def _initial_weights(width: int, depth: int, seed: int, *, tied: bool = False):
    gen = torch.Generator().manual_seed(seed)
    sd = width ** -0.5
    draws = [(sd * torch.randn(width, width, generator=gen, dtype=DTYPE),
              sd * torch.randn(width, width, generator=gen, dtype=DTYPE))
             for _ in range(1 if tied else depth)]
    return tuple((draws[0 if tied else i][0].clone().requires_grad_(),
                  draws[0 if tied else i][1].clone().requires_grad_()) for i in range(depth))


def _adam_update(parameter, gradient, moment, variance, step, lr, eps, betas=(0.9, 0.99)):
    """Differentiable Adam with exactly the engine executor's forward expression."""
    beta1, beta2 = betas
    moment = beta1 * moment + (1 - beta1) * gradient
    variance = beta2 * variance + (1 - beta2) * gradient.square()
    corrected = variance / (1 - beta2 ** step)
    # sqrt has an infinite derivative at zero.  Adam's quotient is locally constant there
    # when both moments came from the same zero gradient, so use its finite continuation.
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


def _adam_history(initial, x, probe_vector, cfg: SearchConfig):
    weights = initial
    moments = tuple((torch.zeros_like(a), torch.zeros_like(a), torch.zeros_like(b), torch.zeros_like(b))
                    for a, b in weights)
    snapshots = [weights]
    scale = len(weights) ** -0.5
    lr = cfg.train_lr / (cfg.width * math.sqrt(len(weights)))
    probe = _norm(probe_vector, cfg.norm_eps)
    for step in range(1, cfg.steps + 1):
        y = _forward(weights, _norm(x, cfg.norm_eps), scale, cfg.norm_eps)
        loss = -(probe * _norm(y, cfg.norm_eps)).mean()
        flat = tuple(p for pair in weights for p in pair)
        grads = torch.autograd.grad(loss, flat, create_graph=True, retain_graph=True)
        _require_finite("training gradient", *grads)
        new_weights, new_moments = [], []
        for i, ((wa, wb), (ma, va, mb, vb)) in enumerate(zip(weights, moments)):
            wa, ma, va = _adam_update(wa, grads[2 * i], ma, va, step, lr, cfg.adam_eps)
            wb, mb, vb = _adam_update(wb, grads[2 * i + 1], mb, vb, step, lr, cfg.adam_eps)
            new_weights.append((wa, wb))
            new_moments.append((ma, va, mb, vb))
        weights, moments = tuple(new_weights), tuple(new_moments)
        snapshots.append(weights)
    return snapshots


def _linear_channels(w0, grown, delta, value, changes):
    shared, local, propagated = changes
    return (delta @ value + delta @ shared + grown @ shared,
            w0 @ local + grown @ local + w0 @ shared,
            w0 @ propagated + grown @ propagated)


def _propagated_parts(initial, snapshots, x, cfg: SearchConfig, *, return_channels=False):
    """Evaluate the three channels in ``PNNet.state`` using the last step and prior grown part."""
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
        da = _linear_channels(wa0, ga, dwa, u, (zero, zero, du))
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
            initial = _initial_weights(cfg.width, depth, weight_seed, tied=tied)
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
        score, diagonal = _score(_initial_weights(cfg.width, depth, seed, tied=tied), *best_adversary, cfg)
        null_score, null_diagonal = _score(_initial_weights(cfg.width, depth, seed, tied=tied), *baseline_adversary, cfg)
        _require_finite("held-out score", score, diagonal, null_score, null_diagonal)
        heldout.append({"seed": seed, "kappa": float(score.detach()), "diagonal": float(diagonal.detach()),
                        "null_kappa": float(null_score.detach()),
                        "null_diagonal": float(null_diagonal.detach()),
                        "difference": float((score - null_score).detach())})
    return {**best, "run_seed": run_seed, "baseline_kappas": baselines, "heldout": heldout,
            "adversary": {"input": best_adversary[0].tolist(), "probe": best_adversary[1].tolist()}}


def search_depth(depth: int, cfg: SearchConfig) -> dict:
    searches = [_search_once(depth, cfg, cfg.seed + 10_000_019 * i) for i in range(cfg.search_seeds)]
    heldout = [item["kappa"] for search in searches for item in search["heldout"]]
    baselines = [item["null_kappa"] for search in searches for item in search["heldout"]]
    differences = [item["difference"] for search in searches for item in search["heldout"]]
    mean = sum(heldout) / len(heldout)
    baseline_mean = sum(baselines) / len(baselines)
    controls = []
    for steps in range(1, cfg.steps + 1):
        control_cfg = replace(cfg, steps=steps, epochs=max(5, cfg.epochs), restarts=1,
                              search_seeds=1, heldout_seeds=1)
        control = _search_once(depth, control_cfg, cfg.seed + 70_000_033 + steps, tied=True)
        controls.append({"steps": steps, "kappa": control["kappa"],
                         "null_kappa": control["baseline_kappas"][0], "epoch": control["epoch"]})
    return {"depth": depth, "searches": searches, "heldout_kappa_mean": mean,
            "heldout_kappa_sd": math.sqrt(sum((x - mean) ** 2 for x in heldout) / len(heldout)),
            "baseline_kappa_mean": baseline_mean,
            "paired_difference_mean": sum(differences) / len(differences),
            "paired_difference_sd": math.sqrt(sum((x - sum(differences) / len(differences)) ** 2
                                                    for x in differences) / len(differences)),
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
