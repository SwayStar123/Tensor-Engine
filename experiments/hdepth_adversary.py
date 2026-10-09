"""Search for gradient histories that make pre-norm block changes coherent.

This is a CPU-only, differentiable adversary for the open HDEPTH question.  It
optimises the input and one fixed linear loss probe, while the
weights follow ordinary Adam.  Thus every grown part used by the measurement
comes from a gradient history whose backward pass traverses the corresponding
second block matrix.  The score is HDEPTH's aggregate/diagonal ratio

    kappa = ms(sum_l P_l) / sum_l ms(P_l).

Run, for example::

    python -m experiments.hdepth_adversary --depths 4 8 16 32 \
        --width 16 --restarts 4 --epochs 80 --output results/hdepth.json

``results/`` is gitignored; the script never writes into the source tree by
default.  Small widths make this a search for a counterexample, not evidence
for a width-asymptotic theorem.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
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
    seed: int = 0
    train_lr: float = 0.08
    outer_lr: float = 0.04
    adam_eps: float = 1e-8
    norm_eps: float = 1e-5
    heldout_seeds: int = 3


def _norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt(x.square().mean() + eps)


def _forward(weights: tuple[tuple[torch.Tensor, torch.Tensor], ...], x: torch.Tensor,
             scale: float, eps: float) -> torch.Tensor:
    for wa, wb in weights:
        x = x + scale * (wb @ torch.relu(wa @ _norm(x, eps)))
    return x


def _initial_weights(width: int, depth: int, seed: int) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    gen = torch.Generator().manual_seed(seed)
    sd = width ** -0.5
    return tuple((sd * torch.randn(width, width, generator=gen, dtype=DTYPE).requires_grad_(),
                  sd * torch.randn(width, width, generator=gen, dtype=DTYPE).requires_grad_())
                 for _ in range(depth))


def _adam_history(initial, x, probes, cfg: SearchConfig):
    """Functional Adam, retaining the graph from each backward pass."""
    weights = initial
    moments = tuple((torch.zeros_like(a), torch.zeros_like(a), torch.zeros_like(b), torch.zeros_like(b))
                    for a, b in weights)
    snapshots = [weights]
    beta1, beta2 = 0.9, 0.99
    scale = len(weights) ** -0.5
    lr = cfg.train_lr / (cfg.width * math.sqrt(len(weights)))
    probe = _norm(probes, cfg.norm_eps)
    for step in range(1, cfg.steps + 1):
        y = _forward(weights, _norm(x, cfg.norm_eps), scale, cfg.norm_eps)
        loss = -(probe * _norm(y, cfg.norm_eps)).mean()
        flat = tuple(p for pair in weights for p in pair)
        grads = torch.autograd.grad(loss, flat, create_graph=True, retain_graph=True)
        new_weights, new_moments = [], []
        for i, ((wa, wb), (ma, va, mb, vb)) in enumerate(zip(weights, moments)):
            ga, gb = grads[2 * i], grads[2 * i + 1]
            ma = beta1 * ma + (1 - beta1) * ga
            va = beta2 * va + (1 - beta2) * ga.square()
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb.square()
            ahat = ma / (1 - beta1 ** step)
            vahat = va / (1 - beta2 ** step)
            bhat = mb / (1 - beta1 ** step)
            vbhat = vb / (1 - beta2 ** step)
            # The infinitesimal term only smooths the outer derivative at an exactly
            # zero gradient; the executed Adam denominator remains sqrt(v) + eps.
            tiny = torch.finfo(DTYPE).eps
            new_weights.append((wa - lr * ahat / ((vahat + tiny).sqrt() + cfg.adam_eps),
                                wb - lr * bhat / ((vbhat + tiny).sqrt() + cfg.adam_eps)))
            new_moments.append((ma, va, mb, vb))
        weights, moments = tuple(new_weights), tuple(new_moments)
        snapshots.append(weights)
    return snapshots


def _propagated_parts(initial, snapshots, x, cfg: SearchConfig) -> tuple[torch.Tensor, ...]:
    """The ``db[2]`` channel from the trained-stack decomposition."""
    previous, final = snapshots[-2], snapshots[-1]
    scale = len(initial) ** -0.5
    stream = _norm(x, cfg.norm_eps)
    change = torch.zeros_like(stream)
    parts = []
    for (wa0, wb0), (wap, wbp), (waf, wbf) in zip(initial, previous, final):
        ga, gb = wap - wa0, wbp - wb0
        u = _norm(stream, cfg.norm_eps)
        du = _norm(stream + change, cfg.norm_eps) - u
        a = wa0 @ u
        da = wa0 @ du + ga @ du
        h = torch.relu(a)
        dh = torch.relu(a + da) - h
        propagated = wb0 @ dh + gb @ dh
        parts.append(propagated)
        branch = wb0 @ h
        changed_branch = wbf @ torch.relu(waf @ _norm(stream + change, cfg.norm_eps))
        stream, change = stream + scale * branch, change + scale * (changed_branch - branch)
    return tuple(parts)


def _kappa(parts: tuple[torch.Tensor, ...]) -> torch.Tensor:
    diagonal = sum(p.square().mean() for p in parts)
    return sum(parts).square().mean() / (diagonal + torch.finfo(DTYPE).tiny)


def search_depth(depth: int, cfg: SearchConfig) -> dict[str, float | int]:
    best = {"kappa": -math.inf, "restart": -1, "epoch": -1}
    best_adversary = None
    for restart in range(cfg.restarts):
        seed = cfg.seed + 1009 * depth + restart
        gen = torch.Generator().manual_seed(seed + 1)
        x = torch.randn(cfg.width, generator=gen, dtype=DTYPE, requires_grad=True)
        probes = torch.randn(cfg.width, generator=gen, dtype=DTYPE, requires_grad=True)
        optimizer = torch.optim.Adam([x, probes], lr=cfg.outer_lr)
        for epoch in range(cfg.epochs + 1):
            # Higher derivatives through Adam consume saved tensors, so create a
            # fresh leaf representation of the same fixed Gaussian draw.
            initial = _initial_weights(cfg.width, depth, seed)
            snapshots = _adam_history(initial, x, probes, cfg)
            score = _kappa(_propagated_parts(initial, snapshots, x, cfg))
            value = float(score.detach())
            if math.isfinite(value) and value > best["kappa"]:
                best = {"kappa": value, "restart": restart, "epoch": epoch}
                best_adversary = (x.detach().clone(), probes.detach().clone())
            if epoch == cfg.epochs:
                break
            optimizer.zero_grad()
            (-torch.log(score + 1e-12)).backward()
            optimizer.step()
    assert best_adversary is not None
    heldout = []
    for offset in range(cfg.heldout_seeds):
        initial = _initial_weights(cfg.width, depth, cfg.seed + 1_000_003 + offset)
        snapshots = _adam_history(initial, *best_adversary, cfg)
        heldout.append(float(_kappa(_propagated_parts(initial, snapshots, best_adversary[0], cfg)).detach()))
    mean = sum(heldout) / len(heldout)
    variance = sum((value - mean) ** 2 for value in heldout) / len(heldout)
    return {"depth": depth, **best, "heldout_kappa_mean": mean,
            "heldout_kappa_sd": math.sqrt(variance)}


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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/hdepth_adversary.json"))
    args = parser.parse_args()
    cfg = SearchConfig(tuple(args.depths), args.width, args.steps, args.epochs, args.restarts, args.seed)
    result = run(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["rows"]:
        print(f"L={row['depth']:3d} best kappa={row['kappa']:.4f} "
              f"(restart {row['restart']}, epoch {row['epoch']}), held-out "
              f"{row['heldout_kappa_mean']:.4f} +- {row['heldout_kappa_sd']:.4f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
