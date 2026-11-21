"""The gradient of a weight shared by r copies, measured: does the sum over copies add coherently (r) or as a CLT sum (r^1/2)?
(todo P0.7.1, the gradient-side twin of the propagation split; `expand` backward, `claims.BROADCAST_BACKWARD_SUM`.)

For the shared K / V of grouped-query attention with kv heads fixed and r = heads / kv_heads ~ width, the gradient at the shared
projection's output (RMS over its fixed size) after t optimizer steps is fitted by the claim's two terms,
    |g_shared|^2 = a r + b r^2        (a: the copies' independent parts, CLT; b: the common part, LLN),
over the widths: b > 0 is a coherent sum whatever the one-step slope looks like (a small b hides it, as for the init gain).

    python -m experiments.copy_gradient [--steps 0 1 3] [--lr 0.02] [--seeds 2] [--base 64] [--ratios 1 2 4 8 16 32]
    python -m experiments.copy_gradient --case copy_sum --base 32 --steps 0 2 --lr 0.1
    python -m experiments.copy_gradient --case copy_sum_frozen --base 32 --steps 0 2 --lr 0.1

``--case gqa`` is the shared K / V of grouped-query attention; ``copy_sum`` / ``copy_sum_frozen``
(`tensor_engine.model_zoo.models.copy_sum`) a shared value whose r copies meet their own trainable / frozen block of one weight: the mean
fraction of the copies' gradient times sqrt(r) is 1 for a CLT sum and grows like sqrt(r) for a common part
(`provenance.copy_common` derives which).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, mean_loss, _ratios
from tensor_engine.model_zoo import models as M


def base(d_model: int) -> dict:
    return {"vocab": 512, "d_model": d_model, "heads": d_model // 16, "head_dim": 16, "d_ff": d_model * 8 // 3, "kv_heads": 1}


def copy_sum_base(width: int) -> dict:
    return {"in": 8, "slot": 4, "heads": width // 8, "hidden": width, "out": 8}


# graph builder, sizes at a width, depth, number of classes, copy tensor, the shared parameter's output
CASES = {
    "gqa": (lambda: M.deep_transformer(kv_groups=True), base, {"stream": 2}, 512, "v_rep", "W_v"),
    "copy_sum": (lambda: M.copy_sum(True), copy_sum_base, {}, 8, "v_rep", "V"),
    "copy_sum_frozen": (lambda: M.copy_sum(False), copy_sum_base, {}, 8, "v_rep", "V"),
}


def mean_fractions(case: str, optimizer, steps: int, lr: float, base_width: int, ratios, seeds):
    """Per width: (the RMS gradient at the shared parameter's output, the mean fraction of the copies' gradient: the RMS of
    its mean over the copies divided by its RMS: r^-1/2 for independent mean-zero copies, constant for a common part)."""
    rows = fraction_trajectories(case, optimizer, (steps,), lr, base_width, ratios, seeds)[steps]
    grads = [float(np.mean([grad for grad, _ in row])) for row in rows]
    fractions = [float(np.mean([fraction for _, fraction in row])) for row in rows]
    return grads, fractions


def fraction_trajectories(case: str, optimizer, steps: tuple[int, ...], lr: float, base_width: int, ratios, seeds):
    """Per requested step, the (shared gradient RMS, copy mean fraction) pairs grouped by width, then seed."""
    build, sizes, depth, classes, copy, shared = CASES[case]
    graph = build()
    d = derive_for(graph, optimizer, init_independent_of=("depth",) if depth else ())
    rules = parameterize(d, optimizer)
    runs = {step: [] for step in steps}
    last = max(steps)
    for ratio in ratios:
        for rows in runs.values():
            rows.append([])
        for seed in seeds:
            torch.manual_seed(seed)
            shape = Shape(sizes(base_width), _ratios("width", ratio), depth)
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, 2, 8)
            targets = torch.randint(0, classes, (2, 8))
            opt = EngineOptimizer(param_groups(model, lr, BASE_EPS / 8, optimizer=optimizer,
                                                  base_betas=(0.9, 0.99)))   # base_eps / seq
            for step in range(last + 1):
                for p in model.parameters():
                    p.grad = None
                logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                mean_loss(graph, logits, targets, 2).backward()
                if step in runs:
                    g = rec[copy][0].grad                         # (batch, positions, copies, slot)
                    grad = rec[shared][0].grad.pow(2).mean().sqrt().item()
                    fraction = g.mean(dim=2).pow(2).mean().sqrt().item() / g.pow(2).mean().sqrt().item()
                    runs[step][-1].append((grad, fraction))
                if step == last:
                    break
                opt.step()
    return runs


def shared_gradients(optimizer, steps: int, lr: float, base_width: int, ratios, seeds: int,
                     names=("W_k", "W_v", "k_rep", "v_rep")):
    """Mean over seeds of the RMS gradient at each tensor after ``steps`` optimizer steps on one fixed batch."""
    graph = M.deep_transformer(kv_groups=True)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    out = {n: [] for n in names}
    for ratio in ratios:
        acc = {n: [] for n in names}
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(base(base_width), _ratios("width", ratio), {"stream": 2})
            model = GraphModel(graph, d, rules, shape)
            inputs = _inputs(graph, shape, 2, 8)
            targets = torch.randint(0, 512, (2, 8))
            opt = EngineOptimizer(param_groups(model, lr, BASE_EPS / 8, optimizer=optimizer,
                                                  base_betas=(0.9, 0.99)))   # base_eps / seq
            for step in range(steps + 1):
                for p in model.parameters():
                    p.grad = None
                logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                mean_loss(graph, logits, targets, 2).backward()
                if step == steps:
                    break
                opt.step()
            for n in names:
                g = rec[n][0].grad
                acc[n].append(g.pow(2).mean().sqrt().item())
        for n in names:
            out[n].append(float(np.mean(acc[n])))
    return out


def base_heads(case: str, width: int) -> int:
    return CASES[case][1](width)["heads"]


def fit(ratios, base_width: int, values, heads_per_kv: int | None = None):
    """|g|^2 = a r + b r^2 over r = width / 16 (kv_heads = 1): least squares, and the local slope of the last doubling."""
    r = base_width * np.array(ratios, dtype=float) / 16
    A = np.vstack([r, r ** 2]).T
    (a, b), *_ = np.linalg.lstsq(A, np.asarray(values) ** 2, rcond=None)
    return float(a), float(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="gqa")
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    args = ap.parse_args()
    x = np.log(args.ratios)
    if args.case != "gqa":
        for opt in (ADAM, SGD):
            for steps in args.steps:
                grads, fractions = mean_fractions(args.case, opt, steps, args.lr, args.base, args.ratios,
                                                  range(args.seeds))
                r = CASES[args.case] and np.array([base_heads(args.case, args.base) * k for k in args.ratios], dtype=float)
                print(f"{opt.name:5s} {args.case} steps {steps}: gradient slope {np.polyfit(x, np.log(grads), 1)[0]:+.2f}, "
                      f"mean fraction x sqrt(r) {[round(f * float(np.sqrt(rr)), 2) for f, rr in zip(fractions, r)]}")
        return
    for opt in (ADAM, SGD):
        for steps in args.steps:
            res = shared_gradients(opt, steps, args.lr, args.base, args.ratios, args.seeds)
            for n, values in res.items():
                a, b = fit(args.ratios, args.base, values)
                slope = float(np.polyfit(x, np.log(values), 1)[0])
                last = float(np.polyfit(x[-3:], np.log(values[-3:]), 1)[0])
                print(f"{opt.name:5s} steps {steps} {n:6s} slope {slope:+.2f} (last doublings {last:+.2f})  "
                      f"|g|^2 = {a:.3g} r + {b:.3g} r^2   values {[f'{v:.2e}' for v in values]}")


if __name__ == "__main__":
    main()
