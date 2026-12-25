"""Shared harness of the blind check: the engine's numbers through its API, and an independent torch Monte Carlo.

The Monte Carlo never runs the engine's executor: each case has its own plain-torch forward on effective weights
(multiplier x stored), drawn at the entry std the engine's rules give. `engine_numbers` reads those stds, multipliers
and lr factors; `check_forward` ties the plain forward to the shipped `GraphModel` once per case (same weights, same
input, equal logits)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tensor_engine import derive_for, parameterize  # noqa: E402
from tensor_engine.errors import FirstStepRefused  # noqa: E402
from tensor_engine.step_constants import expected_f2, expected_l1, step_constants  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups  # noqa: E402
from tensor_engine.torch_optim import DEFAULT_BETAS  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def hashed_seeds(count: int, block: int) -> list[int]:
    """Hashed torch seeds (consecutive integer seeds give correlated first-step statistics: findings 2026-11-02)."""
    return [int(s) for s in np.random.SeedSequence(block).generate_state(count, np.uint64)]


def engine_model(graph, optimizer, base, ratios):
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer)
    return GraphModel(graph, d, rules, Shape(base, ratios, {})).double(), d, rules


def engine_numbers(model, optimizer) -> dict[str, dict]:
    """Per parameter: effective entry std, forward multiplier and lr factor per unit base lr, at the model's shape."""
    out = {}
    for op in model.graph.ops:
        if op.param is not None and op.param.name not in out:
            name = op.param.name
            out[name] = {"std": model.weight_std(op), "mult": model.multiplier(name)}
    for group in _measuring_param_groups(model, 1.0, 1e-300, optimizer=optimizer, base_betas=DEFAULT_BETAS):
        out[group["name"].rsplit("__", 1)[0]]["lr"] = group["lr"]
    return out


def engine_step(model, optimizer, batch, seq):
    """{parameter: (gain, E||G||_F^2, E||G||_1)} of the engine's first-step constants, or the refusal's text."""
    try:
        sc = step_constants(model, optimizer, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)
    except (FirstStepRefused, Exception) as refusal:  # noqa: BLE001  (every refusal class is reported verbatim)
        return f"{type(refusal).__name__}: {str(refusal)[:160]}"
    return {name: (p.gain, expected_f2(p.law), expected_l1(p.law)) for (name, _), p in sc.params.items()}


def effective_weights(model) -> dict[str, torch.Tensor]:
    """The shipped model's weights as the plain forwards read them: multiplier x stored."""
    return {key.rsplit("__", 1)[0]: model.multiplier(key.rsplit("__", 1)[0]) * p.detach().clone()
            for key, p in model.params.items()}


def draw_weights(shapes: dict[str, tuple], numbers: dict[str, dict]) -> dict[str, torch.Tensor]:
    return {name: (torch.randn(*shape) * numbers[name]["std"]).requires_grad_() for name, shape in shapes.items()}


def mean_se(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def slope(sizes, means, ses=None) -> tuple[float, float]:
    """Least-squares log-log slope of ``means`` against ``sizes`` and its standard error from the points' SEs."""
    x, y = np.log(np.asarray(sizes, float)), np.log(np.asarray(means, float))
    xc = x - x.mean()
    b = float((xc * y).sum() / (xc ** 2).sum())
    if ses is None:
        return b, float("nan")
    rel = np.asarray(ses, float) / np.asarray(means, float)
    return b, float(math.sqrt(((xc * rel) ** 2).sum()) / (xc ** 2).sum())


def first_step_stats(loss_of, weights: dict[str, torch.Tensor], numbers: dict[str, dict], logits_of=None,
                     eta: float = 1e-6) -> dict[str, dict]:
    """One draw's first-step readings per parameter, in the engine's units (stored parameter G_s = mult x G_eff, lr
    factor per unit base lr): ``f2`` = ||G_s||_F^2, ``l1`` = ||G_s||_1 over non-zero entries (a sign step leaves exact
    zeros in place), ``sgd`` = lr f2 and ``adam`` = lr l1 (the first-order loss decrease per unit base lr), ``rms`` the
    stored gradient's RMS, and with ``logits_of`` the RMS change of the logits of that parameter's own SGD / sign
    step per unit base lr (``d_sgd``, ``d_adam``; a finite difference at base lr ``eta``)."""
    names = list(weights)
    loss = loss_of(weights)
    grads = dict(zip(names, torch.autograd.grad(loss, [weights[n] for n in names])))
    out = {}
    before = None if logits_of is None else logits_of(weights).detach()
    for name in names:
        m, lr = numbers[name]["mult"], numbers[name]["lr"]
        g = grads[name] * m
        row = {"f2": float(g.pow(2).sum()), "l1": float(g.abs().sum()), "rms": float(g.pow(2).mean().sqrt())}
        row["sgd"], row["adam"] = lr * row["f2"], lr * row["l1"]
        if logits_of is not None:
            for kind, step in (("d_sgd", g), ("d_adam", torch.sign(g))):
                moved = dict(weights)
                moved[name] = weights[name] - eta * lr * m * step      # effective weight moves by mult x stored step
                with torch.no_grad():
                    row[kind] = float((logits_of(moved) - before).pow(2).mean().sqrt()) / eta
        out[name] = row
    return out


def monte_carlo(run_seed, seeds: list[int]) -> dict[str, dict[str, tuple[float, float]]]:
    """{parameter: {quantity: (mean, SE)}} over the seeds of ``run_seed(seed) -> first_step_stats``."""
    runs = [run_seed(seed) for seed in seeds]
    return {name: {q: mean_se([r[name][q] for r in runs]) for q in runs[0][name]} for name in runs[0]}


def fmt(mean: float, se: float | None = None) -> str:
    return f"{mean:.4g}" if se is None else f"{mean:.4g}±{se:.2g}"
