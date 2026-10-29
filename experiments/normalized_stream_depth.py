"""Validate the shipped normalised residual stream's depth parameterisation.

``--drift`` is the preregistered alpha-half movement study.  For each width and
learning rate it fits ``m_inf + C / sqrt(L)`` and ``a L**b`` on every depth but
the largest, then compares their prediction errors at the held-out largest
depth.  We call the result a finite-depth correction only if its error is at
most half the power-law error, the fitted limit is positive, and increasing
width changes the 256/16 ratio by less than 0.1.  We call it genuine depth
dependence only under the reverse factor-of-two comparison with a nonzero
power whose magnitude exceeds 0.03.  A width effect is reported when the
L=64 or L=256 width-extrapolation changes by more than 0.1 from n=64 to n=512.
Everything else is inconclusive.  These rules were written before the expanded
measurements; no result is selected or fitted into engine rules.

On 2026-10-22, before the expanded grid was available, the held-out rule was
also required to hold in at least 90% of seed bootstraps.  ``bootstrap_fits``
implements that test from the per-seed samples retained by ``drift_measurement``.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Iterable, Sequence
from fractions import Fraction

import numpy as np
import torch
from scipy.special import erf, gammaln, ndtr
from scipy.stats import binom

from experiments.prenorm_depth_alpha import BASE_EPS, BASE_LR, _ms, _slope_with_se
from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.program import LimitModel
from tensor_engine.torch_ops import normalized_residual

D = torch.float64
ARMS = ("alpha_half", "depth_independent_rates", "alpha_one")


def _derive(arm: str):
    scale = None if arm == "alpha_one" else Mono.of(depth="-1/2")
    graph = prenorm_mlp_stack(scale, stream="normalized")
    derivation = derive_for(graph, ADAM, Assumptions())
    if derivation.issues:
        raise RuntimeError("normalised-stream derivation failed: " + "; ".join(derivation.issues))
    rules = parameterize(derivation, ADAM)
    expected = {
        "step": (Mono() if arm != "alpha_one" else Mono.of(depth=-1),
                 Mono.of(depth=Fraction(-1, 2)) if arm != "alpha_one" else Mono.of(depth=-1),
                 Mono.of(depth=Fraction(-1, 2), width=-1) if arm != "alpha_one" else Mono.of(width=-1)),
        "W_a": (Mono.of(width=Fraction(-1, 2)),
                Mono.of(depth=Fraction(-1, 2), width=-1) if arm != "alpha_one" else Mono.of(width=-1),
                Mono.of(depth=Fraction(-1, 2), width=-1) if arm != "alpha_one" else Mono.of(depth=-1, width=-1)),
        "W_b": (Mono.of(width=Fraction(-1, 2)),
                Mono.of(depth=Fraction(-1, 2), width=-1) if arm != "alpha_one" else Mono.of(width=-1),
                Mono.of(depth=Fraction(-1, 2), width=-1) if arm != "alpha_one" else Mono.of(depth=-1, width=-1)),
    }
    for name, (init, lr, eps) in expected.items():
        actual = rules[name]
        assert (actual.init_std, actual.lr, actual.eps) == (init, lr, eps), (
            name, actual.init_std, actual.lr, actual.eps)
    return graph, derivation, rules


def build_case(n: int, depth: int, seed: int, arm: str, base_lr: float = BASE_LR):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    graph, derivation, rules = _derive(arm)
    shape = Shape({"in": 1, "d_model": 1, "d_ff": 1, "out": 1},
                  {"width": float(n), "depth": float(depth)}, {"stream": 1})
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, rules, shape).to(D)
    groups = param_groups(model, base_lr, BASE_EPS, optimizer=ADAM)
    for group in groups:
        base = group["name"].rsplit("__", 1)[0]
        if base in {"W_e", "W_out"}:
            group["lr"] = 0.0
        elif arm == "depth_independent_rates" and base in {"step", "W_a", "W_b"}:
            group["lr"] *= depth ** 0.5
    return model, torch.ones(1, 1, 1, dtype=D), groups, rules


def _forward(model, x, *, record=False):
    (loss,), recorded = model(None, inputs={"x": x}, record=record)
    return -loss.squeeze(), recorded


def _states(recorded):
    return [recorded["embed_norm"][0], *recorded["res"]]


def _block_values(model, layer, value):
    block, = model.blocks.values()
    values = {block.stream: value}
    for op in block.ops:
        model._run(op, values, layer, None)
    return {tensor.name: result for tensor, result in values.items()}


def _step(model, x, optimizer, *, record=False):
    """One optimizer step on the objective; returns the forward's record (taken before the step)."""
    objective, recorded = _forward(model, x, record=record)
    optimizer.zero_grad()
    objective.backward()
    optimizer.step()
    return recorded


def _one_step(model, x, optimizer):
    old_model = copy.deepcopy(model)
    old_recorded = _step(model, x, optimizer, record=True)
    old_states = [state.detach().clone() for state in _states(old_recorded)]
    with torch.no_grad():
        _, new_recorded = _forward(model, x, record=True)
        new_states = _states(new_recorded)
        branch_changes, contributions = [], []
        for layer, state in enumerate(old_states[:-1]):
            old_values = _block_values(old_model, layer, state)
            new_values = _block_values(model, layer, state)
            branch_changes.append((_ms(new_values["branch_norm"] - old_values["branch_norm"])) ** 0.5)
            contributions.append(new_values["res"] - old_values["res"])
        coherence = _ms(sum(contributions)) / sum(_ms(z) for z in contributions) / len(contributions)
    return old_states, new_states, float(np.mean(branch_changes)), coherence


def run_case(n: int, depth: int, seed: int, arm: str, lr_factor: float = 1.0, base_lr: float = BASE_LR):
    model, x, groups, _ = build_case(n, depth, seed, arm, base_lr)
    for group in groups:
        group["lr"] *= lr_factor
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    (*_, initial), (*_, after_one), own_change, coherence = _one_step(model, x, optimizer)
    _, (*_, after_two), _, _ = _one_step(model, x, optimizer)
    return {
        "movement_1": _ms(after_one - initial) ** 0.5,
        "movement_2": _ms(after_two - initial) ** 0.5,
        "own_change": own_change,
        # Coherence of blocks' own fixed-input output changes, not propagated contributions to h_L.
        "local_coherence_over_L": coherence,
    }


def width_limit_movement(depth: int, base_lr: float, seed: int = 0,
                         virtual: int = 128, sample: int = 512) -> float:
    """First-step final-stream movement in the shipped Tensor Programs width limit."""
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"), stream="normalized")
    graph.freeze("W_e")
    graph.freeze("W_out")
    derivation = derive_for(graph, ADAM, Assumptions())
    if derivation.issues:
        raise RuntimeError("normalised-stream limit derivation failed: " + "; ".join(derivation.issues))
    rules = parameterize(derivation, ADAM)
    model = LimitModel(graph, derivation, rules, ADAM,
                       {"in": 1, "d_model": 1, "d_ff": 1, "out": 1}, {"stream": 1},
                       {"depth": float(depth)}, base_lr=base_lr, base_eps=BASE_EPS,
                       virtual=virtual, sample=sample, seed=seed)
    x = torch.ones(1, 1, 1, dtype=D)
    trace = model.train(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long), 1,
                        inputs={"x": x}, loss_grads={"W_out": -torch.ones(1, 1, 1, dtype=D)})
    return trace.movement_rms(("res", depth - 1), 0, 1)


def movement_profile(n: int, depth: int, seed: int, base_lr: float) -> np.ndarray:
    """Shipped alpha-half path: RMS change of every stream state h_0..h_L after one step, per unit base lr."""
    model, x, groups, _ = build_case(n, depth, seed, "alpha_half", base_lr)
    old, new, _, _ = _one_step(model, x, EngineOptimizer(groups, betas=(0.9, 0.99)))
    return np.array([_ms(after - before) ** 0.5 / base_lr for before, after in zip(old, new, strict=True)])


REPLACEMENTS = ("branch_rms", "branch_rms_relu", "branch_rms_wb", "branch_projection", "stream_rms", "stream_projection",
                "overlaps")


def parameters(model) -> dict[str, torch.Tensor]:
    """A ``build_case`` model's parameters by name (``W_a__0``, ...), detached."""
    return {name.removeprefix("params."): value.detach() for name, value in model.named_parameters()}


def init_parameters(n: int, depth: int, seed: int) -> dict[str, torch.Tensor]:
    """Parameters with a ``build_case`` alpha-half model's layout and init law (W_a, W_b ~ N(0, 1/n), steps 1), from a
    generator seeded by (n, depth, seed). The first sign step depends on W_e and W_out only through their directions."""
    generator = torch.Generator().manual_seed(int(np.random.SeedSequence([n, depth, seed]).generate_state(1)[0]))

    def normal(*shape, std=1.0):
        return std * torch.randn(*shape, generator=generator, dtype=D)
    params = {"W_e__0": normal(n, 1), "W_out__0": normal(1, n)}
    for l in range(depth):
        params |= {f"W_a__{l}": normal(n, n, std=n ** -0.5), f"W_b__{l}": normal(n, n, std=n ** -0.5),
                   f"step__{l}": torch.ones(n, dtype=D)}
    return params


def _rms(x):
    return x.pow(2).mean(0).sqrt()


def _project(x, unit, keep: bool):
    """x without its component along the unit-RMS vector ``unit``, or x itself if ``keep``."""
    return x if keep else x - unit * (unit @ x) / len(x)


def _branch_rms(layer, replace):
    """RMS b = sqrt(X Y / 2), X = 2 RMS(relu a)^2 (the active units) and Y = RMS(b)^2 / RMS(relu a)^2 (W_b's chi^2):
    "branch_rms" sets both to their width limit 1, "branch_rms_relu" / "branch_rms_wb" only X / Y."""
    if not replace & {"branch_rms", "branch_rms_relu", "branch_rms_wb"}:
        return _rms(layer["b"])
    relu_square = _rms(torch.relu(layer["a"])) ** 2
    x = 1.0 if replace & {"branch_rms", "branch_rms_relu"} else 2 * relu_square
    y = 1.0 if replace & {"branch_rms", "branch_rms_wb"} else _rms(layer["b"]) ** 2 / relu_square
    return (x * y / 2) ** 0.5


def _sign_step_record(params, depth: int, replace=frozenset()):
    """Forward of an alpha-half model (parameters by name) and the signs of its first sign step, with the gradient's
    finite-n RMS and projections replaced as named in ``replace`` (``linear_movement``): per-layer records and h_L."""
    s = depth ** -0.5
    rho = ((1 - s) ** 2 + s ** 2) ** 0.5
    h = params["W_e__0"][:, 0] / _rms(params["W_e__0"][:, 0])
    layers = []
    for l in range(depth):
        a = params[f"W_a__{l}"] @ h
        b = params[f"W_b__{l}"] @ torch.relu(a)
        u = b / _rms(b)
        v = h + s * params[f"step__{l}"] * (u - h)
        layers.append({"h": h, "a": a, "u": u, "b": b, "v": v})
        h = v / _rms(v)
    g = -params["W_out__0"][0]                          # gradient of the objective -W_out h_L
    for l in reversed(range(depth)):
        layer, after = layers[l], layers[l + 1]["h"] if l + 1 < depth else h
        g_v = _project(g, after, "stream_projection" in replace) / (
            rho if "stream_rms" in replace else _rms(layer["v"]))
        g_b = _project(s * params[f"step__{l}"] * g_v, layer["u"], "branch_projection" in replace) / _branch_rms(
            layer, replace)
        g_a = (layer["a"] > 0) * (params[f"W_b__{l}"].T @ g_b)
        layer |= {"sign_b": torch.sign(g_b), "sign_a": torch.sign(g_a),
                  "sign_step": torch.sign((layer["u"] - layer["h"]) * g_v)}
        g = (1 - s * params[f"step__{l}"]) * g_v + params[f"W_a__{l}"].T @ g_a
    return layers, h


def linear_movement(params, depth: int, replace: Iterable[str] = (),
                    where: Iterable[str] = ("tangent", "gradient")) -> np.ndarray:
    """First-order (lr -> 0) RMS change of h_0..h_L per unit base lr of an alpha-half model (``parameters`` of a
    ``build_case`` model, or ``init_parameters``), by hand: forward, gradient signs, tangent of the sign step.
    ``replace`` swaps finite-n quantities for their width limits: the branch RMS (1/sqrt 2, or one of its factors,
    ``_branch_rms``), the stream RMS (rho) and their projections, in the tangent and/or the gradient (``where``);
    "overlaps" the tangent's step overlaps <sign h, h>/n = sqrt(2/pi) and mean relu = 1/sqrt(2 pi)."""
    replace, where = set(replace), set(where)
    unknown, places = replace - set(REPLACEMENTS), where - {"tangent", "gradient"}
    if unknown or places:
        raise ValueError(f"unknown replacements {sorted(unknown)} or places {sorted(places)}")
    layers, h = _sign_step_record(params, depth, replace if "gradient" in where else set())
    if "tangent" not in where:
        replace &= {"overlaps"}
    n = h.shape[0]
    s = depth ** -0.5
    rho = ((1 - s) ** 2 + s ** 2) ** 0.5

    dh, profile = torch.zeros(n, dtype=D), [0.0]
    for l, layer in enumerate(layers):
        overlap = (2 / np.pi) ** 0.5 if "overlaps" in replace else layer["h"].abs().mean()
        mean_relu = (2 * np.pi) ** -0.5 if "overlaps" in replace else torch.relu(layer["a"]).mean()
        da = params[f"W_a__{l}"] @ dh - s * overlap * layer["sign_a"]           # dW_a = -(s/n) sign_a sign(h)^T
        db = params[f"W_b__{l}"] @ ((layer["a"] > 0) * da) - s * mean_relu * layer["sign_b"]
        du = _project(db, layer["u"], "branch_projection" in replace) / _branch_rms(layer, replace)
        step = params[f"step__{l}"]
        dv = dh + s * step * (du - dh) - s * s * layer["sign_step"] * (layer["u"] - layer["h"])
        after = layers[l + 1]["h"] if l + 1 < depth else h
        dh = _project(dv, after, "stream_projection" in replace) / (
            rho if "stream_rms" in replace else _rms(layer["v"]))
        profile.append(float(_rms(dh)))
    return np.array(profile)


def linear_movements(n: int, depth: int, seeds: Iterable[int], cases: Sequence[dict]) -> np.ndarray:
    """``linear_movement`` of h_L, shape (cases, seeds), on one ``build_case`` model per seed; each case holds
    ``linear_movement``'s keyword arguments (``replace``, ``where``)."""
    seeds = list(seeds)
    moves = np.zeros((len(cases), len(seeds)))
    for column, seed in enumerate(seeds):
        params = parameters(build_case(n, depth, seed, "alpha_half")[0])
        for row, case in enumerate(cases):
            moves[row, column] = linear_movement(params, depth, **case)[-1]
    return moves


def branch_rms_samples(n: int, depth: int, seeds: Iterable[int], cases: Sequence[dict]) -> dict[str, np.ndarray]:
    """On ``init_parameters`` models: "moves", ``linear_movement`` of h_L for no replacement and then each case (rows;
    keyword arguments of ``linear_movement``), and each layer's branch RMS factors "X" = 2 RMS(relu a)^2 and
    "Y" = RMS(b)^2 / RMS(relu a)^2 (seeds x depth), for ``control_variate_drop``."""
    seeds = list(seeds)
    moves, x, y = np.zeros((len(cases) + 1, len(seeds))), np.zeros((len(seeds), depth)), np.zeros((len(seeds), depth))
    for column, seed in enumerate(seeds):
        params = init_parameters(n, depth, seed)
        for row, case in enumerate([{}, *cases]):
            moves[row, column] = linear_movement(params, depth, **case)[-1]
        for l, layer in enumerate(_sign_step_record(params, depth)[0]):
            relu_square = float(_rms(torch.relu(layer["a"])) ** 2)
            x[column, l], y[column, l] = 2 * relu_square, float(_rms(layer["b"]) ** 2) / relu_square
    return {"moves": moves, "X": x, "Y": y}


def control_variate_drop(samples: dict[str, np.ndarray], case: int, width: int, depth: int) -> tuple[float, float]:
    """n (E m^2 - E m_case^2) / m_inf^2 (case >= 1, a row of ``branch_rms_samples``) and its SE, with each layer's
    X^-1/2, X^-1, Y^-1/2, Y^-1 as control variates about their exact means at `width`
    (``branch_factor_inverse_moments``); the coefficients are fitted by least squares."""
    moves = samples["moves"]
    drop = width * (moves[0] ** 2 - moves[case] ** 2) / movement_slope_recursion(depth)[-1] ** 2
    exact = branch_factor_inverse_moments(width)
    controls = np.hstack([samples[name] ** -power - (1 + exact[name][index] / width)
                          for name in ("X", "Y") for index, power in enumerate((0.5, 1.0))])
    coefficients = np.linalg.lstsq(np.c_[np.ones(len(drop)), controls], drop, rcond=None)[0]
    adjusted = drop - controls @ coefficients[1:]
    return float(adjusted.mean()), float(adjusted.std(ddof=1) / len(adjusted) ** 0.5)


def sign_step_movements(params, depth: int, lrs: Sequence[float], flips: bool = True) -> np.ndarray:
    """RMS change of h_L per unit |lr| after the first sign step, exactly, at each base lr of either sign (a negative lr
    is the step of the model with W_out flipped). ``flips=False`` keeps the init ReLU masks after the step."""
    layers, h_last = _sign_step_record(params, depth)
    n = h_last.shape[0]
    s = depth ** -0.5
    lrs = torch.as_tensor(lrs, dtype=D)
    h = layers[0]["h"][:, None].expand(n, len(lrs))
    for l, layer in enumerate(layers):
        a = params[f"W_a__{l}"] @ h - (s / n) * lrs * layer["sign_a"][:, None] * (torch.sign(layer["h"]) @ h)
        active = (layer["a"] > 0).to(D)
        r = torch.relu(a) if flips else active[:, None] * a
        b = params[f"W_b__{l}"] @ r - (s / n) * lrs * layer["sign_b"][:, None] * (active @ r)
        u = b / _rms(b)
        v = h + s * (params[f"step__{l}"][:, None] - s * lrs * layer["sign_step"][:, None]) * (u - h)
        h = v / _rms(v)
    return (_rms(h - h_last[:, None]) / lrs.abs()).numpy()


def kink_samples(n: int, depth: int, seeds: Iterable[int], lrs: Sequence[float], flips: bool = True) -> np.ndarray:
    """Squared final-stream movements per unit lr on ``init_parameters`` models, shape (1 + 2 len(lrs), seeds): the
    lr -> 0 limit (``linear_movement``), then each lr, then each -lr."""
    lrs = list(lrs)
    columns = []
    for seed in seeds:
        params = init_parameters(n, depth, seed)
        moved = sign_step_movements(params, depth, lrs + [-lr for lr in lrs], flips)
        columns.append(np.r_[linear_movement(params, depth)[-1], moved] ** 2)
    return np.array(columns).T


def symmetric_kink_fit(samples: np.ndarray, lrs: Sequence[float], resamples: int = 1000, seed: int = 0) -> dict:
    """Fit y(lr) = (E[m^2(lr) + m^2(-lr)] / (2 E m0^2) - 1) / (2 lr) = k + (k^2/2 + j) lr + O(lr^2), for
    m = |lr| slope (1 + k |lr| + j lr^2 + ...), as a quadratic in lr by GLS on the seed-bootstrap covariance of the y
    (``kink_samples`` rows). Averaging +-lr cancels the odd terms in expectation (flipping W_out flips lr). j_se is the
    SE of the lr coefficient; k's uncertainty in k^2/2 is neglected (about 0.5% of it)."""
    lrs = np.asarray(lrs, dtype=float)
    count = len(lrs)

    def slopes(sample):
        means = sample.mean(axis=1)
        return ((means[1:count + 1] + means[count + 1:]) / (2 * means[0]) - 1) / (2 * lrs)

    rng = np.random.default_rng(seed)
    y = slopes(samples)
    boot = np.array([slopes(samples[:, rng.integers(0, samples.shape[1], samples.shape[1])])
                     for _ in range(resamples)])
    design = np.vander(lrs, 3, increasing=True)
    weight = np.linalg.inv(np.cov(boot, rowvar=False))
    covariance = np.linalg.inv(design.T @ weight @ design)
    (k, slope, _), (k_se, slope_se, _) = covariance @ design.T @ weight @ y, np.sqrt(np.diag(covariance))
    return {"k": float(k), "k_se": float(k_se), "j": float(slope - k * k / 2), "j_se": float(slope_se)}


def flip_free_remainder(samples: np.ndarray, lr: float, depth: int) -> tuple[float, float]:
    """j_x and its delta-method SE from ``kink_samples(n, depth, seeds, [lr], flips=False)``: the lr^2 coefficient of
    E m^2 / E m0^2 over the +-lr average, (R - 1) / (2 lr^2), plus (3/8) slope^2 with the width-limit slope
    (``movement_slope_recursion``); at finite n it carries that width's O(1/n) shift."""
    ratio, error = ratio_of_means((samples[1] + samples[2]) / 2, samples[0])
    slope = movement_slope_recursion(depth)[-1]
    return float((ratio - 1) / (2 * lr * lr) + 3 / 8 * slope ** 2), float(error / (2 * lr * lr))


def paired_movements(n: int, depth: int, seeds: Iterable[int], base_lrs: Sequence[float]) -> np.ndarray:
    """First-step movement of h_L, shape (rates, seeds); every seed builds one model per rate, same init."""
    seeds = list(seeds)
    return np.array([[movement_profile(n, depth, seed, lr)[-1] * lr for seed in seeds] for lr in base_lrs])


def ratio_of_means(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float, float]:
    """E[numerator] / E[denominator] over paired samples and its delta-method standard error."""
    if numerator.shape != denominator.shape or numerator.ndim != 1:
        raise ValueError("paired 1-D samples of equal length required")
    ratio = numerator.mean() / denominator.mean()
    residual = numerator - ratio * denominator
    return float(ratio), float(residual.std(ddof=1) / len(residual) ** 0.5 / denominator.mean())


def kink_fit(moves: np.ndarray, base_lrs: Sequence[float], small_lr: float = 0.01, resamples: int = 1000,
             seed: int = 0) -> dict[str, float]:
    """Fit y_i = (r_i - 1) / (lr_i - lr_0) = k + j (lr_i + lr_0), r_i the ratio of mean movements per unit lr against the
    first rate (``paired_movements`` rows), by GLS on the seed-bootstrap covariance of y; also the j-free GLS constant k
    over the rates <= `small_lr`."""
    lrs = np.asarray(base_lrs, dtype=float)

    def slopes(sample):
        per_lr = sample.mean(axis=1) / lrs
        return (per_lr[1:] / per_lr[0] - 1) / (lrs[1:] - lrs[0])

    rng = np.random.default_rng(seed)
    y = slopes(moves)
    boot = np.array([slopes(moves[:, rng.integers(0, moves.shape[1], moves.shape[1])]) for _ in range(resamples)])

    def gls(design, rows):
        weight = np.linalg.inv(np.atleast_2d(np.cov(boot[:, rows], rowvar=False)))
        covariance = np.linalg.inv(design.T @ weight @ design)
        return covariance @ design.T @ weight @ y[rows], np.sqrt(np.diag(covariance))

    rows = np.arange(len(y))
    (k, j), (k_se, j_se) = gls(np.c_[np.ones(len(y)), lrs[1:] + lrs[0]], rows)
    small = rows[lrs[1:] <= small_lr]
    (k_small,), (k_small_se,) = gls(np.ones((len(small), 1)), small)
    return {"k": float(k), "k_se": float(k_se), "j": float(j), "j_se": float(j_se),
            "k_small": float(k_small), "k_small_se": float(k_small_se)}


def inverse_width_fit(widths: Sequence[float], values: Sequence[float], errors: Sequence[float]) -> dict[str, float]:
    """Weighted least squares values = a + b / width: a, b, their standard errors and the chi^2 (dof = points - 2)."""
    values = np.asarray(values, dtype=float)
    design = np.stack([np.ones(len(widths)), 1 / np.asarray(widths, dtype=float)], axis=1)
    weights = 1 / np.asarray(errors, dtype=float) ** 2
    covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
    a, b = covariance @ design.T @ (weights * values)
    chi2 = float((weights * (values - design @ [a, b]) ** 2).sum())
    return {"a": float(a), "b": float(b), "a_se": float(covariance[0, 0] ** 0.5),
            "b_se": float(covariance[1, 1] ** 0.5), "chi2": chi2}


def _abs_product_moment(q):
    """E|X||Y| for standard jointly Gaussian X, Y with correlation q."""
    return (2 / np.pi) * (np.sqrt(1 - q * q) + q * np.arcsin(q))


_SIGN_SOURCE = 3 / np.sqrt(np.pi) * np.sqrt(2 / np.pi)   # E[G (1/sqrt(pi) + |Z - H|) sign G'] / E[G G']
_DENSITY0 = 1 / np.sqrt(2 * np.pi)                        # standard normal density at 0
_STEP_OVERLAP = np.sqrt(2 / np.pi)                        # E|H|: <sign h, h> / n in the W_a step


def _half_normal_rule(nodes: int = 96):
    """Nodes and weights for E[f(|Q|)], Q standard normal (Gauss-Legendre on [0, 12])."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    x = 6 * (x + 1)
    return x, 6 * w * 2 * _DENSITY0 * np.exp(-x ** 2 / 2)


_HALF_NODES, _HALF_WEIGHTS = _half_normal_rule()


SCALES = ("branch", "stream", "step", "backward")


def _first_step_variances(depth: int, shifts=None, scales=None):
    """E dH_k^2 / lr^2 (k = 0..L) and the Z-dot coefficients c_k / lr of the first-order width-limit recursion.

    `shifts(l, variance_l, c_l)` returns layer l's additions given its input moments: to its coefficient on G_{l+1},
    to its fresh noise variance, and the relative change of its W_b sign-step amplitude (mean relu); default none.
    `scales` maps names in SCALES to per-layer factors (default 1) on the tangent's branch amplitude (1/RMS b), stream
    amplitude (1/RMS v) and step term (RMS of u - h), and on the gradient's branch amplitude,
    G_l ~ A G_{l+1} + backward_l B X_l."""
    scales = scales or {}
    if set(scales) - set(SCALES):
        raise ValueError(f"unknown scales {sorted(set(scales) - set(SCALES))}")
    branch, stream, step, backward = (np.asarray(scales.get(name, np.ones(depth)), dtype=float) for name in SCALES)
    s = depth ** -0.5
    rho = np.sqrt((1 - s) ** 2 + s ** 2)
    a, b = (1 - s) / rho, s / rho
    mix = np.hypot(a, backward * b)
    a_back, b_back = a / mix, backward * b / mix               # G_l = a_back_l G_{l+1} + b_back_l X_l, unit variance
    b_above = np.r_[b_back[1:], b]              # X_{l+1}'s weight in G_{l+1} (c_L: as for a unit layer above)
    prefix = np.r_[1.0, np.cumprod(a_back)]
    sign_amp = s ** 2 / rho
    stein = np.sqrt(2) / np.pi                  # E[G sign G'] / (E[G G'] sqrt(pi)); E|Z - H| = 2 / sqrt(pi)
    k = np.arange(depth)
    g, p, q, reach = (np.zeros(depth) for _ in range(4))   # per layer: G, W_b-sign, step-sign coefficients; transport
    c = np.zeros(depth + 1)
    variance = np.zeros(depth + 1)
    coherent = fresh = 0.0
    for i in range(depth):
        gamma_shift, noise_shift, sign_shift = shifts(i, variance[i], c[i]) if shifts else (0.0, 0.0, 0.0)
        gamma = c[i] - stein * s + gamma_shift
        sign_branch = branch[i] * (1 + sign_shift)
        g[i] = stream[i] * branch[i] * b * gamma
        p[i], q[i] = stream[i] * sign_branch * sign_amp, stream[i] * step[i] * sign_amp
        noise = variance[i] + 2 * c[i] ** 2 - 4 * stein * c[i] * s + 2 / np.pi * s ** 2 + noise_shift
        fresh = (stream[i] * a) ** 2 * fresh + (stream[i] * branch[i] * b) ** 2 * noise
        lag = i - k[:i]
        r = prefix[i + 1] / prefix[k[:i] + 1]                  # E[G_{k+1} G_{i+1}]
        abs_dz = 2 * _abs_product_moment((a ** lag - a ** (lag - 1) * b) / 2)
        cross = (g[:i] * g[i] * r - (g[:i] * (p[i] + 2 * q[i]) + g[i] * (p[:i] + 2 * q[:i])) * stein * r
                 + (p[:i] * p[i] / np.pi + 2 * (p[:i] * q[i] + q[:i] * p[i]) / np.pi + q[:i] * q[i] * abs_dz)
                 * (2 / np.pi) * np.arcsin(r))
        own = (g[i] ** 2 - 2 * g[i] * (p[i] + 2 * q[i]) * stein + p[i] ** 2 / np.pi + 4 * p[i] * q[i] / np.pi
               + 2 * q[i] ** 2)
        coherent = (stream[i] * a) ** 2 * coherent + 2 * stream[i] * a * reach[:i] @ cross + own
        reach[:i] *= stream[i] * a
        reach[i] = 1.0
        variance[i + 1] = fresh + coherent
        c[i + 1] = stream[i] * (a * a_back[i] * b_above[i] / b_back[i] * c[i]
                                + b * b_above[i] * (branch[i] * gamma - stein * s * (sign_branch + 2 * step[i])))
    return variance, c


def movement_slope_recursion(depth: int) -> np.ndarray:
    """Width-limit d RMS(h_k change) / d base_lr after the first (sign) Adam step, k = 0..L, for the alpha-half arm.

    Exact first-order Gaussian (Z-dot) calculus of the derivation in docs/research/hdepth_one_step.md, O(L^2).
    """
    return np.sqrt(_first_step_variances(depth)[0])


def _standardised(mean, var):
    """sd, phi(mean / sd) and erf(mean / (sd sqrt 2)) for N(mean, var); var = 0 is a point mass (phi 0, erf sign)."""
    sd = np.sqrt(var)
    positive = sd > 0
    theta = np.divide(mean, sd, out=np.zeros(np.broadcast(mean, sd).shape), where=positive)
    density = np.where(positive, _DENSITY0 * np.exp(-theta ** 2 / 2), 0.0)
    return sd, density, np.where(positive, erf(theta / np.sqrt(2)), np.sign(mean))


def _normal_abs_moment(mean, var, power: int):
    """E|mean + N(0, var)|**power for power 1 or 3; var may be 0."""
    sd, density, odd = _standardised(mean, var)
    if power == 1:
        return 2 * sd * density + mean * odd
    if power == 3:
        return 2 * sd * density * (2 * var + mean ** 2) + mean * (3 * var + mean ** 2) * odd
    raise ValueError("power must be 1 or 3")


def _relu_square_odd(mean, var):
    """E relu(mean + N)^2 - E relu(-mean + N)^2 for N ~ N(0, var); var may be 0."""
    sd, density, odd = _standardised(mean, var)
    return (mean ** 2 + var) * odd + 2 * mean * sd * density


def _kink_terms(variance: np.ndarray, c: np.ndarray, s: float):
    """Per layer, per unit lr: the |lr| coefficients of the ReLU-kink shifts of the G_{l+1} coefficient and of the
    fresh noise variance, from the first-order input variances E dH_l^2 / lr^2 and Z-dot coefficients c_l / lr.

    An active unit moves by lr D, D = N + sqrt(2) c Q - s sqrt(2/pi) sign Q (N ~ N(0, variance), Q standard normal);
    an inactive one by lr N. Units crossing zero lower the Stein coefficient E[relu(U') Q] by the smooth part
    sqrt(2) c P(U > 0 > U') and change the jump at Q = 0; their squares change E(relu(U') - relu(U))^2.
    """
    mean = np.sqrt(2) * c[:, None] * _HALF_NODES - s * _STEP_OVERLAP     # D given Q > 0; D is symmetric
    var = variance[:, None]
    abs_move = _normal_abs_moment(mean, var, 1) @ _HALF_WEIGHTS
    cube_move = _normal_abs_moment(mean, var, 3) @ _HALF_WEIGHTS
    gamma = (-c * abs_move * _DENSITY0
             + np.sqrt(2) * _relu_square_odd(s * _STEP_OVERLAP, variance) / (4 * np.pi))
    noise = 2 * _DENSITY0 * (_normal_abs_moment(0.0, variance, 3) / 6 - cube_move / 3)
    return gamma, noise


def movement_kink_coefficient(depth: int) -> np.ndarray:
    """k_l (l = 1..L) in m_l(lr) = lr slope_l (1 + k_l |lr| + O(lr^2)) for the first sign step, width limit.

    Heuristic Z-dot calculus, batch 1 (docs/research/hdepth_one_step.md, "Closed form of the drift"). Flipping the
    readout flips the step, so m^2 is even in lr and its |lr|^3 term comes only from the ReLU kinks (`_kink_terms`).
    The recursion is quadratic in its coefficients and linear in its noise, so its variance is a quadratic polynomial
    in the kink scale and the central difference below is the exact derivative. O(L^2).
    """
    variance, c = _first_step_variances(depth)
    gamma, noise = _kink_terms(variance[:-1], c[:-1], depth ** -0.5)
    up, down = (_first_step_variances(depth, lambda l, *_: (sign * gamma[l], sign * noise[l], 0.0))[0]
                for sign in (1, -1))
    return (up - down)[1:] / (4 * variance[1:])


FLIP_TERMS = ("kinked_inputs", "mean_relu")


def movement_flip_curvature(depth: int, step: float = 1e-3, terms: Iterable[str] = FLIP_TERMS) -> float:
    """The ReLU-flip part of j in m_L(lr) = |lr| slope_L (1 + k_L |lr| + j_L lr^2 + ...), width limit (heuristic Z-dot,
    batch 1): (P - k^2) / 2, P the lr^2 coefficient of m_L^2 / (lr slope_L)^2 with every layer's kink shifts
    (`_kink_terms`) taken at its kinked input moments and the active units' flips raising the W_b step's mean relu by
    lr^2 E D^2 / 4 (relative; E relu(U + w) - E[U + w; U > 0] = phi(0) w^2 / 2 for w < 0). The rest of j is the final
    normalisation's -(3/8) slope_L^2 and the flip-free remainder (docs/research/hdepth_one_step.md). `terms` drops
    "kinked_inputs" (kink shifts at the first-order input moments instead) or "mean_relu", for ablations. Central
    differences in lr with `step`; their error is O(step^2)."""
    terms = set(terms)
    if terms - set(FLIP_TERMS):
        raise ValueError(f"unknown terms {sorted(terms - set(FLIP_TERMS))}")
    s = depth ** -0.5
    e = s * _STEP_OVERLAP
    first_order = _first_step_variances(depth)

    def kinked(lr):
        def shifts(layer, variance, c):
            if "kinked_inputs" not in terms:
                variance, c = first_order[0][layer], first_order[1][layer]
            gamma, noise = _kink_terms(np.array([variance]), np.array([c]), s)
            move = variance + 2 * c * c + e * e - 4 * c * e / np.sqrt(np.pi)          # E D^2
            return lr * gamma[0], lr * noise[0], lr * lr * move / 4 * ("mean_relu" in terms)
        return _first_step_variances(depth, shifts)[0][-1]

    base, up, down = kinked(0.0), kinked(step), kinked(-step)
    k = (up - down) / (4 * step * base)
    return float(((up + down - 2 * base) / (2 * step * step * base) - k * k) / 2)


def branch_factor_inverse_moments(width: int | None) -> dict[str, tuple[float, float]]:
    """n (E F^-1/2 - 1) and n (E F^-1 - 1) for the factors of 2 RMS(b)^2 = X Y: X = 2 chi2_K / n with K ~ Bin(n, 1/2)
    active units and Y = chi2_n / n; exact at `width` (K >= 3, the rest has probability below 2^-n n^2), leading order
    if None."""
    if width is None:
        return {"X": (15 / 8, 5.0), "Y": (3 / 4, 2.0)}
    active = np.arange(3, width + 1)
    weights = binom.pmf(active, width, 0.5)
    weights /= weights.sum()

    def inverse(dof, power):          # E[chi2_dof^-power]
        return np.exp(gammaln(dof / 2 - power) - gammaln(dof / 2)) / 2 ** power

    x = weights @ inverse(active, 0.5) * (width / 2) ** 0.5, weights @ inverse(active, 1.0) * width / 2
    y = inverse(width, 0.5) * width ** 0.5, inverse(width, 1.0) * width
    return {"X": (width * (x[0] - 1), width * (x[1] - 1)), "Y": (width * (y[0] - 1), width * (y[1] - 1))}


def _branch_factor_moments(width: int | None, factor: str = "XY") -> tuple[float, float, float]:
    """n E[a - a'], n E[(a - 1)^2 - (a' - 1)^2] and n E[(a - a')(a - 1)] for the branch factor a = (X Y)^-1/2 when the
    named factors ("XY", "X" or "Y") are replaced by 1, leaving a' (1, Y^-1/2 or X^-1/2)."""
    if factor not in ("XY", "X", "Y"):
        raise ValueError(f"unknown factor {factor!r}")
    moments = branch_factor_inverse_moments(width)
    eps = 0.0 if width is None else 1 / width
    if factor == "XY":
        (x1, x2), (y1, y2) = moments["X"], moments["Y"]
        square = x2 + y2 + x2 * y2 * eps - 2 * (x1 + y1 + x1 * y1 * eps)
        return x1 + y1 + x1 * y1 * eps, square, square
    (r1, r2), (k1, k2) = moments[factor], moments["Y" if factor == "X" else "X"]    # replaced, kept
    return ((1 + k1 * eps) * r1, r2 + k2 * r2 * eps - 2 * r1 - 2 * k1 * r1 * eps,
            r2 - 2 * r1 + eps * (k2 * r2 - k1 * r1 - k2 * r1))


def finite_width_offsets(depth: int, width: int | None = None, step: float = 1e-3,
                         factor: str = "XY") -> dict[str, float]:
    """Layer-local delta method (heuristic Z-dot, batch 1) for the O(1/n) offset of E m_L^2 at lr -> 0: n times the
    drop of E m_L^2 / m_inf^2 when ``linear_movement`` replaces one finite-n RMS by its width limit: the branch RMS in
    the tangent ("branch_tangent") or the gradient ("branch_gradient"), the stream RMS in the tangent ("stream_tangent";
    in the gradient it rescales every lower gradient and drops nothing).

    Per layer, 1/(sqrt 2 RMS b) = (X Y)^-1/2, X = 2 |relu a|^2 / n (variance 5/n), Y = |b|^2 / (n RMS(relu a)^2)
    (2/n): mean 1 + 21/(8n), variance 7/(4n), one variable in the tangent and the gradient. Through the mask, X
    covaries with every mask-weighted average E[M f], relatively 1/n for f free of U and 3/n for the mean relu, so the
    variable covaries with the log amplitudes of the fresh noise, the G coefficient, the W_b sign step and the
    gradient's |M Q| by -1/4, -1/2, -3/2, -1/4 over n. rho / RMS v = (1 + 2 s (1 - s) cos(h, u) / rho^2)^-1/2 with
    E cos^2 = 1/n covaries with the step term's RMS sqrt(1 - cos). `width`: the branch factor's moments exact at that
    width (`_branch_factor_moments`), the rest at leading order. `factor` "X" or "Y" replaces only that factor of the
    branch RMS (``linear_movement``'s "branch_rms_relu" / "branch_rms_wb"); the mask covariances go with X. Central
    differences with `step`."""
    s = depth ** -0.5
    rho2 = (1 - s) ** 2 + s ** 2
    tilt = 4 * s * s * (1 - s) ** 2 / rho2 ** 2           # n E x^2, rho / RMS v = (1 + x)^-1/2
    stein = np.sqrt(2) / np.pi

    def variance(layer, **moves):
        def shifts(l, variance_l, c_l):
            if l != layer:
                return 0.0, 0.0, 0.0
            noise = variance_l + 2 * c_l ** 2 - 4 * stein * c_l * s + 2 / np.pi * s ** 2
            return (moves.get("gamma", 0.0) * (c_l - stein * s), ((1 + moves.get("noise", 0.0)) ** 2 - 1) * noise,
                    moves.get("sign", 0.0))
        scales = {name: 1 + moves.get(name, 0.0) * (np.arange(depth) == layer) for name in SCALES}
        return _first_step_variances(depth, shifts, scales)[0][-1]

    def derivative(layer, x, y=None):
        if y is None:
            return (variance(layer, **{x: step}) - variance(layer, **{x: -step})) / (2 * step)
        if x == y:
            return (variance(layer, **{x: step}) + variance(layer, **{x: -step}) - 2 * variance(layer)) / step ** 2
        return sum(i * j * variance(layer, **{x: i * step, y: j * step}) for i in (1, -1) for j in (1, -1)) / (
            4 * step * step)

    mean, square, cross = _branch_factor_moments(width, factor)
    masked = factor != "Y"
    covariances = {"noise": -1 / 4, "gamma": -1 / 2, "sign": -3 / 2}
    drops = dict.fromkeys(("branch_tangent", "branch_gradient", "stream_tangent"), 0.0)
    for layer in range(depth):
        both = derivative(layer, "branch", "backward")
        for name, own in (("branch_tangent", "branch"), ("branch_gradient", "backward")):
            drops[name] += (mean * derivative(layer, own) + square * derivative(layer, own, own) / 2 + cross * both
                            + masked * (sum(c * derivative(layer, own, x) for x, c in covariances.items())
                                        - (derivative(layer, own, "backward")
                                           + (own == "backward") * derivative(layer, own)) / 4))
        drops["stream_tangent"] += (3 / 8 * tilt * derivative(layer, "stream")
                                    + tilt / 8 * derivative(layer, "stream", "stream")
                                    + s * (1 - s) / (2 * rho2) * derivative(layer, "stream", "step"))
    base = _first_step_variances(depth)[0][-1]
    return {name: float(value / base) for name, value in drops.items()}


DEPTH_CORRECTIONS = ("amplitude", "zdot", "fresh", "overlap", "abs_correlation")


def _continuum_coherent(t, source, x, weights, decay=0.5, amplitude=1.0, abs_scale=1.0) -> float:
    """coh(t): the depth-continuum coherent second moment for the G source `source` (Gauss-Legendre on [0, 1])."""
    u = t * x[:, None]
    w = u * x[None, :]
    r = np.exp(-(u - w) * decay)
    kernel = (source(u) * source(w) * r - (source(u) + source(w)) * amplitude * _SIGN_SOURCE * r
              + amplitude ** 2 * (5 / np.pi + 2 * _abs_product_moment(r * abs_scale / 2)) * (2 / np.pi) * np.arcsin(r))
    integrand = np.exp(-(2 * t - u - w) * decay) * kernel * t * t * x[:, None]
    return 2 * weights @ integrand @ weights


def _legendre_nodes(nodes: int):
    x, weights = np.polynomial.legendre.leggauss(nodes)
    return (x + 1) / 2, weights / 2


def _first_order_source(u, amplitude=1.0, zdot=0.0):
    """The continuum G source per s: -(sqrt(2)/pi)(1 + 4u), with the amplitude and Z-dot shares of its s-correction."""
    return -(np.sqrt(2) / np.pi) * amplitude * (1 + 4 * u * (1 + 2 * zdot))


def movement_slope_depth_limit(s: float = 0.0, nodes: int = 64, corrections=DEPTH_CORRECTIONS) -> float:
    """Depth-continuum d m / d base_lr of ``movement_slope_recursion`` with the named coefficient corrections expanded
    to first order in s = L^-1/2: s = 0 gives m_inf, the s-derivative at 0 the L^-1/2 coefficient (or, with one
    correction named, its share)."""
    unknown = set(corrections) - set(DEPTH_CORRECTIONS)
    if unknown:
        raise ValueError(f"unknown corrections {sorted(unknown)}")
    shift = {name: s if name in corrections else 0.0 for name in DEPTH_CORRECTIONS}
    x, weights = _legendre_nodes(nodes)
    amplitude = 1 + shift["amplitude"]

    def coherent(t):
        return _continuum_coherent(t, lambda u: _first_order_source(u, amplitude, shift["zdot"]), x, weights,
                                   0.5 + shift["overlap"], amplitude, 1 - shift["abs_correlation"])

    coherent_profile = np.array([coherent(t) for t in x])
    return float(np.sqrt(coherent(1.0) + (1 + 2 * shift["fresh"]) * weights @ coherent_profile))


def movement_kink_depth_limit(nodes: int = 64) -> float:
    """Depth limit of ``movement_kink_coefficient(L)[-1]`` from the continuum: with m(t) the first-order profile, the
    kinks shift the G source by (sqrt(2)/pi^2)(m(t)(1+4t) + int_0^t m(u)(1+4u) du) and add -(2/(3 pi)) m(t)^3 to the
    fresh-noise rate."""
    x, weights = _legendre_nodes(nodes)
    coherent = np.array([_continuum_coherent(t, _first_order_source, x, weights) for t in x])
    fit = np.polynomial.Legendre.fit
    fresh = fit(x, coherent, nodes - 1, domain=[0, 1]).integ(lbnd=0)
    profile = np.sqrt(coherent + fresh(x))
    slope = fit(x, profile, nodes - 1, domain=[0, 1])
    drive = fit(x, profile * (1 + 4 * x), nodes - 1, domain=[0, 1]).integ(lbnd=0)

    def shift(u):
        return (np.sqrt(2) / np.pi ** 2) * (slope(u) * (1 + 4 * u) + drive(u))

    def coherent_change(t):   # the coherent moment is quadratic in the source: exact central difference
        up = _continuum_coherent(t, lambda u: _first_order_source(u) + shift(u), x, weights)
        down = _continuum_coherent(t, lambda u: _first_order_source(u) - shift(u), x, weights)
        return (up - down) / 2

    change = coherent_change(1.0) + weights @ [coherent_change(t) for t in x] - (2 / (3 * np.pi)) * weights @ profile ** 3
    second_moment = _continuum_coherent(1.0, _first_order_source, x, weights) + weights @ coherent
    return float(change / (2 * second_moment))


_RULE_NODES, _RULE_WEIGHTS = _legendre_nodes(64)


def _legendre_rule(lo, hi):
    """Gauss-Legendre nodes and weights on [lo, hi] (arrays, broadcast), shape (..., 64)."""
    lo, hi = np.asarray(lo, dtype=float)[..., None], np.asarray(hi, dtype=float)[..., None]
    return lo + (hi - lo) * _RULE_NODES, (hi - lo) * _RULE_WEIGHTS


def _active_change_moments(mu, u, tau, flips: bool):
    """E dr, E dr^2 over xi for an active unit (u > 0), dr = relu(mu + tau xi) - u, or mu + tau xi - u without flips;
    written without cancellation, as dr is O(lr)."""
    gap = mu - u
    if not flips:
        return gap, gap * gap + tau * tau
    if tau == 0:
        change = np.maximum(mu, 0) - u
        return change, change * change
    t = mu / tau
    cdf, pdf = ndtr(t), _DENSITY0 * np.exp(-t * t / 2)
    return (gap + tau * (pdf - t * ndtr(-t)),
            gap * gap * cdf + 2 * gap * tau * pdf + tau * tau * (cdf - t * pdf) + u * u * ndtr(-t))


def _sign_step_layer_integrals(rho, tau, c, e, flips: bool) -> np.ndarray:
    """E dr^2, E[dr relu U], E[r' Q], E[1[U>0] r'] for the moved pre-activation a' = rho U + tau xi + 1[U>0] d(Q),
    d = sqrt(2) c Q - e sign Q (U, xi, Q independent standard normals), r' = relu a' (or 1[U>0] a' without flips) and
    dr = r' - relu U; by quadrature, split where an active unit's mean crosses zero."""
    q, q_weights = _legendre_rule(0.0, 10.0)
    q = np.r_[q, -q]
    q_weights = np.r_[q_weights, q_weights] * _DENSITY0 * np.exp(-q * q / 2)
    shift = np.sqrt(2) * c * q - e * np.sign(q)
    totals = np.array([0.0, 0.0, 0.0, _DENSITY0])             # E[1[U>0] relu U] = phi(0)
    ends = [np.zeros_like(q), np.full_like(q, 10.0)]
    if flips:
        cross, width = -shift / rho, 12 * tau / rho
        ends = np.sort(np.clip(np.stack([ends[0], cross - width, cross, cross + width, ends[1]]), 0, 10), axis=0)
    for lo, hi in zip(ends[:-1], ends[1:]):
        u, weights = _legendre_rule(lo, hi)
        first, second = _active_change_moments(rho * u + shift[:, None], u, tau, flips)
        weights = weights * _DENSITY0 * np.exp(-u * u / 2) * q_weights[:, None]
        totals += [np.sum(weights * second), np.sum(weights * first * u), np.sum(weights * first * q[:, None]),
                   np.sum(weights * first)]
    if flips and tau > 0:            # inactive units switched on (U < 0): they add only to E dr^2
        u, weights = _legendre_rule(-min(12 * tau / rho, 10.0), 0.0)
        t = rho * u / tau
        second = (rho * rho * u * u + tau * tau) * ndtr(t) + rho * u * tau * _DENSITY0 * np.exp(-t * t / 2)
        totals[0] += np.sum(weights * _DENSITY0 * np.exp(-u * u / 2) * second)
    return totals


def width_limit_sign_step(depth: int, lrs: Sequence[float], particles: int, seed: int,
                          flips: bool = True) -> np.ndarray:
    """E m_L^2 after the first sign step at each base lr (lrs[0] must be 0), width limit under the heuristic Z-dot
    rules, exact in lr; shares no code with the recursion. Per coordinate the law is linear in independent Gaussians
    (H_0; per layer Z_l, the fresh xi_l, the backward Y_l with G_{l+1} = A G_l + B Y_l, X_l = B G_l - A Y_l) with
    scalar coefficients and the step's signs; the coefficients follow from layer integrals over (U_l, Q_l, the fresh
    part of W_a h_l'), done by quadrature, so the ReLU flips add no sampling noise. The Gaussians are `particles`
    samples, eightfold antithetic (forward, backward and fresh variables flipped), so odd moments vanish exactly; the
    normalisations use the sample. ``flips=False`` keeps the init ReLU masks after the step."""
    lrs = np.asarray(lrs, dtype=float)
    if lrs[0] != 0:
        raise ValueError("lrs[0] must be 0 (the init path)")
    rng = np.random.default_rng(seed)
    signs = np.array(np.meshgrid([1, -1], [1, -1], [1, -1], indexing="ij")).reshape(3, 8)
    s = depth ** -0.5
    rho = np.sqrt((1 - s) ** 2 + s * s)
    a, b = (1 - s) / rho, s / rho

    def draw(group):                  # 0: forward, 1: backward, 2: fresh
        x = rng.standard_normal(particles // 8)
        return np.concatenate([sign * x for sign in signs[group]])

    def normalised(x):
        return x / np.sqrt(np.mean(x * x, axis=0))

    h = normalised(draw(0))[:, None] * np.ones(len(lrs))
    g = draw(1)
    for _ in range(depth):
        y, z, xi = draw(1), draw(0), draw(2)
        x, g = b * g - a * y, a * g + b * y
        start = h[:, :1]
        overlap = np.mean(h * start, axis=0)
        spread = np.sqrt(np.mean((h - overlap * start) ** 2, axis=0))       # the fresh part of W_a h'
        zdot = np.mean((h - start) * x[:, None], axis=0)                    # E[h' X]; E[h X] = 0
        step = s * lrs * np.mean(np.sign(start) * h, axis=0)                # the W_a step's <sign h, h'> / n
        square, cross, stein, mean_relu = np.array([
            _sign_step_layer_integrals(overlap[i], spread[i], zdot[i], step[i], flips) for i in range(len(lrs))]).T
        branch = (np.sqrt(2) * (0.5 + cross) * z[:, None] + np.sqrt(square - 2 * cross * cross) * xi[:, None]
                  + stein * g[:, None] - s * lrs * mean_relu * np.sign(g)[:, None])
        u = normalised(branch)
        sign_step = np.sign((u[:, :1] - start) * g[:, None])
        h = normalised(h + s * (1 - s * lrs * sign_step) * (u - h))
    return np.mean((h - h[:, :1]) ** 2, axis=0)


def width_limit_lr_coefficients(depth: int, particles: int, seed: int, step: float = 1e-3,
                                points: int = 6) -> dict[str, float]:
    """slope, k, j, j_flip and j_x of m_L = |lr| slope (1 + k |lr| + j lr^2 + ...) from ``width_limit_sign_step`` with
    and without flips on one particle sample: E m^2 / lr^2 interpolated at lr = step, ..., points * step. j_x = j
    without flips + (3/8) slope^2 with the sample's own slope."""
    lrs = step * np.arange(points + 1)

    def coefficients(flips):
        values = width_limit_sign_step(depth, lrs, particles, seed, flips)[1:] / lrs[1:] ** 2
        c0, c1, c2 = np.polynomial.polynomial.polyfit(lrs[1:], values, points - 1)[:3]
        return np.sqrt(c0), c1 / (2 * c0), (c2 / c0 - (c1 / (2 * c0)) ** 2) / 2
    slope, k, j = coefficients(True)
    _, _, j_free = coefficients(False)
    return {"slope": float(slope), "k": float(k), "j": float(j), "j_flip": float(j - j_free),
            "j_x": float(j_free + 3 / 8 * slope ** 2)}


def compare_width_limit(result, seeds: int = 3):
    """TP width-limit movement (mean, sd over calculator seeds) at each depth of a measurement record, at its own lr."""
    comparison = []
    for row in result["rows"]:
        values = [width_limit_movement(row["depth"], result["base_lr"], seed) for seed in range(seeds)]
        comparison.append({"depth": row["depth"], "measured": row["means"]["movement_1"],
                           "tp_mean": float(np.mean(values)),
                           "tp_sd": float(np.std(values, ddof=1)) if seeds > 1 else 0.0})
    return comparison


def _depth_row(depth, samples):
    return {"depth": depth,
            "means": {name: float(np.mean(values)) for name, values in samples.items()},
            "sds": {name: float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    for name, values in samples.items()},
            "samples": samples}

def structured_adam_bound_ratios(n: int, depth: int, alpha: float, seed: int, lam: float = 0.01,
                                 a0: float = 0.25, adam_eps: float = 0.05):
    """Max ratios to the source's bounds (11)/(12) on skew-orthogonal linear blocks, shipped residual op.

    Hand-codes the first Adam direction g/(|g|+eps) with the source's rates (lam k_L/n, lam k_L, eps = e c/n).
    Evidence for the constants, not a proof.
    """
    if n % 2 or depth < 1 or alpha not in (0.5, 1.0):
        raise ValueError(f"need even n, positive depth, and alpha 0.5 or 1; got {(n, depth, alpha)}")
    generator = torch.Generator().manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=D))
    canonical = torch.zeros(n, n, dtype=D)
    canonical[::2, 1::2].diagonal().fill_(-1)
    canonical[1::2, ::2].diagonal().fill_(1)
    initial_w = (basis @ canonical @ basis.T).repeat(depth, 1, 1).requires_grad_()
    initial_a = torch.full((depth, n), a0, dtype=D, requires_grad=True)
    h0 = torch.randn(n, generator=generator, dtype=D)
    h0 = h0 / h0.square().mean().sqrt()
    readout = torch.randn(n, generator=generator, dtype=D)
    c = depth ** -alpha
    k = depth ** (alpha - 1)

    def forward(weights, steps):
        h = h0
        for weight, step in zip(weights, steps, strict=True):
            branch = weight @ h
            branch = branch / branch.square().mean().sqrt()
            h = normalized_residual(h, branch, step, factor=c, eps=0.0)
        return h

    initial = forward(initial_w, initial_a)
    loss = -(readout * initial).mean()
    grad_w, grad_a = torch.autograd.grad(loss, (initial_w, initial_a))
    direction_w = -(k / n) * grad_w / (grad_w.abs() + adam_eps * c / n)
    direction_a = -k * grad_a / (grad_a.abs() + adam_eps * c / n)
    _, tangent = torch.autograd.functional.jvp(
        forward, (initial_w, initial_a), (direction_w, direction_a), create_graph=False)
    updated = forward(initial_w + lam * direction_w, initial_a + lam * direction_a)
    movement = (updated - initial).square().mean().sqrt().item()
    remainder = (updated - initial - lam * tangent).square().mean().sqrt().item()
    return {"movement_over_bound": movement / (8 * lam),
            "remainder_over_bound": remainder / (740 * lam * lam)}


def measurement(widths=(64, 128), depths=(16, 64, 256), seeds=3, base_lr: float = BASE_LR):
    widths, depths = list(widths), list(depths)
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    if len(depths) < 2 or len(set(depths)) != len(depths) or min(depths) < 1:
        raise ValueError(f"depths must be at least two distinct positive values, got {depths}")
    if not np.isfinite(base_lr) or base_lr <= 0:
        raise ValueError(f"base_lr must be finite and positive, got {base_lr}")
    rows = []
    for n in widths:
        for arm in ARMS:
            arm_rows = []
            for depth in depths:
                full = [run_case(n, depth, seed, arm, base_lr=base_lr) for seed in range(seeds)]
                half = [run_case(n, depth, seed, arm, 0.5, base_lr) for seed in range(seeds)]
                samples = {name: [case[name] for case in full] for name in full[0]}
                samples["lr_linearity"] = [a["movement_1"] / b["movement_1"]
                                           for a, b in zip(full, half, strict=True)]
                arm_rows.append(_depth_row(depth, samples))
            changes = [row["means"]["own_change"] for row in arm_rows]
            if len(depths) == 2:
                slope = float(np.polyfit(np.log(depths), np.log(changes), 1)[0])
                slope_se = float("nan")  # Two depths leave no residual degrees of freedom.
            else:
                slope, slope_se = _slope_with_se(depths, changes)
            rows.append({"width": n, "arm": arm, "base_lr": base_lr, "rows": arm_rows,
                         "own_slope": slope, "own_slope_se": slope_se,
                         "movement_ratio": arm_rows[-1]["means"]["movement_1"] /
                                           arm_rows[0]["means"]["movement_1"]})
    return rows


def movement_fits(depths, movements):
    """Fit the two preregistered laws, holding out the largest depth."""
    depths = np.asarray(depths, dtype=float)
    movements = np.asarray(movements, dtype=float)
    if len(depths) < 4 or depths.shape != movements.shape or np.any(depths <= 0) or np.any(movements <= 0):
        raise ValueError("fits need at least four paired positive depths and movements")
    train = slice(None, -1)
    finite = np.polyfit(depths[train] ** -0.5, movements[train], 1)
    power = np.polyfit(np.log(depths[train]), np.log(movements[train]), 1)
    target = movements[-1]
    finite_prediction = float(np.polyval(finite, depths[-1] ** -0.5))
    power_prediction = float(np.exp(np.polyval(power, np.log(depths[-1]))))
    return {
        "finite_limit": float(finite[1]),
        "finite_coefficient": float(finite[0]),
        "finite_holdout_error": abs(finite_prediction - target),
        "power_exponent": float(power[0]),
        "power_coefficient": float(np.exp(power[1])),
        "power_holdout_error": abs(power_prediction - target),
    }


def bootstrap_fits(rows, *, resamples=2000, seed=0):
    """Bootstrap the two held-out fit errors by resampling seeds jointly across depths."""
    if resamples < 1:
        raise ValueError(f"resamples must be positive, got {resamples}")
    samples = [np.asarray(row["samples"]["movement_1"], dtype=float) for row in rows]
    if len(rows) < 4 or not samples or any(x.ndim != 1 or len(x) != len(samples[0]) for x in samples):
        raise ValueError("bootstrap needs at least four depths with equally many seed samples")
    if len(samples[0]) < 2:
        raise ValueError("bootstrap needs at least two seeds")
    rng = np.random.default_rng(seed)
    finite_wins = 0
    power_wins = 0
    for _ in range(resamples):
        indices = rng.integers(0, len(samples[0]), len(samples[0]))
        fits = movement_fits([row["depth"] for row in rows],
                             [float(np.mean(values[indices])) for values in samples])
        finite_wins += fits["finite_holdout_error"] <= 0.5 * fits["power_holdout_error"]
        power_wins += fits["power_holdout_error"] <= 0.5 * fits["finite_holdout_error"]
    return {"finite_win_fraction": finite_wins / resamples,
            "power_win_fraction": power_wins / resamples}


def classify_series(rows, width_ok, *, resamples=2000, seed=0):
    """Preregistered verdict for one width and base lr (fits, bootstrap fractions, verdict)."""
    fits = movement_fits([row["depth"] for row in rows], [row["means"]["movement_1"] for row in rows])
    bootstrap = bootstrap_fits(rows, resamples=resamples, seed=seed)
    finite = (fits["finite_holdout_error"] <= 0.5 * fits["power_holdout_error"] and
              fits["finite_limit"] > 0 and width_ok and bootstrap["finite_win_fraction"] >= 0.9)
    power = (fits["power_holdout_error"] <= 0.5 * fits["finite_holdout_error"] and
             abs(fits["power_exponent"]) > 0.03 and bootstrap["power_win_fraction"] >= 0.9)
    verdict = "finite-depth correction" if finite else "genuine depth dependence" if power else "inconclusive"
    return fits, bootstrap, verdict


def inverse_depth_law(depths, means):
    """The m∞ + C/L law fitted to ``means`` on all depths but the largest, evaluated at ``depths``."""
    depths = np.asarray(depths, dtype=float)
    coefficient, limit = np.polyfit(depths[:-1] ** -1.0, np.asarray(means, dtype=float)[:-1], 1)
    return limit + coefficient / depths


def verdict_calibration(depths, means, sds, seeds, *, trials=200, resamples=1000, seed=0, laws=None):
    """Verdict frequencies on synthetic per-seed data from each null law, matching depths, seed count and noise sd.

    By default each registered law is fitted to ``means`` on all depths but the largest, so it is the null the verdict
    must recover. ``laws`` maps names to caller-supplied mean curves at ``depths`` instead (e.g.
    ``{"1/L": inverse_depth_law(depths, means)}``). The width criterion is taken as met (the synthetic series has no
    width dependence).
    """
    depths_array = np.asarray(depths, dtype=float)
    if laws is None:
        fits = movement_fits(depths, means)
        laws = {"finite-depth correction": fits["finite_limit"] + fits["finite_coefficient"] * depths_array ** -0.5,
                "genuine depth dependence": fits["power_coefficient"] * depths_array ** fits["power_exponent"]}
    rng = np.random.default_rng(seed)
    frequencies = {}
    for truth, law in laws.items():
        counts = {"finite-depth correction": 0, "genuine depth dependence": 0, "inconclusive": 0}
        for trial in range(trials):
            samples = law[:, None] + np.asarray(sds)[:, None] * rng.standard_normal((len(depths), seeds))
            rows = [_depth_row(depth, {"movement_1": list(values)}) for depth, values in zip(depths, samples)]
            counts[classify_series(rows, True, resamples=resamples, seed=trial)[2]] += 1
        frequencies[truth] = {verdict: count / trials for verdict, count in counts.items()}
    return frequencies


def analyse_drift(results, *, resamples=2000, seed=0):
    """Apply the preregistered decision rule to measurement JSON records."""
    series = {}
    for result in results:
        key = result["width"], result["base_lr"]
        current = series.setdefault(key, {"width": key[0], "base_lr": key[1], "rows": {}})
        for row in result["rows"]:
            previous = current["rows"].get(row["depth"])
            if previous is not None and previous["samples"]["movement_1"] != row["samples"]["movement_1"]:
                raise ValueError(f"conflicting samples for n={key[0]}, base_lr={key[1]}, L={row['depth']}")
            current["rows"][row["depth"]] = row

    width_effect = {}
    for base_lr in {key[1] for key in series}:
        candidates = [record for key, record in series.items() if key[1] == base_lr]
        for depth in (64, 256):
            points = sorted((record["width"], record["rows"][depth]["means"]["movement_1"])
                            for record in candidates if depth in record["rows"])
            if len(points) >= 2:
                width_effect[base_lr] = width_effect.get(base_lr, False) or abs(points[-1][1] - points[0][1]) > 0.1

    ratios_256_16 = {}
    for key, record in series.items():
        if 16 in record["rows"] and 256 in record["rows"]:
            ratios_256_16[key] = (record["rows"][256]["means"]["movement_1"] /
                                  record["rows"][16]["means"]["movement_1"])

    verdicts = []
    for key in sorted(series, key=lambda item: (item[1], item[0])):
        record = series[key]
        rows = [record["rows"][depth] for depth in sorted(record["rows"])]
        if width_effect.get(key[1], False):
            verdicts.append({**record, "verdict": "width effect"})
            continue
        if len(rows) < 4:
            verdicts.append({**record, "verdict": "inconclusive",
                             "reason": "need at least four depths including a held-out largest depth"})
            continue
        same_lr_ratios = [ratio for other, ratio in ratios_256_16.items() if other[1] == key[1]]
        width_ok = len(same_lr_ratios) >= 2 and max(same_lr_ratios) - min(same_lr_ratios) < 0.1
        fits, bootstrap, verdict = classify_series(rows, width_ok, resamples=resamples, seed=seed)
        verdicts.append({**record, "rows": rows, "fits": fits, "bootstrap": bootstrap,
                         "width_criterion": width_ok, "verdict": verdict})
    return verdicts


def print_drift_analysis(verdicts):
    for result in verdicts:
        details = ""
        if "fits" in result:
            f, b = result["fits"], result["bootstrap"]
            details = (f" finite_error={f['finite_holdout_error']:.6g} power_error={f['power_holdout_error']:.6g}"
                       f" limit={f['finite_limit']:.6g} exponent={f['power_exponent']:.6g}"
                       f" finite_bootstrap={b['finite_win_fraction']:.3f}"
                       f" power_bootstrap={b['power_win_fraction']:.3f}"
                       f" width_criterion={result['width_criterion']}")
        print(f"VERDICT n={result['width']} base_lr={result['base_lr']:.6g} {result['verdict']}{details}")


def drift_measurement(widths, depths, seeds, base_lrs):
    """Run only the shipped alpha-half arm used by the preregistered study."""
    results = []
    for base_lr in base_lrs:
        for n in widths:
            rows = [_depth_row(depth, {"movement_1": [run_case(n, depth, seed, "alpha_half",
                                                                base_lr=base_lr)["movement_1"]
                                                       for seed in range(seeds)]})
                    for depth in depths]
            result = {"width": n, "arm": "alpha_half", "base_lr": base_lr, "rows": rows,
                      "movement_ratio": rows[-1]["means"]["movement_1"] / rows[0]["means"]["movement_1"]}
            if len(depths) >= 4:
                result["fits"] = movement_fits(depths, [row["means"]["movement_1"] for row in rows])
            results.append(result)
    return results


def print_measurement(results):
    for result in results:
        for row in result["rows"]:
            fields = " ".join(f"{name}={row['means'][name]:.6g}+-{row['sds'][name]:.6g}"
                              for name in row["means"])
            print(f"arm={result['arm']} n={result['width']} L={row['depth']} {fields}")
        first, last = result["rows"][0]["depth"], result["rows"][-1]["depth"]
        slope = (f" own_slope={result['own_slope']:.6g}+-{result['own_slope_se']:.6g}"
                 if "own_slope" in result else "")
        print(f"SUMMARY arm={result['arm']} n={result['width']} base_lr={result['base_lr']:.6g} "
              f"movement_ratio_{last}_{first}={result['movement_ratio']:.6g}{slope}")
    for result in results:
        if "fits" not in result:
            continue
        fields = " ".join(f"{name}={value:.6g}" for name, value in result["fits"].items())
        print(f"FIT arm={result['arm']} n={result['width']} base_lr={result['base_lr']:.6g} {fields}")


def print_rules(base_lr: float = BASE_LR):
    for arm in ("alpha_half", "alpha_one"):
        _, _, rules = _derive(arm)
        for name in ("step", "W_a", "W_b"):
            rule = rules[name]
            print(f"RULE arm={arm} name={name} base_lr={base_lr:.6g} init={rule.init_std} lr={rule.lr} eps={rule.eps}")


def print_structured_grid():
    for alpha in (0.5, 1.0):
        for depth in (4, 16, 64):
            for n in (16, 64):
                ratios = structured_adam_bound_ratios(n, depth, alpha, seed=0)
                print(f"STRUCTURED alpha={alpha} L={depth} n={n} "
                      + " ".join(f"{k}={v:.4g}" for k, v in ratios.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structured", action="store_true", help="check the source's (11)/(12) bounds instead")
    parser.add_argument("--n", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-lr", type=float, default=BASE_LR)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--out", help="with --drift: write the records (per-seed samples) as JSON")
    parser.add_argument("--analyse", type=argparse.FileType("r"), nargs="+")
    parser.add_argument("--tp-compare", type=argparse.FileType("r"), nargs="+")
    args = parser.parse_args()
    if args.tp_compare:
        for source in args.tp_compare:
            for result in json.load(source):
                for row in compare_width_limit(result):
                    print(f"TP n={result['width']} base_lr={result['base_lr']:.6g} L={row['depth']} "
                          f"measured={row['measured']:.6g} tp={row['tp_mean']:.6g}+-{row['tp_sd']:.6g}")
        return
    if args.analyse:
        results = [result for source in args.analyse for result in json.load(source)]
        print_drift_analysis(analyse_drift(results))
        return
    if args.structured:
        print_structured_grid()
        return
    print_rules(args.base_lr)
    if args.drift:
        results = drift_measurement(args.n, args.depths, args.seeds, [args.base_lr])
        print_measurement(results)
        if args.out:
            with open(args.out, "w") as sink:
                json.dump(results, sink)
    else:
        print_measurement(measurement(args.n, args.depths, args.seeds, args.base_lr))


if __name__ == "__main__":
    main()
