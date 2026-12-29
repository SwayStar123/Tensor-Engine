"""An empirical comparison, not a derivation: a feature softmax's change factor F = N rms(dp) / rms(ds) under one step
of its logits' weight alone, measured on the shipped path (`measured`) against a conditional model (`change_factor`).

The model: per distinct input N i.i.d. N(0, sigma^2) logits at their predicted RMS, the positions' ids uniform,
positions sharing one input sharing logits; inputs Gaussian of RMS 1, independent across distinct positions; the
weights' cotangent g i.i.d. Gaussian, independent of p and of the inputs; the logits' gradient J_p g; ds = U x with U
the transform's executed first step at eps = 0. Its cotangent premise is assumed, not checked: a cross-entropy readout
of p (as in `joint_router`) makes g depend on p, so the model is conditional there. The change through the logits'
input (its own change) is outside it. Finding: the model agrees with the measured own-step factor (Adam and Muon, along
width and the (width, experts) ray); it does not explain the whole step's gap.

    PYTHONPATH=. python experiments/softmax_change_audit.py
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax as weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from tensor_engine import ADAM, MUON, DerivationError, EngineOptimizer, derive_for, parameterize
from tensor_engine.effective_positions import _lookup
from tensor_engine.exponents import Mono, is_envelope
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.primitives import of
from tensor_engine.provenance import zero_params
from tensor_engine.step_constants import _executed_first
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import (BASE_EPS, _classes, _inputs, _ratios, _unrefused, at_measurement, mean_loss)
from tests.joint_router import EMPIRICAL_RAY, JOINT_BASE, SETTINGS, joint_router
from tests.slope_null import Mean, log_slope

RATIOS = (1, 2, 4)
SEEDS = 24
BASE_LR = 1e-3          # `validate.measure`'s
CHANGE_DRAWS = 400      # fixed-seed quadrature draws per size


def _rates(axis: str, ratio) -> dict:
    return {a: ratio for a in EMPIRICAL_RAY} if axis == "ray" else _ratios(axis, ratio)


def _trial(graph, optimizer, axis, *, base, batch, seq):
    """For the mixed empirical sweep, execute the per-axis product, not an engine prediction."""
    d = derive_for(at_measurement(graph, base, {}, batch=batch, seq=seq), optimizer)
    rules = _unrefused(parameterize(d, optimizer))
    if axis != "ray":
        return d, rules

    def product(scale):
        return Mono.from_dict({a: scale.get(a) for a in scale.axes}) if is_envelope(scale) else scale

    # These are imposed trial scales, not the derivation's restricted rules.
    return replace(d, factors={name: product(f) for name, f in d.factors.items()}), {
        name: replace(rule, ray_limits=(), **{c: product(getattr(rule, c)) for c in COEFFICIENTS})
        for name, rule in rules.items()}


def _own_step(groups, name: str) -> None:
    """One step of parameter ``name``'s groups alone (the others held)."""
    EngineOptimizer([g for g in groups if g["name"].rsplit("__", 1)[0] == name]).step()


def measured(optimizer, axis: str = "width") -> Mean:
    """`joint_router`'s change factor along ``axis`` (`swept`) over `RATIOS`: per seed, the least-squares slope of
    N rms(dp) / rms(ds), ds and dp the logits' and weights' change from one step of the logits' weight alone on
    `validate.measure`'s path (its groups, inputs, targets and mean loss)."""
    graph, seq, batch = joint_router(), SETTINGS["seq"], SETTINGS["batch"]
    d, rules = _trial(graph, optimizer, axis, **SETTINGS)
    factors = {r: [] for r in RATIOS}
    for ratio in RATIOS:
        shape = Shape(JOINT_BASE, _rates(axis, ratio), {})
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape, product_trial=axis == "ray")
            groups = _measuring_param_groups(model, BASE_LR, BASE_EPS / seq, optimizer=optimizer,
                                             base_betas=DEFAULT_BETAS)
            inputs = _inputs(graph, shape, batch, seq)
            targets = torch.randint(0, _classes(graph, shape), (batch, seq))
            logits, before = model(None, record=True, inputs=inputs)
            mean_loss(graph, logits, targets, batch, shape.ratios).backward()
            _own_step(groups, "W_logits")
            with torch.no_grad():
                _, after = model(None, record=True, inputs=inputs)
            ds, dp = ((after[name][0] - before[name][0].detach()).double() for name in ("W_logits", "p"))
            factors[ratio].append(ds.shape[-1] * dp.square().mean().sqrt().item() / ds.square().mean().sqrt().item())
    return Mean.of([log_slope(RATIOS, [factors[r][seed] for r in RATIOS]) for seed in range(SEEDS)])


def _built(graph, optimizer, axis: str, *, base: dict, ratios, batch: int, seq: int) -> tuple:
    """(the derivation, the model at each ratio) of a `validate.measure` run with these settings along ``axis``; refused
    where a ratio rounds a count, whose rounding a slope over the sizes would read as sharpness."""
    d, rules = _trial(graph, optimizer, axis, base=base, batch=batch, seq=seq)
    models = []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _rates(axis, r), {}), product_trial=axis == "ray")
        if rounded := [dim.name for dim in d.graph.dims.values()
                       if model.ctx.size(dim) != base[dim.name] * dim.size.value(_rates(axis, r))]:
            raise DerivationError(f"change_factor: ratio {r} along {axis} rounds the counts of {rounded}")
        models.append(model)
    return d, models


def _scope(graph, producer) -> tuple:
    """(ids, uses per step) of the read ``producer`` of a fresh one-hot lookup over a fixed id count."""
    lookup, why = _lookup(producer, zero_params(graph, {}))
    if why is not None:
        raise DerivationError(why)
    uses = next(c.base for c in of(producer).base_counts(producer, graph) if c.input == "positions")
    return math.prod(d.base_size for d in lookup.inputs[0].dims), uses


def _own_group(model, optimizer, param) -> dict:
    """The step group of ``param`` (a layered weight's copies share their step)."""
    return next(g for g in _measuring_param_groups(model, 1.0, BASE_EPS, optimizer=optimizer, base_betas=DEFAULT_BETAS)
                if g["name"].rsplit("__", 1)[0] == param.name)


def change_factor(graph, optimizer, softmax: str, axis: str, **settings) -> tuple[float, float]:
    """The model's least-squares slope along ``axis`` of feature softmax ``softmax``'s change factor under its logits'
    weight's own first step, and its quadrature SE, for a `validate.measure` run with these ``settings`` (base, ratios,
    batch, seq). Applies to the audit's router shape only (one matrix use of a Gaussian lookup input)."""
    d, models = _built(graph, optimizer, axis, **settings)
    producer = d.graph.tensors[softmax].producer.inputs[0].producer
    param = producer.param
    members = tuple(model.ctx.size(d.graph.tensors[softmax].producer.attrs["over"]) for model in models)
    rms = tuple(math.sqrt(np.mean(np.square(model.predicted_rms(settings["seq"], batch=settings["batch"])[
        producer.output.name]))) for model in models)
    fan_in = tuple(math.prod(model.ctx.size(dim) for dim in param.in_dims) for model in models)
    group, (ids, uses) = _own_group(models[0], optimizer, param), _scope(d.graph, producer)
    return change_factor_slope(members, rms, fan_in, uses, ids, group["transform"], group["betas"],
                               tuple(settings["ratios"]))


def _jacobian(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """J_p v = p (v - <p, v>) per row: the weights' change from a logit change v."""
    return p * (v - (p * v).sum(-1, keepdims=True))


def _logit_gradient(rng, p: np.ndarray) -> np.ndarray:
    """One draw of the logits' gradient at weights ``p``: J_p g (J_p symmetric) of g i.i.d. N(0, 1), so it carries p."""
    return _jacobian(p, rng.standard_normal(p.shape))


@lru_cache(maxsize=None)
def change_draws(members: int, logit_rms: float, fan_in: int, positions: int, ids: int, transform, betas,
                 draws: int) -> np.ndarray:
    """(|dp|^2, |ds|^2) per draw under the model, summed over one step's ``positions`` (ids uniform over ``ids``) and
    the ``members`` weights: ds = U x with U ``transform``'s executed first step on G = Sum_t a_t x_t^T, a the logits'
    gradient (`_logit_gradient`). Draw k is seeded k at every size."""
    out = np.empty((draws, 2))
    for k in range(draws):
        rng = np.random.default_rng(k)
        _, at = np.unique(rng.integers(0, ids, positions), return_inverse=True)
        distinct = at.max() + 1
        p = weights(rng.standard_normal((distinct, members)) * logit_rms, axis=1)[at]
        a = np.zeros((distinct, members))
        np.add.at(a, at, _logit_gradient(rng, p))
        x = rng.standard_normal((distinct, fan_in))
        ds = (x @ _executed_first(transform, a.T @ x, betas).T)[at]
        out[k] = (_jacobian(p, ds) ** 2).sum(), (ds ** 2).sum()
    return out


def change_factor_slope(members, logit_rms, fan_in, positions: int, ids: int, transform, betas,
                        ratios) -> tuple[float, float]:
    """The mean over `change_draws` of each draw's least-squares slope over ``ratios`` of log F, and its standard error:
    the estimator `measured` reads (mean over seeds of per-seed slopes), one draw one seed's positions. The per-draw
    slope carries any covariance across the sizes."""
    x = np.log(ratios)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    slopes = 0.0
    for wi, n, rms, f in zip(w, members, logit_rms, fan_in):
        draws = change_draws(n, rms, f, positions, ids, transform, betas, CHANGE_DRAWS)
        slopes = slopes + wi * (math.log(n) + 0.5 * np.log(draws[:, 0] / draws[:, 1]))
    return float(slopes.mean()), float(slopes.std(ddof=1) / math.sqrt(len(slopes)))


def main() -> None:
    for optimizer, name in ((ADAM, "adam"), (MUON, "muon")):
        for axis in ("width", "ray"):
            slope, se = change_factor(joint_router(), optimizer, "p", axis, ratios=RATIOS, **SETTINGS)
            m = measured(optimizer, axis)
            print(f"{name:5s} {axis:5s} model {slope:+.3f} +- {se:.3f}  measured {m.value:+.3f} +- {m.se:.3f}")


if __name__ == "__main__":
    main()
