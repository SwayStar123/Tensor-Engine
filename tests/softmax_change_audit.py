"""An empirical comparison, not a derivation: a feature softmax's change factor F = N rms(dp) / rms(ds) under one step
of its logits' weight alone, measured on the shipped path (`measured`) against a conditional model (`change_factor`).

The model: per distinct input N i.i.d. N(0, sigma^2) logits at their predicted RMS, the positions' ids uniform,
positions sharing one input sharing logits; inputs Gaussian of RMS 1, independent across distinct positions; the
weights' cotangent g i.i.d. Gaussian, independent of p and of the inputs; the logits' gradient J_p g; ds = U x with U
the transform's executed first step at eps = 0. Its cotangent premise is assumed, not checked: a cross-entropy readout
of p (as in `joint_router`) makes g depend on p, so the model is conditional there. The change through the logits'
input (its own change) is outside it. Planted faults: `tests/plants/softmax_change.py`, `tests/plants/refusals_9.py`.
"""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch
from scipy.special import softmax as weights

from tensor_engine import ADAM, CROSS_ENTROPY, DerivationError, EngineOptimizer, Graph, MSE, derive_for, parameterize
from tensor_engine.checks import Fired
from tensor_engine.effective_positions import _lookup
from tensor_engine.exponents import Mono, is_envelope, is_mono
from tensor_engine.objectives import Objective
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.primitives import of
from tensor_engine.provenance import init_provenance, zero_params
from tensor_engine.step_constants import _executed_first
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import (BASE_EPS, _classes, _inputs, _ratios, _unrefused, at_measurement, compare, mean_loss,
                                    param_uses)
from tests.slope_null import Mean, log_slope

EMPIRICAL_RAY = dict.fromkeys(("width", "experts"), Fraction(1))
JOINT_BASE = {"vocab": 64, "source": 32, "members": 32}
SETTINGS = {"base": JOINT_BASE, "batch": 2, "seq": 16}
RATIOS = (1, 2, 4)
SEEDS = 24
BASE_LR = 1e-3          # `validate.measure`'s
CHANGE_DRAWS = 400      # fixed-seed quadrature draws per size
CHANGE_SE_BOUND = 0.01  # the model slope's quadrature SE above which it is refused


def joint_router(fan_experts: int = 0, free: bool = False) -> Graph:
    """A router whose fan-in grows with the width and members with the experts, read by a vocab readout: its softmax
    has no derived mixed-ray reading."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1, experts=fan_experts), "embed"), "ln")
    p = g.feature_softmax(g.linear(x, members, "W_logits"), members, "p")
    g.loss(g.linear(g.scale(p, name="free") if free else p, vocab, "unembed"), CROSS_ENTROPY)
    return g


def coefficient_router(projected: bool, free: bool, *, on_weight: bool = False) -> Graph:
    """A count-only loss with a constant addition VJP but a multiplier in its gradient path."""
    graph = Graph()
    fan, members = graph.dim("fan", width=1), graph.dim("members", experts=1)
    logits = graph.linear(graph.input("in", fan, encoding="dense"), members, "logits")
    weights = graph.feature_softmax(logits, members, "p")
    coefficient = None if free else Mono()
    clean = graph.linear(graph.input("other", graph.dim("h"), encoding="dense"), members, "W",
                         scale=coefficient if on_weight else Mono())
    small = graph.scale(clean, Mono.of(width=-3, experts=-3), "small")
    mixed = graph.add(weights, small, "mixed")
    loss = mixed if on_weight else graph.scale(mixed, coefficient, "free")
    graph.loss(loss, Objective("value", "mean", "mean", "mean"))
    return graph.along(EMPIRICAL_RAY) if projected else graph


def forward_coefficient_router(free: bool) -> Graph:
    """A multiplier on a clean input, sized by a loss that also reads the router."""
    graph = Graph()
    fan, members = graph.dim("fan", width=1), graph.dim("members", experts=1)
    logits = graph.linear(graph.input("in", fan, encoding="dense"), members, "logits")
    weights = graph.feature_softmax(logits, members, "p")
    clean = graph.input("clean", members, encoding="dense")
    scaled = graph.scale(clean, None if free else Mono.of(experts="-1/4"), name="free")
    mixed = graph.add(weights, scaled, "both")
    graph.loss(graph.scale(mixed, Mono.of(experts="1/4"), name="boost"), MSE)
    return graph


def forward_coefficient_probe(free: bool, clean_slope: int = 0):
    """Plant a constant slope at the free multiplier, with its executed slope as the fixed control."""
    d = derive_for(forward_coefficient_router(free).along(EMPIRICAL_RAY), ADAM)
    slope = 0 if free else d.graph.tensors["free"].producer.factor.get("t")
    data = {r: {("forward", "free"): [float(r ** slope)] * 4, ("forward", "clean"): [float(r ** clean_slope)] * 4}
            for r in RATIOS}
    return d, compare(d.graph, d, "t", RATIOS, data)


def with_independent_linear(graph: Graph, fan, out, *, name: str = "unrelated", loss=CROSS_ENTROPY) -> Graph:
    """A second loss with no shared tensor or parameter."""
    x = graph.input("other", fan, encoding="dense")
    graph.loss(graph.linear(x, out, name), loss)
    return graph


def class_step_probe(graph: Graph, slope: int):
    """The measured step against a reading of its independent, scaled loss."""
    width = graph.dim("clean_d")
    clean = graph.linear(graph.input("clean_in", width, encoding="dense"), width, "clean")
    out = graph.scale(clean, Mono.of(t=-1), "clean_out")
    graph.loss(out, MSE)
    d = derive_for(graph, ADAM)
    ratios = (1, 2, 4)
    data = {r: {("step", clean.name): [float(r ** slope)] * 4} for r in ratios}
    return d, compare(d.graph, d, "t", ratios, data, parameterize(d, ADAM))


def frozen_input_router() -> Graph:
    """`joint_router` with its logits' input frozen (embedding and norm gain): its logits' own step is its whole
    step."""
    g = joint_router()
    g.freeze("embed", "ln")
    return g


def swept(graph: Graph, axis: str) -> tuple[Graph, str]:
    """Project the empirical audit's width–experts sweep to one axis; no asymptotic rule is claimed there."""
    if axis != "ray":
        return graph, axis
    return graph.along(EMPIRICAL_RAY), "t"


def ray_product(source, optimizer, *, base, batch, seq):
    """Trial coefficients for the empirical sweep: multiply the separate-axis factors, not a joint derivation."""
    d = derive_for(at_measurement(source, base, {}, batch=batch, seq=seq), optimizer)
    def project(scale):
        if not (is_mono(scale) or is_envelope(scale)):
            return scale
        return Mono.of(t=sum(rate * scale.get(a) for a, rate in EMPIRICAL_RAY.items()))
    return {name: replace(rule, **{c: project(getattr(rule, c)) for c in COEFFICIENTS})
            for name, rule in parameterize(d, optimizer).items()}


def tied_router() -> Graph:
    """`joint_router` with its logits' weight read by a second head too: the weight's gradient sums both uses'."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1), "embed"), "ln")
    read = g.linear(g.feature_softmax(g.linear(x, members, "W_logits"), members, "p"), vocab, "unembed")
    other = g.linear(g.linear(x, members, "W_other", shared="W_logits"), vocab, "unembed_other")
    g.loss(g.add(read, other, "sum"), CROSS_ENTROPY)
    return g


def _own_step(groups, name: str) -> None:
    """One step of parameter ``name``'s groups alone (the others held)."""
    EngineOptimizer([g for g in groups if g["name"].rsplit("__", 1)[0] == name]).step()


def measured(optimizer, axis: str = "width") -> Mean:
    """`joint_router`'s change factor along ``axis`` (`swept`) over `RATIOS`: per seed, the least-squares slope of
    N rms(dp) / rms(ds), ds and dp the logits' and weights' change from one step of the logits' weight alone on
    `validate.measure`'s path (its groups, inputs, targets and mean loss)."""
    source = joint_router()
    (graph, along), seq, batch = swept(source, axis), SETTINGS["seq"], SETTINGS["batch"]
    d = derive_for(at_measurement(graph, JOINT_BASE, {}, batch=batch, seq=seq), optimizer)
    rules = (ray_product(source, optimizer, **SETTINGS) if axis == "ray"
             else _unrefused(parameterize(d, optimizer)))
    factors = {r: [] for r in RATIOS}
    for ratio in RATIOS:
        shape = Shape(JOINT_BASE, _ratios(along, ratio), {})
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape)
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


def own_change_misses(optimizer, axis: str = "width") -> Fired:
    """Whether `measured` misses the model's slope (`change_factor`, on the same per-seed estimator) beyond their
    difference's band (`Mean.within`: the seeds' spread and the quadrature's standard error)."""
    slope, se = change_factor(joint_router(), optimizer, "p", axis, ratios=RATIOS, **SETTINGS)
    return not (measured(optimizer, axis) - Mean(slope, se, CHANGE_DRAWS - 1)).within(0.0)


def _built(graph, optimizer, axis: str, *, base: dict, ratios, batch: int, seq: int) -> tuple:
    """(the derivation, the model at each ratio) of a `validate.measure` run with these settings along ``axis``; refused
    where a ratio rounds a count, whose rounding a slope over the sizes would read as sharpness."""
    source = graph
    graph, along = swept(source, axis)
    d = derive_for(at_measurement(graph, base, {}, batch=batch, seq=seq), optimizer)
    rules = (ray_product(source, optimizer, base=base, batch=batch, seq=seq) if axis == "ray"
             else _unrefused(parameterize(d, optimizer)))
    models = []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(along, r), {}))
        if rounded := [dim.name for dim in d.graph.dims.values()
                       if model.ctx.size(dim) != base[dim.name] * dim.size.value(_ratios(along, r))]:
            raise DerivationError(f"change_factor: ratio {r} along {axis} rounds the counts of {rounded}")
        models.append(model)
    return d, models


def _refusal(d, optimizer, op, models, axis: str) -> str | None:
    """Why the model does not apply to feature softmax ``op``'s logits, None where it does."""
    logits, over = op.inputs[0], op.attrs["over"]
    producer = logits.producer
    param = producer.param
    others = [o.kind + " " + o.output.name for o in d.graph.ops if logits in o.inputs and o is not op]
    others += ["the loss"] * (logits in d.graph.loss_inputs)
    routes = [o.kind + " " + o.output.name for o in d.graph.ops
              if op.output in o.inputs and not (of(o).applies_matrix(o) and len(o.inputs) == 1)]
    routes += ["the loss"] * (op.output in d.graph.loss_inputs)
    uses = len(param_uses(d.graph, param.name)) if param is not None else 0
    if param is None or len(producer.inputs) != 1 or not of(producer).applies_matrix(producer):
        return f"{producer.kind} {logits.name} is not one matrix use W x"
    if others:
        return (f"its logits {logits.name} are also read by {', '.join(others)}: their gradient is not the softmax's "
                "backward alone")
    if uses != 1:
        return f"its weight {param.name} is read by {uses} uses, whose gradients add"
    if routes:
        return (f"its weights are read by {', '.join(routes)}: only a matrix use W p reads them in the model (whose "
                "cotangent's independence of p is assumed)")
    if param.group_dims or param.out_dims != (over,) or len(param.in_dims) != 1 or producer.attrs.get("transpose"):
        return f"its weight {param.name} is not stored ({over.name}, one fan-in dim)"
    if min(members := [model.ctx.size(over) for model in models]) == 1:
        return f"one member at {members.count(1)} of its sizes {members}: a fixed weight's change has no log-slope"
    if (why := _scope(d.graph, producer)[1]) is not None:
        return why
    if (law := init_provenance(d.graph, {}).law.get(producer.inputs[0].name)) != "gaussian":
        return f"its input is not Gaussian at init (`Primitive.law` gives {law!r})"
    positions = next(c for c in of(producer).base_counts(producer, d.graph) if c.input == "positions")
    group = _own_group(models[0], optimizer, param)
    if positions.size.get(axis):
        return f"its uses per step ({positions.size}) grow along {axis}"
    if group["step"] != "raw" or group["sphere"]:
        return f"its step is {group['step']}{', on a sphere' if group['sphere'] else ''}, not its transform's raw step"
    return None


def _scope(graph, producer) -> tuple:
    """((ids, uses per step), None) of the read ``producer`` whose input is a coordinate-carrying odd map of a fresh
    one-hot lookup over a fixed id count (`effective_positions._lookup`), or (None, why not)."""
    lookup, why = _lookup(producer, zero_params(graph, {}))
    if why is not None:
        return None, why
    dims = lookup.inputs[0].dims
    if grows := [d.name for d in dims if d.size.axes]:
        return None, f"its ids' count ({', '.join(grows)}) grows along an axis"
    uses = next((c.base for c in of(producer).base_counts(producer, graph) if c.input == "positions"), None)
    if uses is None or any(d.base_size is None for d in dims):
        return None, f"its {'uses per step' if uses is None else 'ids'} at the base build are unknown"
    return (math.prod(d.base_size for d in dims), uses), None


def _own_group(model, optimizer, param) -> dict:
    """The step group of ``param`` (a layered weight's copies share their step)."""
    return next(g for g in _measuring_param_groups(model, 1.0, BASE_EPS, optimizer=optimizer, base_betas=DEFAULT_BETAS)
                if g["name"].rsplit("__", 1)[0] == param.name)


def change_factor(graph, optimizer, softmax: str, axis: str, **settings) -> tuple[float, float] | None:
    """The model's least-squares slope along ``axis`` of feature softmax ``softmax``'s change factor under its logits'
    weight's own first step, and its quadrature SE (`change_factor_slope`), for a `validate.measure` run with these
    ``settings`` (base, ratios, batch, seq). None where nothing steps the logits; refused where `_refusal` finds the
    model inapplicable or the SE exceeds `CHANGE_SE_BOUND`."""
    d, models = _built(graph, optimizer, axis, **settings)
    if axis == "ray":
        axis = "t"
    op = d.graph.tensors[softmax].producer
    producer = op.inputs[0].producer
    param = None if producer is None else producer.param
    rule = None if param is None else models[0].rules.get(param.name)
    if producer is None or param is not None and (rule is None or rule.lr is None or param.name in d.unstepped):
        return None
    why = _refusal(d, optimizer, op, models, axis)
    if why is None:
        members = tuple(model.ctx.size(op.attrs["over"]) for model in models)
        rms = tuple(math.sqrt(np.mean(np.square(model.predicted_rms(settings["seq"], batch=settings["batch"])[
            producer.output.name]))) for model in models)
        fan_in = tuple(math.prod(model.ctx.size(dim) for dim in param.in_dims) for model in models)
        group, (ids, uses) = _own_group(models[0], optimizer, param), _scope(d.graph, producer)[0]
        found = change_factor_slope(members, rms, fan_in, uses, ids, group["transform"], group["betas"],
                                    tuple(settings["ratios"]))
        if found[1] > CHANGE_SE_BOUND:
            why = f"its slope's quadrature SE {found[1]:.3f} exceeds {CHANGE_SE_BOUND}"
    if why is not None:
        raise DerivationError(f"change_factor: the change of {op.output.name} under its logits' own step is not "
                              f"modelled: {why}")
    return found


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
