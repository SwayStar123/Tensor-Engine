"""A feature softmax's change factor N rms(dp) / rms(ds) under its logits' own step, measured on the shipped path
against its derived slope (`feature_softmax.change_factor`, `OWN_CHANGE_LAW`). Its planted faults: the law without the
self term, a step not following its gradient (`tests/plants/softmax_change.py`)."""
from __future__ import annotations

import torch

from tensor_engine import CROSS_ENTROPY, EngineOptimizer, Graph, derive_for, parameterize
from tensor_engine.checks import Fired
from tensor_engine.primitives.feature_softmax import CHANGE_DRAWS, change_factor, joint_ray
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import BASE_EPS, _classes, _inputs, _ratios, _unrefused, at_measurement, mean_loss
from tests.slope_null import Mean, log_slope

JOINT_BASE = {"vocab": 64, "source": 32, "members": 32}
SETTINGS = {"base": JOINT_BASE, "batch": 2, "seq": 16}
RATIOS = (1, 2, 4)
SEEDS = 24
BASE_LR = 1e-3          # `validate.measure`'s


def joint_router() -> Graph:
    """A router whose fan-in grows with the width and members with the experts, read by a vocab readout: its softmax
    derives on the mixed ray only by `JOINT_RAY_READING`."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1), "embed"), "ln")
    g.loss(g.linear(g.feature_softmax(g.linear(x, members, "W_logits"), members, "p"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def frozen_input_router() -> Graph:
    """`joint_router` with its logits' input frozen (embedding and norm gain): the logits' own step is the whole step."""
    g = joint_router()
    g.freeze("embed", "ln")
    return g


def swept(graph: Graph, axis: str) -> tuple[Graph, str]:
    """(``graph``, ``axis``), or for "ray" its softmax p's mixed ray (`joint_ray`, as `solve` samples it, fastest axis
    at 1) and that ray's axis."""
    if axis != "ray":
        return graph, axis
    op = graph.tensors["p"].producer
    ray = joint_ray(op.inputs[0], op.attrs["over"])
    return graph.along({a: rate / max(ray.values()) for a, rate in ray.items()}), "t"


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
    (graph, axis), seq, batch = swept(joint_router(), axis), SETTINGS["seq"], SETTINGS["batch"]
    d = derive_for(at_measurement(graph, JOINT_BASE, {}, batch=batch, seq=seq), optimizer)
    rules = _unrefused(parameterize(d, optimizer))
    factors = {r: [] for r in RATIOS}
    for ratio in RATIOS:
        shape = Shape(JOINT_BASE, _ratios(axis, ratio), {})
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
    """Whether `measured` misses the derived slope (`change_factor`, on the same per-seed estimator) beyond their
    difference's band (`Mean.within`: the seeds' spread and the quadrature's standard error)."""
    graph, along = swept(joint_router(), axis)
    slope, se = change_factor(graph, optimizer, "p", along, ratios=RATIOS, **SETTINGS)
    return not (measured(optimizer, axis) - Mean(slope, se, CHANGE_DRAWS - 1)).within(0.0)
