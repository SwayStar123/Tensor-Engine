"""Planted faults of a route's first step: the exact routed moments (`routed_moments`), the route's law and rule
(`route.routed_law`, `Route.first_step`), and the routed gradients' composition (`step_constants`)."""
from __future__ import annotations

import functools
from dataclasses import replace
from unittest import mock

import numpy as np
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine import routed_moments as rm
from tensor_engine.errors import FirstStepRefused
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import route as route_module
from tensor_engine.primitives.act import Act
from tensor_engine.primitives.feature_softmax import FeatureSoftmax
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import (GradientLaw, Routed, Stat, StepRule, _backward, _check_routed,
                                          _gradient_draw, _merged_routed, dense_columns, expected_l1, step_constants,
                                          within_member)
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.plants import Plant, calls

BASE = {"vocab": 16, "d_model": 8, "ff": 8, "experts": 4, "topk": 2}


def _graph(variant: str | None = None) -> Graph:
    """A sigmoid-routed top-2 of 4 relu experts; ``variant``: a softmax router ("softmax"), a bias on the router's
    logits ("logit bias"), a normaliser eps ("eps"), a selection bias ("selection bias"), or a dropout on the experts'
    hidden units ("dropout")."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=BASE["experts"]), g.dim("topk", base_size=BASE["topk"])
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    logits = g.linear(x, experts, "gate")
    scores = (g.feature_softmax(logits, experts, "scores") if variant == "softmax" else
              g.act(g.bias(logits, "b_gate") if variant == "logit bias" else logits, "sigmoid", "scores"))
    hidden = g.act(g.grouped(x, experts, ff, "up"), "relu", "hidden")
    hidden = g.dropout(hidden, 0.1, "drop") if variant == "dropout" else hidden
    values = g.grouped(hidden, experts, d, "down")
    biased = variant == "selection bias"
    routed = g.route(scores, values, experts, topk, "routed", normalize=True, eps=0.1 if variant == "eps" else 0.0,
                     selection_bias=biased, buffer="balance" if biased else None)
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def _model(variant: str | None = None, bias=None, init_law: str = "gaussian") -> GraphModel:
    graph = _graph(variant)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, _ratios_of({}), {}), init_law=init_law)
    if bias is not None:
        model.load_buffer("balance", bias)
    return model


def _predict(variant: str | None = None, bias=None, init_law: str = "gaussian"):
    return step_constants(_model(variant, bias, init_law), ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


@functools.cache
def _first_step_call():
    """`Route.first_step`'s arguments in the clean graph's first step: (self, op, xs, y, sc)."""
    (args, _), = calls(route_module.Route, "first_step", _predict)
    return args


def _first_step(positions=None, values=False):
    """`Route.first_step` on its recorded arguments, the ranking tensor's statistics at ``positions`` (None: its
    own), or its values replaced by the graph's input (``values``: not a member's own)."""
    primitive, op, xs, y, sc = _first_step_call()
    if values:
        return primitive.first_step(replace(op, inputs=(op.inputs[0], _graph().tensors["tokens"])), xs, y, sc)
    if positions is None:
        return primitive.first_step(op, xs, y, sc)
    law = route_module.routed_law(op, sc)
    sc = replace(sc, forward={**sc.forward, law.ranking: replace(sc.forward[law.ranking], uses=None,
                                                                 positions=positions)})
    return primitive.first_step(op, xs, y, sc)


def _decreasing():
    """The clean graph's first step with every activation executed negated (a decreasing scores' map)."""
    run = Act.run
    with mock.patch.object(Act, "run", lambda self, op, xs, w, ctx: -run(self, op, xs, w, ctx)):
        return _predict()


def _shape(chain_op: str | None, softmax=1.0):
    """`route._shape` of the softmax-routed graph's route over a chain of ``chain_op`` (None: none), its softmax
    executed times ``softmax``."""
    _, _, _, _, sc = _first_step_call()
    graph = _graph("softmax")
    route, = (o for o in graph.ops if o.kind == "route")
    chain = [] if chain_op is None else [next(o for o in graph.ops if o.output.name == chain_op)]
    run = FeatureSoftmax.run
    with mock.patch.object(FeatureSoftmax, "run", lambda self, op, xs, w, ctx: softmax * run(self, op, xs, w, ctx)):
        return route_module._shape(route, chain, sc.ctx)


def _softplus(z):
    return np.logaddexp(0.0, z)


def _resolved(u):
    r = rm.Route(4, 2, 1.0, _softplus, rm.SELECTED)
    r.u = u
    return r._resolved(8.5)


def _root(shrink: float):
    r = rm.Route(4, 2, 1.0, _softplus, rm.SELECTED)
    r.low *= shrink
    return rm.Moments(r).root([], 1)


def _pair(budget: float):
    route = rm.Route(4, 2, 1.0, np.exp, rm.ALL)
    a = rm.Mark(status=True, power=1)
    with mock.patch.object(rm, "PAIR_BUDGET", budget):
        return rm.pair_ratio(route, rm.expand([rm.Pair(a, a)], one=rm.Pair()), (1, 1), 0.5, None)


EXPERTS = _graph().dims["experts"]
FACTOR = (3.0, 0.8)


def _law(member, root=None):
    return GradientLaw(2, dense_columns(4, 8.0, Stat(1.0)), 1.0, Stat(1.0, member=member), 8.0, x=Stat(1.0),
                       root=root)


@functools.cache
def _op(name: str):
    return next(o for o in _dropout_graph().ops if o.output.name == name)


@functools.cache
def _dropout_graph() -> Graph:
    return _graph("dropout")


PLANTS = {
    "tensor_engine.routed_moments:Route.__init__": Plant(
        lambda: rm.Route(4, 2, 1.0, lambda z: np.exp(np.exp(z)), None), lambda: rm.Route(4, 2, 1.0, _softplus, None),
        raises=FirstStepRefused),
    "tensor_engine.routed_moments:Route._resolved": Plant(lambda: _resolved(np.tanh), lambda: _resolved(_softplus),
                                                          raises=FirstStepRefused),
    "tensor_engine.routed_moments:_checked": Plant(lambda: rm._checked(1.0, 2.0, "a plant", [1]),
                                                   lambda: rm._checked(1.0, 1.0, "a plant", [1]),
                                                   raises=FirstStepRefused),
    "tensor_engine.routed_moments:Moments.root": Plant(lambda: _root(1e6), lambda: _root(1.0),
                                                       raises=FirstStepRefused),
    "tensor_engine.routed_moments:_output": Plant(
        lambda: rm._output(rm.Moments(rm.Route(4, 2, 1.0, lambda z: z, None))),
        lambda: rm._output(rm.Moments(rm.Route(4, 1, 1.0, lambda z: z, None))), raises=FirstStepRefused),
    "tensor_engine.routed_moments:converged": Plant(
        lambda: rm.converged(lambda r: r.refine, rm.Route(4, 2, 1.0, _softplus, None)),
        lambda: rm.converged(lambda r: 1.0, rm.Route(4, 2, 1.0, _softplus, None)), raises=FirstStepRefused),
    "tensor_engine.routed_moments:correlation": Plant(
        lambda: rm.correlation(rm.Route(4, 2, 1.0, np.exp, rm.ALL), None, 0.95, 1.0),
        lambda: rm.correlation(rm.Route(4, 2, 1.0, np.exp, rm.ALL), None, 1.0, 1.0), raises=FirstStepRefused),
    "tensor_engine.routed_moments:pair_ratio": Plant(lambda: _pair(1.0), lambda: _pair(rm.PAIR_BUDGET),
                                                     raises=FirstStepRefused),
    "tensor_engine.primitives.route:Route.first_step": (
        Plant(lambda: _first_step(values=True), _first_step, raises=FirstStepRefused),
        Plant(lambda: _first_step(positions=1), _first_step, raises=FirstStepRefused)),
    "tensor_engine.primitives.route:routed_law": (
        Plant(lambda: _predict("logit bias"), _predict, raises=FirstStepRefused),
        Plant(lambda: _predict("eps"), _predict, raises=FirstStepRefused),
        Plant(lambda: _predict("selection bias", torch.linspace(-0.1, 0.1, 4)),
              lambda: _predict("selection bias", torch.zeros(4)), raises=FirstStepRefused)),
    "tensor_engine.primitives.route:_shape": (
        Plant(lambda: _shape("gate"), lambda: _shape(None), raises=FirstStepRefused),
        Plant(lambda: _shape("scores", 1.01), lambda: _shape("scores"), raises=FirstStepRefused)),
    "tensor_engine.primitives.route:_exact": Plant(_decreasing, _predict, raises=FirstStepRefused),
    "tensor_engine.step_constants:within_member": Plant(
        lambda: within_member(Stat(1.0), Routed(EXPERTS, None)),
        lambda: within_member(Stat(1.0), Routed(EXPERTS, FACTOR)),
        raises=FirstStepRefused),
    "tensor_engine.step_constants:_merged_routed": Plant(
        lambda: _merged_routed(Stat(1.0), [Routed(EXPERTS, FACTOR), None]),
        lambda: _merged_routed(Stat(1.0), [Routed(EXPERTS, FACTOR), Routed(EXPERTS, FACTOR)]),
        raises=FirstStepRefused),
    "tensor_engine.step_constants:expected_l1": Plant(
        lambda: expected_l1(_law(Routed(EXPERTS, FACTOR, selected=0.5), root=1.0)),
        lambda: expected_l1(_law(Routed(EXPERTS, FACTOR, selected=0.5))), raises=FirstStepRefused),
    "tensor_engine.step_constants:_gradient_draw": Plant(
        lambda: _gradient_draw(_law(Routed(EXPERTS, FACTOR, selected=0.5)), np.random.default_rng(0)),
        lambda: _gradient_draw(_law(None), np.random.default_rng(0)), raises=FirstStepRefused),
    "tensor_engine.step_constants:_backward": Plant(
        lambda: _backward(_op("drop"), Stat(1.0, member=Routed(EXPERTS, FACTOR)), StepRule(lambda g: (g,)), None),
        lambda: _backward(_op("drop"), Stat(1.0), StepRule(lambda g: (g,)), None), raises=UnsupportedFirstStepError),
    "tensor_engine.step_constants:_check_routed": Plant(
        lambda: _check_routed(_op("down"), _op("drop").output, Stat(1.0), {id(_op("drop").output): _op("routed")}),
        lambda: _check_routed(_op("down"), _op("drop").output, Stat(1.0), {}), raises=FirstStepRefused),
    "tensor_engine.torch_model:GraphModel.load_buffer": Plant(
        lambda: _model("selection bias").load_buffer("other", torch.zeros(4)),
        lambda: _model("selection bias").load_buffer("balance", torch.zeros(4)), raises=ValueError),
}
