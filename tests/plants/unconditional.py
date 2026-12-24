"""Tests of the refusals that refuse on every call: a primitive or transform without the rule, a rule-language `Fail`, a
read of what a context lacks, an inexact use of a gap function."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from tensor_engine import rulelang
from tensor_engine.calculus import SGD, Identity, Transform
from tensor_engine.errors import (DerivationError, FirstStepRefused, LimitRefusal, UnsupportedMeasurementError,
                                  reraise_prefixed)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives import PRIMITIVES, pool
from tensor_engine.primitives.base import Primitive, UndeclaredSums, UnsupportedFirstStepError, undeclared
from tensor_engine.rules import _PureForwardContext
from tensor_engine.rulelang import semantics
from tensor_engine.symbolic_betas import Gaps, NotRational
from tensor_engine.tp import tape
from tensor_engine.update_norms import SignOrthogonal
from tests.first_step_graphs import pool_graph
from tests.plants import Refusal
from tests.plants.refusals_9 import _pooled, _small_readout

NOT_CHECKS = {
    "tensor_engine.defn.bases:_extent.<locals>.leaf": "a sentinel `_extent` catches: an unresolved extent's base count is "
                                                      "unknown",
    "tensor_engine.physical_layout:fixed_extent.<locals>.unknown": "a sentinel `fixed_extent` catches: an expression "
                                                                   "with a runtime leaf is kept",
}
OP = SimpleNamespace(output=SimpleNamespace(name="y"))      # all an unconditional refusal's message reads of its op
BETA = Gaps.betas()[0]


def _primitive_refusals(kind: str, owner: str) -> dict[str, tuple[Refusal, ...]]:
    """``kind``'s moments and limit fluctuation, neither derived."""
    primitive = PRIMITIVES[kind]
    return {f"tensor_engine.primitives.{owner}.predict": (Refusal(lambda: primitive.predict(OP, [], None),
                                                                  FirstStepRefused),),
            f"tensor_engine.primitives.{owner}.limit_fluctuation": (Refusal(
                lambda: primitive.limit_fluctuation(OP, None, 0, None, None), LimitRefusal),)}


def _set(context, name: str, value) -> None:
    setattr(context, name, value)


def _unshared_pool():
    """A pool reading one input for values and logits, `shared_map_input` finding no common Gaussian map of it."""
    with mock.patch.object(pool, "shared_map_input", lambda *args, **kwargs: None):
        return _pooled(_small_readout(pool_graph(shared=True)), SGD)

CASES = {
    "tensor_engine.calculus:Transform.execute": Refusal(
        lambda: Transform.execute(Identity(), torch.ones(2, 2), {}, 1, (0.9, 0.99), 1e-8), UnsupportedMeasurementError),
    "tensor_engine.calculus:Transform.first_step": Refusal(lambda: Transform.first_step(Identity(), None, None),
                                                           FirstStepRefused),
    "tensor_engine.calculus:Transform.limit_rule": Refusal(lambda: Transform.limit_rule(Identity()), LimitRefusal),
    "tensor_engine.calculus:Transform.momentum_filter": Refusal(lambda: Transform.momentum_filter(Identity(), None),
                                                                UnsupportedMeasurementError),
    "tensor_engine.update_norms:SignOrthogonal.limit_rule": Refusal(lambda: SignOrthogonal().limit_rule(),
                                                                    LimitRefusal),
    "tensor_engine.errors:reraise_prefixed": (Refusal(lambda: reraise_prefixed(ValueError("v"), "p: "), ValueError),
                                              Refusal(lambda: reraise_prefixed(LimitRefusal("l"), "p: "),
                                                      LimitRefusal)),
    "tensor_engine.primitives.base:Primitive.limit": Refusal(
        lambda: Primitive.limit(PRIMITIVES["linear"], OP, None, [], 0, "y"), LimitRefusal),
    "tensor_engine.primitives.base:undeclared": Refusal(lambda: undeclared("linear", "its uses"), UndeclaredSums),
    "tensor_engine.primitives.pool:_shared_input.<locals>.refuse": Refusal(
        _unshared_pool, UnsupportedFirstStepError),
    **_primitive_refusals("position_reduce", "position_reduce:PositionReduce"),
    **_primitive_refusals("spatial_pool", "spatial_pool:SpatialPool"),
    **_primitive_refusals("spatial_transform", "spatial_transform:SpatialTransform"),
    **_primitive_refusals("unfold", "unfold:Unfold"),
    "tensor_engine.primitives.scan:Scan.predict": Refusal(lambda: PRIMITIVES["scan"].predict(OP, [], None),
                                                          FirstStepRefused),
    "tensor_engine.rulelang.semantics:_eval_Fail": Refusal(
        lambda: semantics._eval_Fail(rulelang.Fail("{kind} {name}: planted"), semantics._op_env(mlp().ops[0])),
        DerivationError),
    "tensor_engine.rulelang.semantics:_Recorder.assumptions": Refusal(lambda: semantics._Recorder().assumptions,
                                                                      ValueError),
    "tensor_engine.rulelang.semantics:_Recorder.channel": Refusal(lambda: semantics._Recorder().channel, ValueError),
    "tensor_engine.rules:_PureForwardContext.__setattr__": Refusal(
        lambda: _set(_PureForwardContext(mlp().ops[0], "a planted theorem"), "planted", 1), RuntimeError),
    "tensor_engine.tp.tape:Node.__init__.<locals>.unset": Refusal(
        lambda: tape.Node(None, (), (), "planted").noise(), RuntimeError),
    "tensor_engine.symbolic_betas:Gaps.__bool__": Refusal(lambda: bool(BETA), NotRational),
    "tensor_engine.symbolic_betas:Gaps.__float__": Refusal(lambda: float(BETA), NotRational),
    "tensor_engine.symbolic_betas:Gaps.__array_function__": Refusal(lambda: np.where(BETA, 1, 0), NotRational),
    "tensor_engine.symbolic_betas:Gaps.__getattr__.<locals>.refused": Refusal(
        lambda: np.sqrt(np.array([BETA], dtype=object)), NotRational),
}
