"""Plants of the init moments along fixed axes (`Moments.along`): a read of streams whose second moments along the
summed axis are not derived (an odd activation's mean included), an orthogonal read of operands with derived means, a
hyper-residual over fixed-size features, the Sinkhorn quadrature and a LayerNorm's centred mean square and groups."""
from __future__ import annotations

from dataclasses import replace
from functools import cache
from unittest import mock

import numpy as np

from tensor_engine.along import Along
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.primitives.base import Moments, refuse_reread_draw
from tensor_engine.primitives.hyper_residual import HyperResidual
from tensor_engine.primitives.mix import Mix
from tensor_engine.graph import Reduction
from tensor_engine.primitives.norm import _first_step_group, _init_statistic, _same_group
from tensor_engine.primitives.sinkhorn import Sinkhorn, _size
from tensor_engine.torch_model import GraphModel
from tests.plants import calls, guards, Plant
from tests.test_init_along import SEQ, _model

COPIES = Along(0.0, np.ones((4, 4)))    # four exact copies of a zero-mean tensor


def _op(case: str, kind: str):
    model = _model(case, False)
    return model, next(op for op in model.graph.ops if op.kind == kind)


def _read_refusal(values: Along | None):
    """`GraphModel._along_refusal` at the gated read of four copies whose along is ``values``."""
    model, op = _op("gated_read", "mix")
    return model._along_refusal(op, [Moments(0.5, 0.2, Along(0.9)), Moments(1.0, 0.0, values)])


def _pass_read_refusal(case: str):
    """`GraphModel._along_refusal` at ``case``'s read of copies, on the moments a pass with every refusal waived
    gives it."""
    model, seen = _model(case, False), {}

    def waived(self, op, xs):
        seen[op.output.name] = op, xs
    with mock.patch.object(GraphModel, "_along_refusal", waived):
        model.predicted_rms(SEQ)
    return model._along_refusal(*seen["read"])


def _orthogonal_read(weights: Along):
    """`Mix.predict` at the negated read of a fresh map's entries, its weights ``weights`` and values of mean 0.5."""
    model, op = _op("negated_read", "mix")
    return Mix().predict(op, [Moments(0.5, 0.0, weights), Moments(1.0, 0.0, Along(0.5))], model.ctx)


@cache
def _hyper_inputs() -> tuple:
    """The hyper-residual's input moments and context in a prediction pass of its conformance graph."""
    model = _model("hyper_residual", False)
    (_, _, xs, ctx), _ = calls(HyperResidual, "predict", lambda: model.predicted_rms(SEQ))[0]
    return xs, ctx


def _hyper(case: str):
    """`HyperResidual.predict` at ``case``'s hyper-residual, on operands whose moments along the streams derive."""
    xs, ctx = _hyper_inputs()
    return HyperResidual().predict(_op(case, "hyper_residual")[1], xs, ctx)


def _sinkhorn_unread(logits: Along | None):
    model, op = _op("hyper_residual", "sinkhorn")
    return Sinkhorn()._unread(op, Moments(1.0, 0.0, logits), model.ctx, jacobian=False)


def _sinkhorn_size(case: str):
    model, op = _op(case, "sinkhorn")
    return _size(op, model.ctx)


def _reread(name: str):
    """`refuse_reread_draw` at the bias ``name`` of one stored draw added twice."""
    model = _model("reread_bias", False)
    return refuse_reread_draw(model.graph.tensors[name].producer, model.ctx)


def _first_step_norm(case: str, name: str):
    model = _model(case, False)
    return _first_step_group(model.graph.tensors[name].producer, model.ctx)


def _centred(along: Along, groups: int):
    """`norm._init_statistic` of the LayerNorm over four copies, its input's entries ``along`` in ``groups`` groups."""
    model, op = _op("centred_copies", "norm")
    op = replace(op, attrs=op.attrs | {"over": replace(op.attrs["over"], groups=groups)})
    return _init_statistic(op, 1.0, along, 4 // groups, model.ctx, model.ctx.state)


def _square_groups(axes: tuple[int, ...] | None):
    """`norm._same_group` of the LayerNorm over the last n of the (n, n) map, its reduction's executed ``axes`` (None:
    the trailing dims), its input without a recorded layout."""
    model = _model("square_normed", False)
    op = model.graph.tensors["M"].producer
    op = replace(op, inputs=(replace(op.inputs[0], layout=None, producer=None),),
                 attrs=op.attrs | {"over": Reduction(op.attrs["over"].extents, axes)})
    return _same_group(op, model.ctx)


PLANTS = {
    # copies of an underived along; weights of an odd activation of skewed centred entries (no mean derived); copies
    # scaled by a loaded table
    "tensor_engine.torch_model:GraphModel._along_refusal": (
        Plant(lambda: _read_refusal(None), lambda: _read_refusal(COPIES)),
        Plant(lambda: _pass_read_refusal("skewed_odd_read"), lambda: _pass_read_refusal("symmetric_odd_read")),
        Plant(lambda: _pass_read_refusal("signed_read"), lambda: _pass_read_refusal("gated_read"))),
    "tensor_engine.primitives.hyper_residual:HyperResidual.predict": guards(
        _hyper, ("hyper_residual",), [("fixed_features",)], raises=DerivationError),
    # an orthogonal read of operands with derived nonzero means (their cross term)
    "tensor_engine.primitives.mix:Mix.predict": guards(_orthogonal_read, (Along(0.0),), [(Along(0.9),)],
                                                      raises=DerivationError),
    # logits of an underived along
    "tensor_engine.primitives.sinkhorn:Sinkhorn._unread": Plant(
        lambda: _sinkhorn_unread(None), lambda: _sinkhorn_unread(Along(0.0))),
    # a rectangular matrix
    "tensor_engine.primitives.sinkhorn:_size": guards(_sinkhorn_size, ("hyper_residual",), [("rectangular",)],
                                                      raises=DerivationError),
    # a bias whose input already reads its draw
    "tensor_engine.primitives.base:refuse_reread_draw": guards(_reread, ("once",), [("twice",)],
                                                               raises=DerivationError),
    # a norm over a growing group of copies
    "tensor_engine.primitives.norm:_first_step_group": guards(
        _first_step_norm, ("hyper_residual", "xh"), [("copied_norm", "normed")], raises=FirstStepRefused),
    # a spread the mean ratio's rounding does not resolve; correlated entries in more than one group
    "tensor_engine.primitives.norm:_init_statistic": guards(
        _centred, (COPIES, 1), [(Along(1.0), 1), (COPIES, 2), (None, 1)], raises=DerivationError),
    # a repeated dim reduced over executed axes that no layout places
    "tensor_engine.primitives.norm:_same_group": guards(_square_groups, (None,), [((3,),)], raises=DerivationError),
}
