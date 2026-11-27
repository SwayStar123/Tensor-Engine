"""Plants of the limit's row-held parameters (`LimitModel.rows`): what would read an init's unheld rows refuses."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.errors import LimitRefusal
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.tp import series
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Floor, Series
from tests.plants import Plant

BASE = {"vocab": 64, "d_model": 4, "kernel": 3, "classes": 8}


def _limit(rows=(0, 3)) -> LimitModel:
    """A token embedding under a short convolution, held on ``rows`` of its vocab (None: dense)."""
    g = Graph()
    d_model = g.dim("d_model", width=1)
    h = g.shortconv(g.linear(g.input("tokens", g.dim("vocab")), d_model, "W_in"), g.dim("kernel"), "conv")
    g.loss(g.linear(g.norm(g.act(h, "silu"), "norm", eps=0.0), g.dim("classes"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    return LimitModel(g, derivation, parameterize(derivation, ADAM), ADAM, BASE,
                      rows=None if rows is None else torch.tensor(rows))


def _view(rows=(0, 3)):
    limit = _limit(rows)
    (term,) = limit.param_init["W_in__0"].terms.values()
    return term.parts()[0][0]


def _held_step(shape: str):
    """`_step_explicit` of the held embedding whose update is: ``rows`` (held on its rows), ``support`` (an unknown part
    on some coordinates) or ``dense`` (one wider than its rows)."""
    limit = _limit()
    node = limit.params["W_in__0"]
    axis = limit.row_held["W_in"][0]
    coef = torch.ones(node.shape, dtype=limit.dtype)
    if shape == "dense":
        coef = torch.ones([n + 1 if k == axis else n for k, n in enumerate(node.shape)], dtype=limit.dtype)
    delta = Series(floor=Floor(Fraction(0), support=torch.ones(node.shape, dtype=torch.bool))) if shape == "support" \
        else Series.of(coef, 1)
    with mock.patch.object(type(limit.hyper["W_in"].transform.limit_rule()), "explicit_step", lambda *a: delta):
        return limit._step_explicit("W_in__0", node, 1)


def _merge(rows):
    """`_merged` of an init's view and a plain part of its shape."""
    view = _view(rows)
    return series._merged([view, torch.ones(view.shape, dtype=view.dtype)])


PLANTS = {
    "tensor_engine.tp.program:LimitModel.held_ids": Plant(
        fault=lambda: _limit().held_ids("W_in", torch.tensor([1])),
        clean=lambda: _limit().held_ids("W_in", torch.tensor([3])), raises=ValueError),
    "tensor_engine.tp.program:LimitModel._step_explicit": (
        Plant(fault=lambda: _held_step("support"), clean=lambda: _held_step("rows"), raises=LimitRefusal),
        Plant(fault=lambda: _held_step("dense"), clean=lambda: _held_step("rows"), raises=LimitRefusal)),
    "tensor_engine.tp.series:_merged": Plant(fault=lambda: _merge((0, 3)), clean=lambda: _merge(None),
                                             raises=LimitRefusal),
    "tensor_engine.tp.slices:Slices.index_on": Plant(
        fault=lambda: _view().slices.index_on((), ()), clean=lambda: _view(None).slices.index_on((), ()),
        raises=LimitRefusal),
    "tensor_engine.tp.slices:SliceView.__torch_dispatch__": (
        Plant(fault=lambda: _view().sum(), clean=lambda: _view(None).sum(), raises=LimitRefusal),
        Plant(fault=lambda: _view().add_(1.0), clean=lambda: _view(None).sum(), raises=TypeError)),
    "tensor_engine.tp.slices:_pointwise": (
        Plant(fault=lambda: _view() * 2.0, clean=lambda: _view(None) * 2.0, raises=LimitRefusal),
        Plant(fault=lambda: torch.mul(_view(None), torch.ones((), dtype=torch.float64, requires_grad=True)),
              clean=lambda: _view(None) * 2.0, raises=TypeError)),
}
